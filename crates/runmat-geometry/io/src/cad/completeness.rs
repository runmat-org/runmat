//! Whether a STEP or IGES file reaches its end. A reader takes what is left of a file that was cut
//! off, and can return a model with parts missing.

use crate::import::GeometryImportError;

/// Refuses a STEP file whose data section has no end. Loads one that only lacks the closing line.
pub(crate) fn check_step_data(path: &str, bytes: &[u8]) -> Result<(), GeometryImportError> {
    if step_outline(bytes).end != StepEnd::DataCutOff {
        return Ok(());
    }
    Err(incomplete(path, "its data section has no end"))
}

/// Refuses an IGES file without its terminate line.
pub(crate) fn check_iges_end(path: &str, bytes: &[u8]) -> Result<(), GeometryImportError> {
    if !iges_is_cut_off(bytes) {
        return Ok(());
    }
    Err(incomplete(
        path,
        "its last line, the one with `T` in column 73, is missing",
    ))
}

fn incomplete(path: &str, reason: &str) -> GeometryImportError {
    GeometryImportError::ParseFailed(format!(
        "`{}` is incomplete: {reason}, so parts of the shape may be missing. Export the file again.",
        file_name(path)
    ))
}

pub(crate) fn file_name(path: &str) -> &str {
    path.rsplit(['/', '\\']).next().unwrap_or(path)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StepEnd {
    Complete,
    /// The data is complete; only the closing `END-ISO-10303-21;` is missing.
    ClosingLineMissing,
    /// The data section is missing or has no `ENDSEC;`.
    DataCutOff,
}

/// What the statements of a STEP file say about the file, before any geometry is read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct StepOutline {
    pub end: StepEnd,
    /// Some data section holds at least one entity.
    pub has_entities: bool,
    /// Some entity is a face, exact or triangulated.
    pub has_faces: bool,
}

/// Follows the sections of a STEP file. Texts and comments may hold any word, so they are skipped.
pub(crate) fn step_outline(bytes: &[u8]) -> StepOutline {
    let mut has_entities = false;
    let mut has_faces = false;
    let mut data_sections = 0usize;
    let mut open = false;
    let mut closed_file = false;
    let mut position = 0;
    let mut statement: Vec<u8> = Vec::new();
    while let Some(&byte) = bytes.get(position) {
        match byte {
            b'\'' => {
                position = after(bytes, position + 1, b"'");
                statement.push(b'\'');
                continue;
            }
            b'/' if bytes.get(position + 1) == Some(&b'*') => {
                position = after(bytes, position + 2, b"*/");
                continue;
            }
            b';' => {
                match statement.as_slice() {
                    b"ENDSEC" => open = false,
                    b"END-ISO-10303-21" => closed_file = true,
                    b"DATA" => (data_sections, open) = (data_sections + 1, true),
                    // Edition 3 names a data section: `DATA('part 1',('AP242'));`.
                    [b'D', b'A', b'T', b'A', b'(', ..] => {
                        (data_sections, open) = (data_sections + 1, true);
                    }
                    [b'#', ..] if open => {
                        has_entities = true;
                        has_faces |= is_face(&statement);
                    }
                    _ => {}
                }
                statement.clear();
            }
            // Only the start of a statement decides; do not collect long ones.
            _ if !byte.is_ascii_whitespace() && statement.len() < 64 => {
                statement.push(byte.to_ascii_uppercase());
            }
            _ => {}
        }
        position += 1;
    }
    // A stray quote or comment mark hides what follows it, so the two last lines count as well.
    let end = if has_both_last_lines(bytes) {
        StepEnd::Complete
    } else if data_sections == 0 || open {
        StepEnd::DataCutOff
    } else if closed_file {
        StepEnd::Complete
    } else {
        StepEnd::ClosingLineMissing
    };
    StepOutline {
        end,
        has_entities,
        has_faces,
    }
}

/// `#12=ADVANCED_FACE(`, or one of the triangulated faces of AP242.
fn is_face(statement: &[u8]) -> bool {
    let entity = statement
        .iter()
        .position(|byte| *byte == b'=')
        .map_or(&b""[..], |equals| &statement[equals + 1..]);
    [
        &b"ADVANCED_FACE("[..],
        b"FACE_SURFACE(",
        b"TRIANGULATED_FACE(",
        b"COMPLEX_TRIANGULATED_FACE(",
    ]
    .iter()
    .any(|face| entity.starts_with(face))
}

/// Whether the file ends with `ENDSEC;` and the closing line, both spelled out.
fn has_both_last_lines(bytes: &[u8]) -> bool {
    rfind(bytes, b"ENDSEC").is_some_and(|end| {
        let rest: Vec<u8> = bytes[end + b"ENDSEC".len()..]
            .iter()
            .filter(|byte| !byte.is_ascii_whitespace())
            .take(b";END-ISO-10303-21;".len())
            .map(u8::to_ascii_uppercase)
            .collect();
        rest == b";END-ISO-10303-21;"
    })
}

/// Whether a fixed-format IGES file, whose lines carry their section letter in column 73, has data
/// but no terminate line (`T`). Other IGES forms are not judged.
fn iges_is_cut_off(bytes: &[u8]) -> bool {
    let section = |line: &[u8]| {
        let line = line.trim_ascii_end();
        let (letter, number) = (line.get(72)?, line.get(73..)?);
        if number.is_empty() || number.len() > 7 {
            return None;
        }
        number
            .iter()
            .all(|byte| byte.is_ascii_digit() || *byte == b' ')
            .then(|| letter.to_ascii_uppercase())
    };
    let mut fixed_format = false;
    for line in bytes.split(|byte| matches!(byte, b'\n' | b'\r')) {
        match section(line) {
            Some(b'T') => return false,
            Some(b'S' | b'G' | b'D' | b'P') => fixed_format = true,
            _ => {}
        }
    }
    fixed_format
}

fn after(bytes: &[u8], from: usize, end: &[u8]) -> usize {
    find(&bytes[from.min(bytes.len())..], end).map_or(bytes.len(), |at| from + at + end.len())
}

fn find(bytes: &[u8], word: &[u8]) -> Option<usize> {
    bytes
        .windows(word.len())
        .position(|window| window.eq_ignore_ascii_case(word))
}

fn rfind(bytes: &[u8], word: &[u8]) -> Option<usize> {
    bytes
        .windows(word.len())
        .rposition(|window| window.eq_ignore_ascii_case(word))
}

#[cfg(test)]
mod tests {
    use super::*;

    const FILE: &str = "ISO-10303-21;\nHEADER;\nFILE_NAME('a;ENDSEC;','',(''),(''),'','','');\nENDSEC;\nDATA;\n#1=PRODUCT('it''s ENDSEC;','',$,());\n/* ENDSEC; */\n#2=CARTESIAN_POINT('',(0.,0.,0.));\nENDSEC;\nEND-ISO-10303-21;\n";

    fn step_end(bytes: &[u8]) -> StepEnd {
        step_outline(bytes).end
    }

    fn without(from: &str, end: &str) -> Vec<u8> {
        from[..from.rfind(end).unwrap()].as_bytes().to_vec()
    }

    #[test]
    fn a_step_file_is_complete_when_every_data_section_is_closed() {
        assert_eq!(step_end(FILE.as_bytes()), StepEnd::Complete);
        assert_eq!(
            step_end(FILE.replace('\n', "\r\n").to_ascii_lowercase().as_bytes()),
            StepEnd::Complete
        );
        assert_eq!(
            step_end(format!("{FILE}\n\nsignature text").as_bytes()),
            StepEnd::Complete
        );
        assert_eq!(
            step_end(&without(FILE, "END-ISO")),
            StepEnd::ClosingLineMissing
        );
    }

    #[test]
    fn a_header_text_or_comment_does_not_close_the_data() {
        for cut in [
            "ENDSEC;\nEND-ISO",
            "#2=",
            " */",
            "','',$",
            "','',$,());\n/*",
            "#1=",
            "DATA;",
            "HEADER;",
        ] {
            let cut = without(FILE, cut);
            assert_eq!(
                step_end(&cut),
                StepEnd::DataCutOff,
                "{}",
                String::from_utf8_lossy(&cut)
            );
        }
    }

    #[test]
    fn every_data_section_needs_its_end() {
        let named = FILE.replace("DATA;", "DATA('one',('AP242'));");
        assert_eq!(step_end(named.as_bytes()), StepEnd::Complete);
        let two = named.replace(
            "END-ISO",
            "DATA('two',('AP242'));\n#3=X();\nENDSEC;\nEND-ISO",
        );
        assert_eq!(step_end(two.as_bytes()), StepEnd::Complete);
        assert_eq!(
            step_end(&without(&two, "ENDSEC;\nEND-ISO")),
            StepEnd::DataCutOff
        );
    }

    #[test]
    fn faces_are_counted_only_as_entities() {
        let outline = step_outline(FILE.as_bytes());
        assert!(outline.has_entities && !outline.has_faces);
        let named = FILE.replace("ENDSEC;','',$", "#9=ADVANCED_FACE(','',$");
        assert!(!step_outline(named.as_bytes()).has_faces);
        for face in ["ADVANCED_FACE", "complex_triangulated_face"] {
            let with = FILE.replace("#2=", &format!("#3 = {face} ('',());\n#2="));
            assert!(step_outline(with.as_bytes()).has_faces, "{face}");
        }
        let empty = "ISO-10303-21;HEADER;ENDSEC;DATA;ENDSEC;END-ISO-10303-21;";
        assert!(!step_outline(empty.as_bytes()).has_entities);
    }

    #[test]
    fn a_stray_quote_does_not_make_a_whole_file_incomplete() {
        let stray = FILE.replace("it''s", "it's");
        assert_eq!(step_end(stray.as_bytes()), StepEnd::Complete);
    }

    #[test]
    fn a_fixed_format_iges_file_needs_its_terminate_line() {
        let file = include_bytes!("../../tests/fixtures/box_metre_values_mm_label.igs");
        assert!(!iges_is_cut_off(file));
        let terminate = file.len() - 60;
        assert!(iges_is_cut_off(&file[..terminate - 100]));
        assert!(!iges_is_cut_off(b"not in fixed format"));
        // Records without line breaks between them are not judged.
        let one_line: Vec<u8> = file.iter().copied().filter(|b| *b != b'\n').collect();
        assert!(!iges_is_cut_off(&one_line));
    }
}
