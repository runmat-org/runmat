//! Code text of Live Scripts (`.mlx`) and apps (`.mlapp`) for source checks.
//!
//! Both formats are zip packages whose `matlab/document.xml` holds one
//! paragraph per editor line. Paragraphs styled `code` are MATLAB code; every
//! other paragraph (text, headings, titles) becomes a comment line, so reported
//! line numbers match the editor's line numbers.

use quick_xml::events::Event;
use std::io::{Cursor, Read};
use std::path::Path;

const DOCUMENT: &str = "matlab/document.xml";
/// A packaged document above this size is not a source file this checker reads.
const MAX_DOCUMENT_BYTES: u64 = 64 * 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SourceFormat {
    Plain,
    LiveScript,
    App,
}

impl SourceFormat {
    pub(super) fn of(path: &Path) -> Option<Self> {
        let extension = path.extension()?.to_str()?;
        if extension.eq_ignore_ascii_case("m") {
            Some(Self::Plain)
        } else if extension.eq_ignore_ascii_case("mlx") {
            Some(Self::LiveScript)
        } else if extension.eq_ignore_ascii_case("mlapp") {
            Some(Self::App)
        } else {
            None
        }
    }
}

/// Code text for a checked source in any supported format.
pub(super) fn source_text(path: &Path, bytes: Vec<u8>) -> Result<String, String> {
    let display = |error: &dyn std::fmt::Display| format!("{}: {error}", path.display());
    match SourceFormat::of(path) {
        Some(SourceFormat::LiveScript | SourceFormat::App) => {
            packaged_code(&bytes).map_err(|error| display(&error))
        }
        _ => String::from_utf8(bytes).map_err(|error| display(&error)),
    }
}

fn packaged_code(bytes: &[u8]) -> Result<String, String> {
    let mut archive = zip::ZipArchive::new(Cursor::new(bytes))
        .map_err(|error| format!("not a Live Script or app package ({error})"))?;
    let entry = archive
        .by_name(DOCUMENT)
        .map_err(|_| format!("package has no {DOCUMENT}"))?;
    if entry.size() > MAX_DOCUMENT_BYTES {
        return Err(format!("{DOCUMENT} exceeds 64 MiB"));
    }
    let mut xml = String::with_capacity(entry.size() as usize);
    entry
        .take(MAX_DOCUMENT_BYTES + 1)
        .read_to_string(&mut xml)
        .map_err(|error| format!("cannot read {DOCUMENT} ({error})"))?;
    document_code(&xml)
}

/// One output line per paragraph; `w:br` inside a paragraph starts a new line.
pub(super) fn document_code(xml: &str) -> Result<String, String> {
    let mut reader = quick_xml::Reader::from_str(xml);
    let mut output = String::new();
    let mut paragraph: Option<(bool, String)> = None;
    let mut in_text = false;
    loop {
        let event = reader
            .read_event()
            .map_err(|error| format!("invalid {DOCUMENT} ({error})"))?;
        match event {
            Event::Start(element) if element.local_name().as_ref() == b"p" => {
                paragraph = Some((false, String::new()));
            }
            Event::Empty(element) if element.local_name().as_ref() == b"p" => {
                output.push('\n');
            }
            Event::Start(element) | Event::Empty(element)
                if element.local_name().as_ref() == b"pStyle" =>
            {
                let code = element.attributes().flatten().any(|attribute| {
                    attribute.key.local_name().as_ref() == b"val" && &*attribute.value == b"code"
                });
                if let Some((style, _)) = &mut paragraph {
                    *style = code;
                }
            }
            Event::Start(element) if element.local_name().as_ref() == b"t" => in_text = true,
            Event::End(element) if element.local_name().as_ref() == b"t" => in_text = false,
            Event::Empty(element) if element.local_name().as_ref() == b"br" => {
                if let Some((_, text)) = &mut paragraph {
                    text.push('\n');
                }
            }
            Event::Text(text) if in_text => {
                let text = text
                    .xml10_content()
                    .map_err(|error| format!("invalid {DOCUMENT} text ({error})"))?;
                if let Some((_, line)) = &mut paragraph {
                    line.push_str(&text);
                }
            }
            Event::GeneralRef(reference) if in_text => {
                let name = reference
                    .decode()
                    .map_err(|error| format!("invalid {DOCUMENT} text ({error})"))?;
                let resolved = match name.as_ref() {
                    "lt" => Some('<'),
                    "gt" => Some('>'),
                    "amp" => Some('&'),
                    "quot" => Some('"'),
                    "apos" => Some('\''),
                    _ => reference.resolve_char_ref().ok().flatten(),
                };
                if let (Some((_, line)), Some(character)) = (&mut paragraph, resolved) {
                    line.push(character);
                }
            }
            Event::CData(data) if in_text => {
                let text = std::str::from_utf8(&data)
                    .map_err(|error| format!("invalid {DOCUMENT} text ({error})"))?;
                if let Some((_, line)) = &mut paragraph {
                    line.push_str(text);
                }
            }
            Event::End(element) if element.local_name().as_ref() == b"p" => {
                if let Some((code, text)) = paragraph.take() {
                    let text = text.replace("\r\n", "\n");
                    for line in text.split('\n') {
                        if !code && !line.is_empty() {
                            output.push_str("% ");
                        }
                        output.push_str(line);
                        output.push('\n');
                    }
                }
            }
            Event::Eof => break,
            _ => {}
        }
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paragraphs_become_lines_and_text_becomes_comments() {
        let xml = r#"<w:document xmlns:w="w"><w:body>
<w:p><w:pPr><w:pStyle w:val="heading"/></w:pPr><w:r><w:t>Title &amp; notes</w:t></w:r></w:p>
<w:p><w:pPr><w:pStyle w:val="code"/></w:pPr><w:r><w:t>a = 1 &lt; 2;</w:t></w:r><w:r><w:br/><w:t><![CDATA[b = "x";]]></w:t></w:r></w:p>
<w:p/>
<w:p><w:pPr><w:pStyle w:val="text"/></w:pPr></w:p>
<w:p><w:pPr><w:pStyle w:val="code"/></w:pPr><w:r><w:t>c = 3</w:t></w:r></w:p>
</w:body></w:document>"#;
        assert_eq!(
            document_code(xml).unwrap(),
            "% Title & notes\na = 1 < 2;\nb = \"x\";\n\n\nc = 3\n"
        );
    }

    #[test]
    fn formats_follow_the_extension() {
        assert_eq!(
            SourceFormat::of(Path::new("a.MLX")),
            Some(SourceFormat::LiveScript)
        );
        assert_eq!(
            SourceFormat::of(Path::new("a.mlapp")),
            Some(SourceFormat::App)
        );
        assert_eq!(
            SourceFormat::of(Path::new("a.m")),
            Some(SourceFormat::Plain)
        );
        assert_eq!(SourceFormat::of(Path::new("a.txt")), None);
        assert!(source_text(Path::new("x.mlx"), b"plain".to_vec()).is_err());
    }
}
