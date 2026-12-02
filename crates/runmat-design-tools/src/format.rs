//! The canonical formatter for design files (`runmat fmt`): a file is read into its model,
//! printed by its document printer, and given back its comments and blank-line grouping
//! ([`runmat_language::comments::keep_comments`]). The printed form is the one structured
//! edits write, so a formatted file and an edited file look the same.
//!
//! A file with errors is not formatted: the formatter reports the errors and leaves the text.
//! A result that would drop a comment is refused the same way.

use crate::{DesignKind, Files};
use runmat_language::comments::{comment_texts, keep_comments};

/// Why a design file was not formatted.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FormatError {
    /// Not a design file the formatter reads.
    NotDesign,
    /// The file doesn't read; each line is one diagnostic, `line:column: code: message`.
    Errors(Vec<String>),
    /// The model didn't print.
    Print(String),
    /// The printed form would not keep every comment of the source.
    LostComment(String),
}

impl std::fmt::Display for FormatError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FormatError::NotDesign => f.write_str("not a design file"),
            FormatError::Errors(lines) => write!(
                f,
                "has errors, so it isn't formatted:\n{}",
                lines.join("\n")
            ),
            FormatError::Print(e) => write!(f, "didn't print: {e}"),
            FormatError::LostComment(c) => write!(f, "formatting would drop the comment `{c}`"),
        }
    }
}

fn located(text: &str, start: usize, code: &str, message: &str) -> String {
    let start = start.min(text.len());
    let line = text[..start].matches('\n').count() + 1;
    let column = start - text[..start].rfind('\n').map_or(0, |n| n + 1) + 1;
    format!("{line}:{column}: {code}: {message}")
}

fn errors(text: &str, diagnostics: &[runmat_language::FeaSyntaxDiagnostic]) -> FormatError {
    FormatError::Errors(
        diagnostics
            .iter()
            .map(|d| located(text, d.span.start, d.stable_code(), &d.message))
            .collect(),
    )
}

/// The printed form of the design file `path` with text `text`, without its comments. `files`
/// are the workspace's design files, which part, assembly and drawing imports resolve in.
fn printed(path: &str, text: &str, files: &Files) -> Result<String, FormatError> {
    use runmat_cad::syntax;
    let kind = DesignKind::of(path).ok_or(FormatError::NotDesign)?;
    let scope = || runmat_cad_wasm::runtime::module_scope(path, text, files);
    let print_error = |e: &dyn std::fmt::Display| FormatError::Print(e.to_string());
    match kind {
        DesignKind::Part => {
            let parsed = syntax::grammar_parse_in(&syntax::PART, path, text, &scope());
            match parsed.document {
                Some(doc) => syntax::print_part(&doc, &parsed.uses).map_err(|e| print_error(&e)),
                None => Err(errors(text, &parsed.diagnostics)),
            }
        }
        DesignKind::Assembly => {
            let parsed = syntax::parse_assembly_in(path, text, &scope());
            match parsed.document {
                Some(doc) => {
                    syntax::print_assembly(&doc, &parsed.uses).map_err(|e| print_error(&e))
                }
                None => Err(errors(text, &parsed.diagnostics)),
            }
        }
        DesignKind::Drawing => {
            let parsed = syntax::parse_drawing_in(path, text, &scope());
            match parsed.document {
                Some(doc) => syntax::print_drawing(&doc, &parsed.uses).map_err(|e| print_error(&e)),
                None => Err(errors(text, &parsed.diagnostics)),
            }
        }
        DesignKind::Circuit => {
            let parsed = runmat_circuit::syntax::parse_circuit(path, text);
            match parsed.design {
                Some(design) if parsed.diagnostics.is_empty() => {
                    runmat_circuit::syntax::print_circuit(&design)
                        .map_err(|e| FormatError::Print(e.0))
                }
                _ => Err(errors(text, &parsed.diagnostics)),
            }
        }
        DesignKind::Module => crate::module::print(path, text).map_err(|d| errors(text, &d)),
        DesignKind::Layout => {
            let parsed = runmat_circuit::syntax::board::parse_board(path, text);
            match parsed.board {
                Some(board) if parsed.diagnostics.is_empty() => Ok(
                    runmat_circuit::syntax::board::print_board(&board, &parsed.uses),
                ),
                _ => Err(errors(text, &parsed.diagnostics)),
            }
        }
    }
}

/// The canonical text of the design file `path`: its printed form with its comments kept.
pub fn format_design(path: &str, text: &str, files: &Files) -> Result<String, FormatError> {
    let printed = printed(path, text, files)?;
    let formatted = keep_comments(text, &printed);
    // Every comment, as often as it is written; the printer may order statements differently.
    let mut kept: std::collections::BTreeMap<String, usize> = Default::default();
    for comment in comment_texts(&formatted) {
        *kept.entry(comment).or_default() += 1;
    }
    for comment in comment_texts(text) {
        match kept.get_mut(&comment) {
            Some(n) if *n > 0 => *n -= 1,
            _ => return Err(FormatError::LostComment(comment)),
        }
    }
    Ok(formatted)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_part_formats_to_its_printed_form_with_its_comments() {
        let text = "// A plate.\npart plate {\n    /// Its width.\n    input width : length = 80mm // nominal\n\n    // The body.\n    sketch s1 on origin.xy {\n        l1 = line(start = [0 mm, 0 mm], end = [80 mm, 0 mm])\n        l2 = line(start = [80 mm, 0 mm], end = [80 mm, 50 mm])\n        l3 = line(start = [80 mm, 50 mm], end = [0 mm, 50 mm])\n        l4 = line(start = [0 mm, 50 mm], end = [0 mm, 0 mm])\n    }\n    feature body = extrude(profile = sketch.s1, distance = 10 mm)\n    output plate = { body = feature.body.body, part_number = \"PL-1\" }\n}\n";
        let files = Files::new();
        let once = format_design("/w/plate.part", text, &files).unwrap();
        assert!(once.contains("/// Its width.\n    input width"), "{once}");
        assert!(once.contains("// nominal"), "{once}");
        assert!(
            once.contains("\n\n    // The body.\n    sketch s1"),
            "{once}"
        );
        assert_eq!(format_design("/w/plate.part", &once, &files).unwrap(), once);
    }

    #[test]
    fn a_file_with_errors_is_left_as_it_is() {
        let err =
            format_design("/w/p.part", "part p {\n    feature = \n}\n", &Files::new()).unwrap_err();
        assert!(matches!(err, FormatError::Errors(_)), "{err:?}");
        assert_eq!(
            format_design("/w/p.txt", "", &Files::new()),
            Err(FormatError::NotDesign)
        );
    }
}
