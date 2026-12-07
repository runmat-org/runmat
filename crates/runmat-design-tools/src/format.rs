//! The canonical formatter for design files (`runmat fmt`). Formatting changes layout only:
//! the formatted file has the same syntax tree as the source, apart from whitespace, comments'
//! placement and `,`/`;` separators ([`same_syntax`]).
//!
//! A file is read into its model, printed by its document printer, and given back its comments
//! and blank-line grouping ([`runmat_language::comments::keep_comments`]). The printed form is
//! the one structured edits write, so a formatted file and an edited file look the same. When
//! the printed form would say something else than the source (an import the model resolved
//! and printed under a new alias, a field the model doesn't hold, fields in another order, a
//! string printed as a name), the formatter keeps the source's lines and only re-indents them
//! ([`reindent`]) instead.
//!
//! A file with errors is not formatted: the formatter reports the errors and leaves the text.
//! A result that would drop a comment is refused the same way.

use crate::{DesignKind, Files};
use runmat_language::comments::{comment_texts, keep_comments};
use runmat_language::lexical::FeaTokenKind;
use runmat_language::tree::{GreenElement, GreenNode};
use runmat_language::Dialect;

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
    /// The formatted text would not have the source's syntax tree.
    Changed,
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
            FormatError::Changed => f.write_str("formatting would change what the file says"),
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

/// One step of a walk over a syntax tree: a node opens or closes, or a token is read.
#[derive(Debug, PartialEq, Eq)]
enum Step<'a> {
    Open(runmat_language::tree::NodeKind),
    Close,
    Token(FeaTokenKind, &'a str),
}

/// Whether a token is layout: trivia (whitespace, newlines, comments), the `,` and `;` that
/// separate items (a newline separates them as well), and the end of the file.
fn is_layout(kind: FeaTokenKind) -> bool {
    kind.is_trivia()
        || matches!(
            kind,
            FeaTokenKind::Comma | FeaTokenKind::Semicolon | FeaTokenKind::EndOfFile
        )
}

fn walk<'a>(node: &'a GreenNode, out: &mut Vec<Step<'a>>) {
    let start = out.len();
    out.push(Step::Open(node.kind()));
    for child in node.children() {
        match child {
            GreenElement::Node(child) => walk(child, out),
            GreenElement::Token(token) if !is_layout(token.kind()) => {
                out.push(Step::Token(token.kind(), token.text()));
            }
            GreenElement::Token(_) => {}
        }
    }
    if out.len() == start + 1 {
        // A node of layout only (a lone separator) says nothing.
        out.truncate(start);
    } else {
        out.push(Step::Close);
    }
}

/// Whether two texts of `dialect` have the same syntax tree apart from layout: the same nodes,
/// and in them the same tokens spelled the same way, ignoring whitespace, comments and the `,`
/// and `;` separators. Formatting keeps this true.
pub fn same_syntax(dialect: Dialect, before: &str, after: &str) -> bool {
    let before = runmat_language::parse_source(dialect, before);
    let after = runmat_language::parse_source(dialect, after);
    let (mut a, mut b) = (Vec::new(), Vec::new());
    walk(&before.tree, &mut a);
    walk(&after.tree, &mut b);
    a == b
}

/// The source with layout fixed and nothing else changed: each line indented four spaces per
/// bracket (`{`, `(`, `[`) open at its start, one less when it starts by closing one; trailing
/// whitespace removed; runs of blank lines cut to one; one newline at the end. Lines that start
/// inside a token (a string or comment over several lines) keep their text.
fn reindent(text: &str) -> String {
    let tokens = runmat_language::lexical::tokenize_design(text);
    let mut out = String::with_capacity(text.len());
    let mut line = String::new();
    let (mut depth, mut at_start, mut blank_lines) = (0usize, true, 0usize);
    for token in tokens.tokens.iter().copied() {
        let lexeme = tokens.lexeme(token);
        match token.kind {
            FeaTokenKind::Trivia(runmat_language::lexical::FeaTriviaKind::Newline) => {
                let finished = line.trim_end();
                if finished.is_empty() {
                    blank_lines += 1;
                } else {
                    if blank_lines > 0 && !out.is_empty() {
                        out.push('\n');
                    }
                    blank_lines = 0;
                    out.push_str(finished);
                    out.push('\n');
                }
                line.clear();
                at_start = true;
            }
            FeaTokenKind::Trivia(runmat_language::lexical::FeaTriviaKind::Whitespace)
                if at_start => {}
            FeaTokenKind::EndOfFile => {}
            kind => {
                let closes = matches!(
                    kind,
                    FeaTokenKind::RightBrace
                        | FeaTokenKind::RightParen
                        | FeaTokenKind::RightBracket
                );
                if at_start {
                    let indent = if closes {
                        depth.saturating_sub(1)
                    } else {
                        depth
                    };
                    line.extend(std::iter::repeat_n(' ', indent * 4));
                    at_start = false;
                }
                line.push_str(lexeme);
                if closes {
                    depth = depth.saturating_sub(1);
                } else if matches!(
                    kind,
                    FeaTokenKind::LeftBrace | FeaTokenKind::LeftParen | FeaTokenKind::LeftBracket
                ) {
                    depth += 1;
                }
                // A comment or string over several lines ends on a line of its own.
                if lexeme.contains('\n') {
                    let (done, rest) = line.rsplit_once('\n').unwrap_or(("", &line));
                    let (done, rest) = (done.to_string(), rest.to_string());
                    if blank_lines > 0 && !out.is_empty() {
                        out.push('\n');
                    }
                    blank_lines = 0;
                    out.push_str(&done);
                    out.push('\n');
                    line = rest;
                }
            }
        }
    }
    let finished = line.trim_end();
    if !finished.is_empty() {
        if blank_lines > 0 && !out.is_empty() {
            out.push('\n');
        }
        out.push_str(finished);
        out.push('\n');
    }
    out
}

/// The canonical text of the design file `path`: its printed form with its comments kept, or,
/// when the printed form would not have the source's syntax tree, the source re-indented.
pub fn format_design(path: &str, text: &str, files: &Files) -> Result<String, FormatError> {
    let dialect = Dialect::for_path(path).ok_or(FormatError::NotDesign)?;
    let printed = printed(path, text, files)?;
    let mut formatted = keep_comments(text, &printed);
    if !same_syntax(dialect, text, &formatted) {
        formatted = reindent(text);
        let visible = |t: &str| t.chars().filter(|c| !c.is_whitespace()).collect::<String>();
        if visible(text) != visible(&formatted) || !same_syntax(dialect, text, &formatted) {
            return Err(FormatError::Changed);
        }
    }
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
    fn reindenting_changes_only_whitespace() {
        let text = "\n\npart p {\n  input w : length = 1 mm   \n\n\n\n      output p = {\nbody = x\n  material = \"a  b\"\n }\n    }";
        let once = reindent(text);
        assert_eq!(
            once,
            "part p {\n    input w : length = 1 mm\n\n    output p = {\n        body = x\n        material = \"a  b\"\n    }\n}\n"
        );
        assert_eq!(reindent(&once), once);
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
