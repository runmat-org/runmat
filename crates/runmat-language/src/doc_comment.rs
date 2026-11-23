//! `///` doc comments (decision 30): the `///` lines directly above a declaration attach to it.
//! The language server shows them in hovers, completion and the outline.
//!
//! ```text
//! /// White oak, air dry.
//! /// Density from the supplier's sheet.
//! material oak = { mass_density = 750 kg/m^3 }
//! ```
//!
//! A doc comment is one or more consecutive `///` lines. It attaches to the statement that
//! starts on the next line; a blank line or a plain `//` line between them detaches it. The text
//! drops `///` and one following space from each line. `////` and longer runs of slashes are
//! plain comments.

use crate::lexical::{tokenize_design, FeaTokenKind, FeaTriviaKind};
use runmat_types::Span;

/// One doc comment and the statement it documents.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DocComment {
    /// The comment's text, its lines joined with `\n`.
    pub text: String,
    /// From the first `///` to the end of the last line.
    pub span: Span,
    /// Where the documented statement starts.
    pub target: usize,
}

/// Whether a comment token's text is a doc comment line.
pub fn is_doc_comment(comment: &str) -> bool {
    comment.starts_with("///") && !comment.starts_with("////")
}

/// The doc comments of a design source, in source order. A `///` block with no statement on the
/// next line documents nothing and is left out.
pub fn doc_comments(source: &str) -> Vec<DocComment> {
    let stream = tokenize_design(source);
    let tokens = &stream.tokens;
    let mut out = Vec::new();
    let mut i = 0;
    while i < tokens.len() {
        let token = &tokens[i];
        let text = &source[token.span.start..token.span.end];
        if token.kind != FeaTokenKind::Trivia(FeaTriviaKind::Comment) || !is_doc_comment(text) {
            i += 1;
            continue;
        }
        // Only whitespace may come before `///` on its line.
        let line_start = source[..token.span.start].rfind('\n').map_or(0, |n| n + 1);
        if !source[line_start..token.span.start].trim().is_empty() {
            i += 1;
            continue;
        }
        let start = token.span.start;
        let mut end = token.span.end;
        let mut lines = vec![doc_line(text)];
        let mut j = i + 1;
        let mut target = None;
        let mut newlines = 0;
        while j < tokens.len() {
            let next = &tokens[j];
            match next.kind {
                FeaTokenKind::Trivia(FeaTriviaKind::Whitespace) => {}
                FeaTokenKind::Trivia(FeaTriviaKind::Newline) => {
                    newlines += 1;
                    if newlines > 1 {
                        break;
                    }
                }
                FeaTokenKind::Trivia(FeaTriviaKind::Comment) => {
                    let line = &source[next.span.start..next.span.end];
                    if !is_doc_comment(line) || newlines != 1 {
                        break;
                    }
                    lines.push(doc_line(line));
                    end = next.span.end;
                    newlines = 0;
                }
                FeaTokenKind::EndOfFile => break,
                _ => {
                    if newlines == 1 {
                        target = Some(next.span.start);
                    }
                    break;
                }
            }
            j += 1;
        }
        if let Some(target) = target {
            out.push(DocComment {
                text: lines.join("\n"),
                span: Span { start, end },
                target,
            });
        }
        i = j.max(i + 1);
    }
    out
}

/// The doc comment of the statement that starts at `start`, if one is written above it.
pub fn doc_comment_at(source: &str, start: usize) -> Option<String> {
    doc_comments(source)
        .into_iter()
        .find(|doc| doc.target == start)
        .map(|doc| doc.text)
}

fn doc_line(comment: &str) -> String {
    let rest = &comment[3..];
    rest.strip_prefix(' ')
        .unwrap_or(rest)
        .trim_end()
        .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn consecutive_lines_attach_to_the_next_statement() {
        let source = "part p {\n    /// White oak, air dry.\n    ///   Indented.\n    input w : length = 1 mm\n}\n";
        let docs = doc_comments(source);
        assert_eq!(docs.len(), 1);
        assert_eq!(docs[0].text, "White oak, air dry.\n  Indented.");
        assert_eq!(&source[docs[0].target..docs[0].target + 5], "input");
        assert_eq!(
            doc_comment_at(source, docs[0].target).as_deref(),
            Some("White oak, air dry.\n  Indented.")
        );
    }

    #[test]
    fn a_blank_line_a_plain_comment_or_trailing_text_detaches_it() {
        let blank = "/// lost\n\npart p {}\n";
        assert!(doc_comments(blank).is_empty());
        let plain = "/// lost\n// plain\npart p {}\n";
        assert!(doc_comments(plain).is_empty());
        let trailing =
            "part p {\n    input w : length = 1 mm /// not a doc\n    input h : length = 2 mm\n}\n";
        assert!(doc_comments(trailing).is_empty());
        let four = "//// plain\npart p {}\n";
        assert!(doc_comments(four).is_empty());
        let end = "part p {}\n/// at the end\n";
        assert!(doc_comments(end).is_empty());
    }
}
