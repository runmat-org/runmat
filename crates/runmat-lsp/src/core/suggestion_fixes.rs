//! Quick fixes the diagnostic text already states (decision 31), the same in every design file
//! type:
//!
//! - **A replacement.** A message that says what to write in place of what is written (``a part
//!   wired in the field writes `wiring = field` in place of `package = none` ``) offers that
//!   rewrite when the replaced text is on the diagnostic's lines.
//! - **The nearest name.** A message that suggests a name (``did you mean `width`?``) or lists the
//!   names a field takes (``unknown field `widht`, expected one of `width`, `depth` ``) offers the
//!   closest one, when it is close.
//!
//! Each fix replaces text on the diagnostic's own lines only, so it never reaches another
//! statement. Titles are plain text, as in [`super::unit_fixes`].

use lsp_types::{
    CodeAction, CodeActionKind, CodeActionOrCommand, Diagnostic, Range, TextEdit, Url,
    WorkspaceEdit,
};
use std::collections::HashMap;

use super::position::{offset_to_position, position_to_offset};

/// The replacement and nearest-name quick fixes for `diagnostics` that touch `range`.
pub fn suggestion_code_actions(
    uri: &Url,
    source: &str,
    diagnostics: &[Diagnostic],
    range: Range,
) -> Vec<CodeActionOrCommand> {
    let mut actions = Vec::new();
    for diagnostic in diagnostics {
        if diagnostic.range.end < range.start || range.end < diagnostic.range.start {
            continue;
        }
        let start = position_to_offset(source, &diagnostic.range.start);
        let end = position_to_offset(source, &diagnostic.range.end);
        let lines = line_bounds(source, start, end);
        for (from, to) in replacements(&diagnostic.message) {
            let Some(at) = only_match(&source[lines.0..lines.1], &from) else {
                continue;
            };
            let at = lines.0 + at;
            actions.push(action(uri, source, diagnostic, (at, at + from.len()), &to));
        }
        if let Some((written, name)) = nearest_name(&diagnostic.message) {
            let marked = source.get(start..end).unwrap_or("");
            let at = if marked == written {
                Some(start)
            } else {
                only_word(&source[lines.0..lines.1], &written).map(|at| lines.0 + at)
            };
            if let Some(at) = at {
                actions.push(action(
                    uri,
                    source,
                    diagnostic,
                    (at, at + written.len()),
                    &name,
                ));
            }
        }
    }
    actions
}

fn action(
    uri: &Url,
    source: &str,
    diagnostic: &Diagnostic,
    (start, end): (usize, usize),
    text: &str,
) -> CodeActionOrCommand {
    let edit = TextEdit {
        range: Range::new(
            offset_to_position(source, start),
            offset_to_position(source, end),
        ),
        new_text: text.to_string(),
    };
    CodeActionOrCommand::CodeAction(CodeAction {
        title: format!("Write {text}"),
        kind: Some(CodeActionKind::QUICKFIX),
        diagnostics: Some(vec![diagnostic.clone()]),
        edit: Some(WorkspaceEdit {
            changes: Some(HashMap::from([(uri.clone(), vec![edit])])),
            ..WorkspaceEdit::default()
        }),
        is_preferred: Some(true),
        ..CodeAction::default()
    })
}

/// From the start of the line holding `start` to the end of the line holding `end`.
fn line_bounds(source: &str, start: usize, end: usize) -> (usize, usize) {
    let start = start.min(source.len());
    let end = end.clamp(start, source.len());
    let from = source[..start].rfind('\n').map_or(0, |n| n + 1);
    let to = source[end..].find('\n').map_or(source.len(), |n| end + n);
    (from, to)
}

/// The code-marked spans of a message, in order.
fn marked(message: &str) -> Vec<(usize, &str)> {
    let mut out = Vec::new();
    let mut rest = message;
    let mut offset = 0;
    while let Some(open) = rest.find('`') {
        let after = &rest[open + 1..];
        let Some(close) = after.find('`') else { break };
        out.push((offset + open, &after[..close]));
        let consumed = open + 1 + close + 1;
        offset += consumed;
        rest = &rest[consumed..];
    }
    out
}

/// `` `A` in place of `B` `` pairs: write A where B is written.
fn replacements(message: &str) -> Vec<(String, String)> {
    let spans = marked(message);
    let mut out = Vec::new();
    for pair in spans.windows(2) {
        let (at, new) = pair[0];
        let (next, old) = pair[1];
        let between = &message[at + new.len() + 2..next];
        if between == " in place of " && !old.is_empty() && !new.is_empty() {
            out.push((old.to_string(), new.to_string()));
        }
    }
    out
}

/// The name written and the closest suggestion: ``did you mean `x`?`` after a marked name, or
/// ``unknown field `x`, expected one of `a`, `b` `` (and ``expected `a` or `b` ``).
fn nearest_name(message: &str) -> Option<(String, String)> {
    let spans = marked(message);
    let (written_at, written) = *spans.first()?;
    let rest = &message[written_at..];
    if let Some(i) = rest.find("did you mean `") {
        let name = rest[i + "did you mean `".len()..].split('`').next()?;
        return close_enough(written, name).then(|| (written.to_string(), name.to_string()));
    }
    let expected = rest.find("expected ")?;
    let candidates: Vec<&str> = spans
        .iter()
        .filter(|(at, _)| *at > written_at + expected)
        .map(|(_, name)| *name)
        .collect();
    let best = candidates
        .iter()
        .min_by_key(|name| distance(written, name))?;
    close_enough(written, best).then(|| (written.to_string(), (*best).to_string()))
}

/// Whether `name` is a plausible correction of `written`: at most a third of its letters off.
fn close_enough(written: &str, name: &str) -> bool {
    let d = distance(written, name);
    written != name && d > 0 && d <= (written.chars().count().max(3) / 3).max(1)
}

/// Edit distance (insertions, deletions, substitutions and adjacent swaps).
fn distance(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let mut d = vec![vec![0usize; b.len() + 1]; a.len() + 1];
    for (i, row) in d.iter_mut().enumerate() {
        row[0] = i;
    }
    for (j, cell) in d[0].iter_mut().enumerate() {
        *cell = j;
    }
    for i in 1..=a.len() {
        for j in 1..=b.len() {
            let cost = usize::from(a[i - 1] != b[j - 1]);
            let mut best = (d[i - 1][j] + 1)
                .min(d[i][j - 1] + 1)
                .min(d[i - 1][j - 1] + cost);
            if i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1] {
                best = best.min(d[i - 2][j - 2] + 1);
            }
            d[i][j] = best;
        }
    }
    d[a.len()][b.len()]
}

/// The offset of `needle` in `text` when it occurs exactly once.
fn only_match(text: &str, needle: &str) -> Option<usize> {
    let first = text.find(needle)?;
    (!text[first + 1..].contains(needle)).then_some(first)
}

/// The offset of `word` in `text` as a whole word, when it occurs exactly once so.
fn only_word(text: &str, word: &str) -> Option<usize> {
    let is_word = |c: char| c.is_alphanumeric() || c == '_';
    let hits: Vec<usize> = text
        .match_indices(word)
        .map(|(at, _)| at)
        .filter(|&at| {
            !text[..at].chars().next_back().is_some_and(is_word)
                && !text[at + word.len()..].chars().next().is_some_and(is_word)
        })
        .collect();
    (hits.len() == 1).then(|| hits[0])
}

#[cfg(test)]
mod tests {
    use super::*;
    use lsp_types::Position;

    fn fixes(source: &str, message: &str, start: usize, end: usize) -> Vec<(String, String)> {
        let uri = Url::parse("file:///p/b.circuit").unwrap();
        let diagnostic = Diagnostic {
            range: Range::new(
                offset_to_position(source, start),
                offset_to_position(source, end),
            ),
            message: message.into(),
            ..Diagnostic::default()
        };
        suggestion_code_actions(
            &uri,
            source,
            &[diagnostic],
            Range::new(
                Position::new(0, 0),
                offset_to_position(source, source.len()),
            ),
        )
        .into_iter()
        .map(|action| match action {
            CodeActionOrCommand::CodeAction(a) => {
                let edit = &a.edit.unwrap().changes.unwrap()[&uri][0];
                let from = position_to_offset(source, &edit.range.start);
                let to = position_to_offset(source, &edit.range.end);
                (
                    a.title,
                    format!("{}{}{}", &source[..from], edit.new_text, &source[to..]),
                )
            }
            other => panic!("{other:?}"),
        })
        .collect()
    }

    #[test]
    fn a_stated_replacement_rewrites_the_line() {
        let source = "part \"R\" = {\n    package = none\n    pins = []\n}\n";
        let at = source.find("none").unwrap();
        let out = fixes(
            source,
            "part `R`: a part wired in the field writes `wiring = field` in place of `package = none`",
            at,
            at + 4,
        );
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].0, "Write wiring = field");
        assert_eq!(
            out[0].1,
            "part \"R\" = {\n    wiring = field\n    pins = []\n}\n"
        );
    }

    #[test]
    fn the_nearest_expected_name_replaces_a_misspelled_one() {
        let source = "part p {\n    output o = { bdy = feature.b.body }\n}\n";
        let at = source.find("bdy").unwrap();
        let out = fixes(
            source,
            "unknown field `bdy`, expected one of `body`, `part_number`, `material`",
            at,
            at + 3,
        );
        assert_eq!(out.len(), 1);
        assert_eq!(
            out[0].1,
            "part p {\n    output o = { body = feature.b.body }\n}\n"
        );
        let far = fixes(
            source,
            "unknown field `bdy`, expected one of `material`",
            at,
            at + 3,
        );
        assert!(far.is_empty());
        let meant = fixes(
            source,
            "`bdy` is not a field; did you mean `body`?",
            at,
            at + 3,
        );
        assert_eq!(meant.len(), 1);
    }
}
