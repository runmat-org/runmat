//! `key = value` settings in blocks (`tetrahedra { target_size = 3 mm }`) and records (a
//! material's `elastic = { youngs_modulus = 90 GPa, poisson_ratio = 0.3 }`).

use super::locate::{body_of, compact};
use super::{fail, FeaEditError};
use crate::edit::{block_statements, indentation_at, insert_statement, remove_statement, TextEdit};
use crate::lexical::FeaTokenKind;
use crate::tree::{NodeKind, SyntaxElement, SyntaxNode};
use runmat_types::Span;

/// The edits that set `keys` (a path into nested records) to `value` in `node`'s body, or remove
/// the setting when `value` is `None`. A missing setting (or group record) is added.
pub(super) fn set(
    source: &str,
    node: &SyntaxNode,
    keys: &[String],
    value: Option<&str>,
) -> Result<Vec<TextEdit>, FeaEditError> {
    let Some(container) = body_of(node) else {
        return fail("the declaration has no body to set a value in");
    };
    set_in(source, &container, keys, value)
}

fn set_in(
    source: &str,
    container: &SyntaxNode,
    keys: &[String],
    value: Option<&str>,
) -> Result<Vec<TextEdit>, FeaEditError> {
    let Some((key, rest)) = keys.split_first() else {
        return fail("the edit names no setting");
    };
    let existing = entries(container)
        .into_iter()
        .find(|(name, _)| name == key)
        .map(|(_, entry)| entry);
    match (existing, value) {
        (Some(entry), _) if !rest.is_empty() => match value_node(&entry) {
            Some(record) if record.kind() == NodeKind::Record => {
                set_in(source, &record, rest, value)
            }
            _ => fail(format!("`{key}` is not a group of settings")),
        },
        (Some(entry), Some(value)) => match value_node(&entry) {
            Some(old) => Ok(vec![TextEdit::replace(old.trimmed_span(), value)]),
            None => fail(format!("`{key}` has no value to replace")),
        },
        (Some(entry), None) => Ok(vec![remove_entry(source, container, &entry)]),
        (None, None) => Ok(Vec::new()),
        (None, Some(value)) => {
            // A missing group is written with the one setting in it.
            let mut text = value.to_owned();
            for inner in rest.iter().rev() {
                text = format!("{{ {inner} = {text} }}");
            }
            Ok(vec![insert_entry(
                source,
                container,
                &format!("{key} = {text}"),
            )])
        }
    }
}

/// The settings directly in a block (its assignments) or a record (its entries), by key.
fn entries(container: &SyntaxNode) -> Vec<(String, SyntaxNode)> {
    match container.kind() {
        NodeKind::Record => container
            .children_of(NodeKind::RecordEntry)
            .filter_map(|entry| {
                Some((entry.child(NodeKind::Name)?.text().trim().to_owned(), entry))
            })
            .collect(),
        _ => block_statements(container)
            .into_iter()
            .filter(|s| s.kind() == NodeKind::Assignment)
            .filter_map(|s| Some((compact(&s.child(NodeKind::Path)?), s)))
            .collect(),
    }
}

/// The value expression of an assignment or record entry: its last child node after the key.
fn value_node(entry: &SyntaxNode) -> Option<SyntaxNode> {
    entry
        .children()
        .filter(|c| !matches!(c.kind(), NodeKind::Path | NodeKind::Name))
        .last()
}

fn insert_entry(source: &str, container: &SyntaxNode, text: &str) -> TextEdit {
    if container.kind() != NodeKind::Record {
        return insert_statement(source, container, usize::MAX, text);
    }
    let span = container.trimmed_span();
    let close = span.end.saturating_sub(1);
    let entries: Vec<SyntaxNode> = container.children_of(NodeKind::RecordEntry).collect();
    if source[span.start..span.end].contains('\n') {
        // A record written one entry per line takes the new entry on its own line.
        let indent = match entries.first() {
            Some(first) => indentation_at(source, first.trimmed_span().start).to_owned(),
            None => format!("{}    ", indentation_at(source, span.start)),
        };
        let line_start = source[..close].rfind('\n').map_or(0, |i| i + 1);
        if source[line_start..close].trim().is_empty() {
            return TextEdit::insert(line_start, format!("{indent}{text}\n"));
        }
        return TextEdit::insert(close, format!("\n{indent}{text}\n"));
    }
    match entries.last() {
        Some(last) => TextEdit::insert(last.trimmed_span().end, format!(", {text}")),
        None => TextEdit::replace(span, format!("{{ {text} }}")),
    }
}

/// Removes a setting: an assignment with its lines, a record entry with the comma that joins it
/// to its neighbour.
fn remove_entry(source: &str, container: &SyntaxNode, entry: &SyntaxNode) -> TextEdit {
    if container.kind() != NodeKind::Record {
        return remove_statement(source, entry);
    }
    let elements: Vec<SyntaxElement> = container.children_with_tokens().collect();
    let at = elements
        .iter()
        .position(|e| matches!(e, SyntaxElement::Node(n) if n == entry));
    let significant = |e: &SyntaxElement| match e {
        SyntaxElement::Token(t) => !t.kind().is_trivia(),
        SyntaxElement::Node(_) => true,
    };
    let is_comma =
        |e: &SyntaxElement| matches!(e, SyntaxElement::Token(t) if t.kind() == FeaTokenKind::Comma);
    let span = entry.trimmed_span();
    if let Some(at) = at {
        let after = elements[at + 1..].iter().find(|e| significant(e));
        if let Some(comma) = after.filter(|e| is_comma(e)) {
            let mut end = comma.span().end;
            while source[end..].starts_with(' ') {
                end += 1;
            }
            return TextEdit::delete(Span {
                start: span.start,
                end,
            });
        }
        let before = elements[..at].iter().rev().find(|e| significant(e));
        if let Some(comma) = before.filter(|e| is_comma(e)) {
            return TextEdit::delete(Span {
                start: comma.span().start,
                end: span.end,
            });
        }
    }
    remove_statement(source, entry)
}
