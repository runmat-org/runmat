//! The canonical text of shared declarations. A record prints on one line when it fits in
//! [`WIDTH`] columns and holds no record of more than one field; otherwise one field a line.
//! Numbers and units print as written.

use super::{SharedDecl, SharedKind, SharedValue};
use crate::document::key_text;

const WIDTH: usize = 100;
const INDENT: &str = "    ";

fn one_line(value: &SharedValue) -> String {
    match value {
        SharedValue::Number { text, .. } => text.clone(),
        SharedValue::Quantity { text, unit, .. } => format!("{text} {unit}"),
        SharedValue::Text(text) => crate::json::quote(text),
        SharedValue::Reference(segments) => segments
            .iter()
            .map(|s| key_text(s))
            .collect::<Vec<_>>()
            .join("."),
        SharedValue::List(items) => format!(
            "[{}]",
            items.iter().map(one_line).collect::<Vec<_>>().join(", ")
        ),
        SharedValue::Record(entries) if entries.is_empty() => "{}".into(),
        SharedValue::Record(entries) => format!(
            "{{ {} }}",
            entries
                .iter()
                .map(|(k, v)| format!("{} = {}", key_text(k), one_line(v)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        SharedValue::Expression(text) => text.clone(),
    }
}

/// Whether a value may print on one line: no nested record with more than one field.
fn flat(value: &SharedValue, top: bool) -> bool {
    match value {
        SharedValue::Record(entries) => {
            (top || entries.len() <= 1) && entries.iter().all(|(_, v)| flat(v, false))
        }
        SharedValue::List(items) => items.iter().all(|v| flat(v, true)),
        _ => true,
    }
}

/// `value` at nesting `depth`, starting `column` characters into its line.
fn value_at(value: &SharedValue, depth: usize, column: usize) -> String {
    let line = one_line(value);
    if column + line.len() <= WIDTH && flat(value, true) {
        return line;
    }
    let inner = INDENT.repeat(depth + 1);
    let close = INDENT.repeat(depth);
    match value {
        SharedValue::Record(entries) => {
            let mut out = String::from("{\n");
            for (k, v) in entries {
                let head = format!("{inner}{} = ", key_text(k));
                let column = head.len();
                out.push_str(&head);
                out.push_str(&value_at(v, depth + 1, column));
                out.push('\n');
            }
            out.push_str(&close);
            out.push('}');
            out
        }
        SharedValue::List(items) => {
            let mut out = String::from("[\n");
            for v in items {
                out.push_str(&inner);
                out.push_str(&value_at(v, depth + 1, inner.len()));
                out.push_str(",\n");
            }
            out.push_str(&close);
            out.push(']');
            out
        }
        _ => line,
    }
}

/// A value on one line when it fits, for hovers and messages.
pub fn print_value(value: &SharedValue, depth: usize) -> String {
    value_at(value, depth, 0)
}

/// One shared declaration, `private` and its type included (its `///` comment is the
/// source's, carried by `comments::keep_comments`).
pub fn print_declaration(decl: &SharedDecl) -> String {
    let mut head = String::new();
    if decl.private {
        head.push_str("private ");
    }
    head.push_str(decl.kind.word());
    head.push(' ');
    head.push_str(&key_text(&decl.name));
    if let Some(t) = &decl.type_text {
        head.push_str(" : ");
        head.push_str(t);
    }
    if decl.kind == SharedKind::FeatureDef {
        let body = decl.body.as_deref().unwrap_or("{}");
        let formatted = crate::format_source(
            crate::Dialect::Module,
            &format!("feature_def x {body}\n"),
            Default::default(),
        )
        .source;
        let block = formatted
            .split_once(' ')
            .and_then(|(_, rest)| rest.split_once(' '))
            .map(|(_, block)| block.trim_end().to_string())
            .unwrap_or_else(|| body.to_string());
        return format!("{head} {block}");
    }
    match &decl.value {
        Some(value) => {
            head.push_str(" = ");
            let column = head.len();
            head.push_str(&value_at(value, 0, column));
            head
        }
        None => head,
    }
}

/// Every shared declaration of a module, one after another, as a module prints them after its
/// imports and library entries.
pub fn print_module_declarations(declarations: &[SharedDecl]) -> String {
    let mut out = String::new();
    for decl in declarations {
        out.push_str(&print_declaration(decl));
        out.push('\n');
    }
    out
}
