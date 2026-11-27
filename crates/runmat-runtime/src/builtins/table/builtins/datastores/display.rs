//! Command-window display of datastore handles, following the property
//! displays of the imageDatastore and augmentedImageDatastore references:
//! `ImageDatastore with properties:`, right-aligned property names, file
//! lists in braces with at most three entries, and inline categorical labels.

use runmat_value::{ObjectInstance, Value};

use super::{image::label_set, snapshot};

const SHOWN: usize = 3;

fn quoted(value: &Value) -> Option<String> {
    crate::builtins::deep_learning::scalar_text(value, "display").ok()
}

/// A one-line rendering of simple values; `None` defers to the shared member
/// renderer.
pub(crate) fn inline(value: &Value) -> Option<String> {
    match value {
        Value::CharArray(chars) if chars.rows <= 1 => {
            Some(format!("'{}'", quoted(value).unwrap_or_default()))
        }
        Value::String(_) => Some(format!("\"{}\"", quoted(value)?)),
        Value::StringArray(array)
            if array.shape().first() == Some(&1) && array.data().len() <= 10 =>
        {
            let items = array
                .data()
                .iter()
                .map(|element| element.as_str().map(|text| format!("\"{text}\"")))
                .collect::<Option<Vec<_>>>()?;
            Some(format!("[{}]", items.join("    ")))
        }
        Value::Num(number) if number.fract() == 0.0 && number.abs() < 1e15 => {
            Some(format!("{}", *number as i64))
        }
        Value::Bool(flag) => Some(u8::from(*flag).to_string()),
        Value::LogicalArray(array) if array.shape.first() == Some(&1) && array.data.len() <= 10 => {
            Some(format!(
                "[{}]",
                array
                    .data
                    .iter()
                    .map(|v| v.to_string())
                    .collect::<Vec<_>>()
                    .join(" ")
            ))
        }
        Value::Tensor(tensor)
            if tensor.shape().first() == Some(&1) && (2..=10).contains(&tensor.len()) =>
        {
            let values = tensor.as_f64_slice()?;
            if values.iter().any(|v| v.fract() != 0.0) {
                return None;
            }
            Some(format!(
                "[{}]",
                values
                    .iter()
                    .map(|v| format!("{}", *v as i64))
                    .collect::<Vec<_>>()
                    .join(" ")
            ))
        }
        Value::Cell(cell) if cell.data().is_empty() => Some("{}".into()),
        Value::Cell(cell) if cell.rows == 1 && cell.cols <= 10 => {
            let items = cell
                .data()
                .iter()
                .map(|element| match element {
                    Value::CharArray(chars) if chars.data().is_empty() => Some("''".to_owned()),
                    Value::CharArray(_) => quoted(element).map(|text| format!("'{text}'")),
                    _ => None,
                })
                .collect::<Option<Vec<_>>>()?;
            Some(format!("{{{}}}", items.join("  ")))
        }
        Value::FunctionHandle(handle) => {
            let name = handle.to_string();
            Some(if name.starts_with('@') {
                name
            } else {
                format!("@{name}")
            })
        }
        _ => None,
    }
}

/// Property lines `    <name>: <value>` with names right-aligned to `width`.
pub(crate) fn property_lines(
    object: &ObjectInstance,
    names: &[&str],
    width: usize,
    lines: &mut Vec<String>,
) {
    for &name in names {
        let Some(value) = object.property(name) else {
            continue;
        };
        let padded = format!("{name:>width$}");
        let indent = " ".repeat(4 + width + 2);
        if name == "Labels" {
            if let Ok(Some(set)) = label_set(value, "display") {
                let shown: Vec<String> = set
                    .labels
                    .iter()
                    .take(SHOWN)
                    .map(|label| label.clone().unwrap_or_else(|| "<undefined>".into()))
                    .collect();
                let more = set.labels.len().saturating_sub(SHOWN);
                let tail = if more > 0 {
                    format!("; ... and {more} more categorical")
                } else {
                    String::new()
                };
                lines.push(format!("    {padded}: [{}{tail}]", shown.join("; ")));
                continue;
            }
        }
        if let Value::Cell(cell) = value {
            if cell.cols == 1 && !cell.data().is_empty() && (name == "Files" || name == "Folders") {
                lines.push(format!("    {padded}: {{"));
                let total = cell.data().len();
                for (index, element) in cell.data().iter().take(SHOWN).enumerate() {
                    let separator = if index + 1 < total.min(SHOWN) {
                        ";"
                    } else {
                        ""
                    };
                    lines.push(format!(
                        "{indent}'{}'{separator}",
                        quoted(element).unwrap_or_default()
                    ));
                }
                if total > SHOWN {
                    lines.push(format!("{indent} ... and {} more", total - SHOWN));
                }
                lines.push(format!("{indent}}}"));
                continue;
            }
        }
        match inline(value) {
            Some(text) => lines.push(format!("    {padded}: {text}")),
            None => lines.extend(crate::builtins::io::disp::format_member_lines(
                &padded, value,
            )),
        }
    }
}

/// Display lines of a datastore handle, or `None` for other values.
pub(crate) fn display_lines(value: &Value) -> Option<Vec<String>> {
    let kind = super::kind_of(value)?;
    let Value::HandleObject(handle) = value else {
        return None;
    };
    let object = snapshot(handle, "display").ok()?;
    let class = kind.class();
    let name = class
        .display_name()
        .rsplit('.')
        .next()
        .unwrap_or(class.display_name())
        .to_string();
    let names = kind.public();
    let width = names.iter().map(|n| n.len()).max().unwrap_or(0);
    let mut lines = vec![format!("  {name} with properties:"), String::new()];
    property_lines(&object, names, width, &mut lines);
    Some(lines)
}
