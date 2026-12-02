//! Text-typed table predictors (string, categorical, cellstr) as
//! categorical predictor codes. A categorical array keeps its category
//! order; string and cellstr levels are the sorted unique values. Missing
//! text (`<missing>`, `<undefined>` or an empty cell) is NaN.

use runmat_value::Value;

use super::fitctree_invalid;
use crate::BuiltinResult;

/// Observation labels and, for categoricals, the declared levels.
type TextLabels = (Vec<Option<String>>, Option<Vec<String>>);

/// Labels of a text-typed column, `None` for a non-text value. `None`
/// entries are missing observations.
fn labels(value: &Value) -> BuiltinResult<Option<TextLabels>> {
    match value {
        Value::StringArray(array) => Ok(Some((
            array
                .data()
                .iter()
                .map(|s| s.as_str().map(str::to_owned))
                .collect(),
            None,
        ))),
        Value::String(text) => Ok(Some((vec![text.as_str().map(str::to_owned)], None))),
        Value::Cell(cells) => {
            let mut out = Vec::with_capacity(cells.data().len());
            for cell in cells.data().iter() {
                match cell {
                    Value::CharArray(chars) if chars.rows <= 1 => {
                        let text =
                            crate::builtins::strings::core::compat::scalar_text(cell, "fitctree")?;
                        out.push(Some(text).filter(|t| !t.is_empty()));
                    }
                    Value::String(_) => out.push(
                        crate::builtins::strings::core::compat::scalar_text(cell, "fitctree").ok(),
                    ),
                    _ => return Err(fitctree_invalid(
                        "fitctree: cell array predictors must be cell arrays of character vectors",
                    )),
                }
            }
            Ok(Some((out, None)))
        }
        Value::Object(object) if object.class_name().display_name() == "categorical" => {
            let view = crate::builtins::table::categorical_label_view(object)?;
            let mut out = Vec::with_capacity(view.len());
            for i in 0..view.len() {
                out.push(view.observation_label_at(i)?.map(str::to_owned));
            }
            let categories = match object.properties().get("Categories") {
                Some(Value::StringArray(array)) => array
                    .data()
                    .iter()
                    .filter_map(|s| s.as_str().map(str::to_owned))
                    .collect(),
                _ => {
                    let mut seen: Vec<String> = out.iter().flatten().cloned().collect();
                    seen.sort();
                    seen.dedup();
                    seen
                }
            };
            Ok(Some((out, Some(categories))))
        }
        _ => Ok(None),
    }
}

/// Levels and 1-based codes of a text-typed column. With `known` levels
/// (prediction), a value outside them is NaN, which predict treats as an
/// unseen level.
pub(super) fn encode(
    value: &Value,
    known: Option<&[String]>,
) -> BuiltinResult<Option<(Vec<String>, Vec<f64>)>> {
    let Some((labels, categories)) = labels(value)? else {
        return Ok(None);
    };
    let levels = match (known, categories) {
        (Some(known), _) => known.to_vec(),
        (None, Some(categories)) => categories,
        (None, None) => {
            let mut levels: Vec<String> = labels.iter().flatten().cloned().collect();
            levels.sort();
            levels.dedup();
            levels
        }
    };
    let codes = labels
        .iter()
        .map(|label| {
            label
                .as_ref()
                .and_then(|l| levels.iter().position(|level| level == l))
                .map_or(f64::NAN, |i| (i + 1) as f64)
        })
        .collect();
    Ok(Some((levels, codes)))
}
