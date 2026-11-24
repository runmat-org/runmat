//! Validate typed control text and project it into bounded renderer text.

use super::{failure, BuiltinResult};
use crate::builtins::table::categorical_label_view;
use runmat_plot::plots::app_control::MAX_APP_CONTROL_TEXT_BYTES;
use runmat_value::{CharArray, Value};
use std::collections::HashSet;

const MAX_ITEMS: usize = MAX_APP_CONTROL_TEXT_BYTES + 1;

pub(super) fn display(value: &Value, name: &'static str) -> BuiltinResult<String> {
    project(value, false, name)
}

/// Some classic button styles paint only the first element of a cell array
/// or categorical vector. Validate the undisplayed values too: the language
/// property retains the entire input, independent of the paint projection.
pub(super) fn display_first(value: &Value, name: &'static str) -> BuiltinResult<String> {
    project(value, true, name)
}

/// A Tab title shows the first observation of a categorical value; other
/// values are ordinary text.
pub(super) fn tab_title(value: &Value, name: &'static str) -> BuiltinResult<String> {
    if matches!(value, Value::Object(object) if object.is_class(runmat_types::standard::CATEGORICAL))
    {
        return project(value, true, name);
    }
    super::language::text(value, MAX_APP_CONTROL_TEXT_BYTES, name)
}

fn project(value: &Value, first_only: bool, name: &'static str) -> BuiltinResult<String> {
    let mut projection = Projection {
        painted: String::new(),
        validated_bytes: 0,
        first_only,
    };
    match value {
        Value::CharArray(chars) => projection.push(&character_row(chars, name)?, 0, name)?,
        Value::String(string) => {
            projection.push(string.as_str().unwrap_or("<missing>"), 0, name)?
        }
        Value::StringArray(array) => {
            check_inventory(array.data().len(), array.shape(), name)?;
            array
                .validate_layout()
                .map_err(|_| failure(name, "invalid label string-array layout"))?;
            for (index, item) in array.data().iter().enumerate() {
                projection.push(item.as_str().unwrap_or("<missing>"), index, name)?;
            }
        }
        Value::Cell(cell) => {
            check_inventory(cell.data().len(), cell.shape(), name)?;
            cell.validate_layout()
                .map_err(|_| failure(name, "invalid label cell-array layout"))?;
            for (index, value) in cell.iter_column_major().enumerate() {
                let Value::CharArray(chars) = value else {
                    return Err(failure(name, "label text cells must contain character vectors"));
                };
                projection.push(&character_row(chars, name)?, index, name)?;
            }
        }
        Value::Object(object) if object.is_class(runmat_types::standard::CATEGORICAL) => {
            // Retain only the native categorical storage; an object carrying
            // additional properties or dynamic payload cannot use this port.
            if object.property_count() != 4
                || object.dynamic_property_count() != 0
                || object.selected_class().is_some()
                || !matches!(object.property("Ordinal"), Some(Value::Bool(_)))
                || !matches!(object.property("Protected"), Some(Value::Bool(_)))
            {
                return Err(failure(name, "label text requires a native categorical"));
            }
            let Value::StringArray(dictionary) = object.property("Categories")
                .ok_or_else(|| failure(name, "label categorical requires a category dictionary"))?
            else {
                return Err(failure(name, "label categorical requires a category dictionary"));
            };
            check_inventory(dictionary.data().len(), dictionary.shape(), name)?;
            let labels = categorical_label_view(object)?;
            check_inventory(labels.len(), labels.shape(), name)?;
            if !projection.first_only && !matches!(labels.shape(), [_] | [1, _] | [_, 1] | [0, 0]) {
                return Err(failure(name, "label categorical text must be a vector"));
            }
            // The live property retains the entire original dictionary even
            // when only a few of its categories appear in the painted text.
            let mut retained_bytes = 0usize;
            let mut seen = HashSet::with_capacity(dictionary.data().len());
            for category in dictionary.data() {
                let text = category
                    .as_str()
                    .filter(|text| !text.is_empty())
                    .ok_or_else(|| failure(name, "invalid label categorical dictionary"))?;
                retained_bytes = bounded_size(retained_bytes, text.len(), name)?;
                if !seen.insert(text) {
                    return Err(failure(name, "invalid label categorical dictionary"));
                }
            }
            for index in 0..labels.len() {
                let line = labels.observation_label_at(index)?.unwrap_or("<undefined>");
                projection.push(line, index, name)?;
            }
        }
        _ => {
            return Err(failure(
                name,
                "label text requires a character vector, text string array, character cells or categorical vector",
            ))
        }
    }
    Ok(projection.painted)
}

fn check_inventory(count: usize, shape: &[usize], name: &'static str) -> BuiltinResult<()> {
    if count > MAX_ITEMS || shape.len() > 32 {
        return Err(failure(
            name,
            "label text inventory exceeds the admitted bound",
        ));
    }
    Ok(())
}

fn character_row(chars: &CharArray, name: &'static str) -> BuiltinResult<String> {
    if !matches!(chars.shape(), [1, _] | [0, 0]) || chars.data().len() > MAX_APP_CONTROL_TEXT_BYTES
    {
        return Err(failure(name, "expected a bounded character vector"));
    }
    chars
        .validate_layout()
        .map_err(|_| failure(name, "invalid label character-vector layout"))?;
    let line = runmat_value::decode_utf16_code_units(chars.data())
        .map_err(|_| failure(name, "label text contains invalid UTF-16"))?;
    bounded_size(0, line.len(), name)?;
    Ok(line)
}

struct Projection {
    painted: String,
    validated_bytes: usize,
    first_only: bool,
}

impl Projection {
    fn push(&mut self, item: &str, index: usize, name: &'static str) -> BuiltinResult<()> {
        let separator = index != 0;
        self.validated_bytes = bounded_size(
            bounded_size(self.validated_bytes, usize::from(separator), name)?,
            item.len(),
            name,
        )?;
        if self.first_only && separator {
            return Ok(());
        }
        if separator {
            self.painted.push('\n');
        }
        self.painted.push_str(item);
        Ok(())
    }
}

fn bounded_size(left: usize, right: usize, name: &'static str) -> BuiltinResult<usize> {
    left.checked_add(right)
        .filter(|bytes| *bytes <= MAX_APP_CONTROL_TEXT_BYTES)
        .ok_or_else(|| failure(name, "label text exceeds the admitted UTF-8 size"))
}
