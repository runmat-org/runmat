//! Project a typed live Label.Text value into bounded, plain renderer text.

use super::{failure, BuiltinResult};
use crate::builtins::table::categorical_label_view;
use runmat_plot::plots::app_control::MAX_APP_CONTROL_TEXT_BYTES;
use runmat_value::{CharArray, Value};
use std::collections::HashSet;

const MAX_ITEMS: usize = MAX_APP_CONTROL_TEXT_BYTES + 1;

pub(super) fn display(value: &Value, name: &'static str) -> BuiltinResult<String> {
    let mut text = String::new();
    match value {
        Value::CharArray(chars) => append(&mut text, &character_row(chars, name)?, false, name)?,
        Value::String(string) => {
            append(&mut text, string.as_str().unwrap_or("<missing>"), false, name)?
        }
        Value::StringArray(array) => {
            check_inventory(array.data().len(), array.shape(), name)?;
            array
                .validate_layout()
                .map_err(|_| failure(name, "invalid label string-array layout"))?;
            for (index, item) in array.data().iter().enumerate() {
                append(&mut text, item.as_str().unwrap_or("<missing>"), index != 0, name)?;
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
                append(&mut text, &character_row(chars, name)?, index != 0, name)?;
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
            if !matches!(labels.shape(), [_] | [1, _] | [_, 1] | [0, 0]) {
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
                append(&mut text, line, index != 0, name)?;
            }
        }
        _ => {
            return Err(failure(
                name,
                "label text requires a character vector, text string array, character cells or categorical vector",
            ))
        }
    }
    Ok(text)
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

fn append(text: &mut String, line: &str, separator: bool, name: &'static str) -> BuiltinResult<()> {
    bounded_size(text.len(), line.len() + usize::from(separator), name)?;
    if separator {
        text.push('\n');
    }
    text.push_str(line);
    Ok(())
}

fn bounded_size(left: usize, right: usize, name: &'static str) -> BuiltinResult<usize> {
    left.checked_add(right)
        .filter(|bytes| *bytes <= MAX_APP_CONTROL_TEXT_BYTES)
        .ok_or_else(|| failure(name, "label text exceeds the admitted UTF-8 size"))
}
