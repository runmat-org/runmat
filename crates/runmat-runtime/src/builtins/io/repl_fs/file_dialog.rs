use std::path::{Path, PathBuf};

use runmat_filesystem::OpenFileDialogFilter;
use runmat_value::{CellArray, Value};

use crate::{BuiltinResult, RuntimeError};

#[path = "inputdlg.rs"]
pub(crate) mod inputdlg;
#[path = "questdlg.rs"]
pub(crate) mod questdlg;
#[path = "clipboard.rs"]
pub(crate) mod clipboard;
pub(crate) mod demo;
pub(crate) mod web;

#[cfg(test)]
mod selected_context_tests;

pub(crate) type ErrorMapper = fn(String) -> RuntimeError;

fn dialog_text(value: &Value, role: &str, invalid: ErrorMapper) -> BuiltinResult<String> {
    if let Value::CharArray(chars) = value {
        chars.validate_layout().map_err(invalid)?;
        if chars.rows == 0 && chars.cols == 0 {
            return Ok(String::new());
        }
    }
    scalar_text(value, role, invalid)
}

fn dialog_text_array(
    value: &Value,
    role: &str,
    allow_char_vector: bool,
    invalid: ErrorMapper,
) -> BuiltinResult<Vec<String>> {
    match value {
        Value::StringArray(array) => {
            array.validate_layout().map_err(invalid)?;
            array
                .data()
                .iter()
                .map(|item| {
                    item.as_str()
                        .map(str::to_owned)
                        .ok_or_else(|| invalid(format!("{role} cannot contain missing strings")))
                })
                .collect()
        }
        Value::Cell(array) => {
            array.validate_layout().map_err(invalid)?;
            (0..array.data().len())
                .map(|index| match array.get_column_major(index) {
                    Some(item @ Value::CharArray(_)) => dialog_text(item, role, invalid),
                    _ => Err(invalid(format!(
                        "{role} cells must contain character vectors"
                    ))),
                })
                .collect()
        }
        Value::String(_) => Ok(vec![dialog_text(value, role, invalid)?]),
        _ if allow_char_vector => Ok(vec![dialog_text(value, role, invalid)?]),
        _ => Err(invalid(format!(
            "{role} must be a string array or a cell array of character vectors"
        ))),
    }
}

pub(crate) fn parse_filter_spec(
    value: &Value,
    invalid_argument: ErrorMapper,
) -> BuiltinResult<Vec<OpenFileDialogFilter>> {
    match value {
        Value::Cell(cell) => parse_filter_cell(cell, invalid_argument),
        other => {
            let text = scalar_text(other, "filter", invalid_argument)?;
            Ok(vec![filter_from_pattern(&text, None)])
        }
    }
}

fn parse_filter_cell(
    cell: &CellArray,
    invalid_argument: ErrorMapper,
) -> BuiltinResult<Vec<OpenFileDialogFilter>> {
    if cell.data().is_empty() {
        return Ok(default_filters());
    }
    if crate::builtins::common::shape::effective_rank(&cell.shape) > 2
        || cell.cols == 0
        || cell.cols > 2
    {
        return Err(invalid_argument(
            "filter cell array must have one or two columns".to_string(),
        ));
    }
    let mut filters = Vec::with_capacity(cell.rows);
    for row in 0..cell.rows {
        let pattern_value = cell.get(row, 0).map_err(invalid_argument)?;
        let pattern = scalar_text(&pattern_value, "filter pattern", invalid_argument)?;
        let description = if cell.cols == 2 {
            let description_value = cell.get(row, 1).map_err(invalid_argument)?;
            Some(scalar_text(
                &description_value,
                "filter description",
                invalid_argument,
            )?)
        } else {
            None
        };
        filters.push(filter_from_pattern(&pattern, description));
    }
    Ok(filters)
}

fn filter_from_pattern(pattern: &str, description: Option<String>) -> OpenFileDialogFilter {
    let patterns = split_filter_patterns(pattern);
    OpenFileDialogFilter {
        patterns,
        description,
    }
}

fn split_filter_patterns(pattern: &str) -> Vec<String> {
    let mut patterns = pattern
        .split(';')
        .map(str::trim)
        .filter(|part| !part.is_empty())
        .map(str::to_string)
        .collect::<Vec<_>>();
    if patterns.is_empty() {
        patterns.push("*.*".to_string());
    }
    patterns
}

pub(crate) fn default_filters() -> Vec<OpenFileDialogFilter> {
    vec![OpenFileDialogFilter {
        patterns: vec!["*.*".to_string()],
        description: Some("All Files".to_string()),
    }]
}

pub(crate) fn try_scalar_text(
    value: &Value,
    context: &str,
    invalid_argument: impl FnOnce(String) -> RuntimeError,
) -> BuiltinResult<Option<String>> {
    match value {
        Value::String(runmat_value::StringElement::Text(text)) => {
            Ok(Some(text.as_str().to_owned()))
        }
        Value::CharArray(chars)
            if chars.rows == 1
                && crate::builtins::common::shape::effective_rank(&chars.shape) <= 2 =>
        {
            crate::builtins::io::utf16::decode_utf16_with_error(chars.data(), || {
                invalid_argument(format!("{context} contains malformed UTF-16 text"))
            })
            .map(Some)
        }
        Value::StringArray(array) if array.data().len() == 1 && !array.data()[0].is_missing() => {
            Ok(Some(
                array.data()[0]
                    .text_ref()
                    .expect("checked nonmissing scalar string")
                    .as_str()
                    .to_owned(),
            ))
        }
        _ => Ok(None),
    }
}

pub(crate) fn scalar_text(
    value: &Value,
    context: &str,
    invalid_argument: ErrorMapper,
) -> BuiltinResult<String> {
    try_scalar_text(value, context, invalid_argument)?.ok_or_else(|| {
        invalid_argument(format!(
            "{context} must be a character vector or string scalar"
        ))
    })
}

pub(crate) struct SelectedPathParts {
    pub directory: String,
    pub file_name: String,
}

pub(crate) fn selected_path_parts(
    path: &Path,
    invalid_selection: ErrorMapper,
) -> BuiltinResult<SelectedPathParts> {
    let text = path.to_string_lossy();
    if text.is_empty() {
        return Err(invalid_selection(
            "selected path has no file name".to_string(),
        ));
    }

    let separator = text
        .char_indices()
        .rev()
        .find(|(_, ch)| *ch == '/' || *ch == '\\');

    let (directory, file_name) = match separator {
        Some((index, separator)) => {
            let file_start = index + separator.len_utf8();
            if file_start >= text.len() {
                return Err(invalid_selection(
                    "selected path has no file name".to_string(),
                ));
            }
            (
                text[..file_start].to_string(),
                text[file_start..].to_string(),
            )
        }
        None => (String::new(), text.into_owned()),
    };

    Ok(SelectedPathParts {
        directory,
        file_name,
    })
}

pub(crate) fn ensure_same_directory(
    paths: &[PathBuf],
    expected: &str,
    invalid_selection: ErrorMapper,
) -> BuiltinResult<()> {
    let expected = normalized_directory_key(expected);
    for path in paths.iter().skip(1) {
        let actual = selected_path_parts(path, invalid_selection)?.directory;
        if normalized_directory_key(&actual) != expected {
            return Err(invalid_selection(
                "multiple selected files must be in the same directory".to_string(),
            ));
        }
    }
    Ok(())
}

fn normalized_directory_key(directory: &str) -> String {
    let mut key = directory.replace('\\', "/");
    while key.len() > 1 && key.ends_with('/') {
        key.pop();
    }
    #[cfg(windows)]
    key.make_ascii_lowercase();
    key
}

#[cfg(test)]
mod tests;
