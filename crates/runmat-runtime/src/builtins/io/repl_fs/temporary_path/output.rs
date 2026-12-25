use std::path::Path;

use runmat_value::{CharArray, Value};

pub(super) fn character_path(path: &Path) -> Value {
    Value::CharArray(CharArray::new_row(
        &crate::builtins::common::fs::path_to_string(path),
    ))
}

pub(super) fn character_directory(path: &Path) -> Option<Value> {
    let mut text = crate::builtins::common::fs::path_to_string(path);
    if text.is_empty() {
        return None;
    }
    if !ends_with_separator(&text) {
        text.push(std::path::MAIN_SEPARATOR);
    }
    Some(Value::CharArray(CharArray::new_row(&text)))
}

fn ends_with_separator(text: &str) -> bool {
    text.chars().next_back().is_some_and(|character| {
        character == std::path::MAIN_SEPARATOR || (cfg!(windows) && matches!(character, '/' | '\\'))
    })
}

#[cfg(test)]
mod tests;
