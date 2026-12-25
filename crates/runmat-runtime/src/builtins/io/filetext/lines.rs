//! MATLAB-compatible `readlines` and `writelines` helpers.

mod options;
use options::{parse_empty_line_rule, parse_newline};

use std::borrow::Cow;
use std::path::PathBuf;

use runmat_filesystem as vfs;
use runmat_macros::runtime_builtin;
use runmat_value::{CellArray, StringArray, Value};

use crate::builtins::common::fs::expand_user_path;
use crate::builtins::common::shape::effective_rank;
use crate::{build_runtime_error, BuiltinResult, RuntimeError};

fn line_error(name: &str, message: impl Into<String>) -> RuntimeError {
    build_runtime_error(message)
        .with_builtin(name)
        .with_identifier(format!("RunMat:{name}:RuntimeError"))
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}

pub use runmat_builtins::{
    READLINES_DESCRIPTOR, READLINES_ERROR_OUTPUTS, READLINES_INTEGER_AUDIT,
    WRITELINES_BYTE_COUNT_EXTENSION, WRITELINES_DESCRIPTOR, WRITELINES_ERROR_OUTPUTS,
    WRITELINES_INTEGER_AUDIT,
};

fn scalar_text<'a>(value: &'a Value, name: &str, arg: &str) -> BuiltinResult<Cow<'a, str>> {
    match value {
        Value::String(runmat_value::StringElement::Text(text)) => Ok(Cow::Borrowed(text.as_str())),
        Value::CharArray(array) if array.rows == 1 && effective_rank(&array.shape) <= 2 => {
            crate::builtins::io::utf16::decode_utf16_with_error(array.data(), || {
                line_error(
                    name,
                    format!("{name}: {arg} contains malformed UTF-16 text"),
                )
            })
            .map(Cow::Owned)
        }
        Value::StringArray(array) if array.data().len() == 1 && !array.data()[0].is_missing() => {
            Ok(Cow::Borrowed(
                array.data()[0]
                    .text_ref()
                    .expect("checked nonmissing scalar string")
                    .as_str(),
            ))
        }
        _ => Err(line_error(
            name,
            format!("{name}: {arg} must be a string scalar or character vector"),
        )),
    }
}

fn path_from_value(value: &Value, name: &str) -> BuiltinResult<PathBuf> {
    let text = scalar_text(value, name, "filename")?;
    Ok(PathBuf::from(
        expand_user_path(text.trim(), name).map_err(|err| line_error(name, err))?,
    ))
}

#[runtime_builtin(
    name = "readlines",
    binding_variant = "default",
    builtin_path = "crate::builtins::io::filetext::lines"
)]
async fn readlines_builtin(args: crate::call::BuiltinArguments) -> BuiltinResult<Value> {
    crate::output_count::validate_fixed_outputs(
        &READLINES_DESCRIPTOR,
        &READLINES_ERROR_OUTPUTS,
        "readlines",
    )?;
    if args.is_empty() || args.len() > 3 {
        return Err(line_error("readlines", "readlines: filename is required"));
    }
    let path = path_from_value(&args[0], "readlines")?;
    let omit_empty = parse_empty_line_rule(args.view().range(1..)?)?;
    let text = vfs::read_to_string_async(&path)
        .await
        .map_err(|err| line_error("readlines", format!("readlines: {err}")))?;
    let mut lines = split_lines_preserving_content(&text);
    if omit_empty {
        lines.retain(|line| !line.is_empty());
    }
    let rows = lines.len();
    Ok(Value::StringArray(
        StringArray::new(lines, vec![rows, 1]).map_err(|err| line_error("readlines", err))?,
    ))
}

fn split_lines_preserving_content(text: &str) -> Vec<String> {
    if text.is_empty() {
        return Vec::new();
    }
    let normalized = text.replace("\r\n", "\n").replace('\r', "\n");
    let mut lines: Vec<String> = normalized.split('\n').map(str::to_string).collect();
    if normalized.ends_with('\n') {
        lines.pop();
    }
    lines
}

#[runtime_builtin(
    name = "writelines",
    binding_variant = "default",
    builtin_path = "crate::builtins::io::filetext::lines"
)]
async fn writelines_builtin(args: crate::call::BuiltinArguments) -> BuiltinResult<Value> {
    crate::output_count::validate_fixed_outputs(
        &WRITELINES_DESCRIPTOR,
        &WRITELINES_ERROR_OUTPUTS,
        "writelines",
    )?;
    if crate::output_count::current_output_count().is_some_and(|count| count > 0) {
        crate::compatibility::ensure_builtin_extension_enabled(
            &WRITELINES_BYTE_COUNT_EXTENSION,
            "writelines",
        )?;
    }
    if args.iter().any(|value| {
        crate::builtins::common::validation::value_contains_native_integer_class(value)
            || crate::value_contains_gpu(value)
    }) {
        return Err(line_error(
            "writelines",
            "writelines: lines, filename, and options must be host text values",
        ));
    }
    if args.len() < 2 {
        return Err(line_error(
            "writelines",
            "writelines: text and filename are required",
        ));
    }
    let lines = lines_from_value(&args[0])?;
    let path = path_from_value(&args[1], "writelines")?;
    let newline = parse_newline(args.view().range(2..)?)?.unwrap_or("\n".to_string());
    let mut output = lines.join(&newline);
    output.push_str(&newline);
    vfs::write_async(&path, output.as_bytes())
        .await
        .map_err(|err| line_error("writelines", format!("writelines: {err}")))?;
    Ok(Value::Num(output.len() as f64))
}

fn lines_from_value(value: &Value) -> BuiltinResult<Vec<Cow<'_, str>>> {
    match value {
        Value::String(runmat_value::StringElement::Text(text)) => {
            Ok(vec![Cow::Borrowed(text.as_str())])
        }
        Value::CharArray(array) if array.rows == 1 && effective_rank(&array.shape) <= 2 => {
            crate::builtins::io::utf16::decode_utf16_with_error(array.data(), || {
                line_error("textscan", "text input contains malformed UTF-16")
            })
            .map(|text| vec![Cow::Owned(text)])
        }
        Value::CharArray(array) if effective_rank(&array.shape) <= 2 => {
            let mut lines = Vec::with_capacity(array.rows);
            for row in 0..array.rows {
                let start = row * array.cols;
                let text = crate::builtins::io::utf16::decode_utf16_with_error(
                    &array.data()[start..start + array.cols],
                    || line_error("textscan", "text input contains malformed UTF-16"),
                )?;
                lines.push(Cow::Owned(text));
            }
            Ok(lines)
        }
        Value::StringArray(array) if array.data().iter().all(|text| !text.is_missing()) => {
            Ok(array
                .data()
                .iter()
                .map(|text| Cow::Borrowed(text.as_str().expect("checked nonmissing string")))
                .collect())
        }
        Value::Cell(array) => cell_lines(array),
        _ => Err(line_error(
            "writelines",
            "writelines: text must be string, char, string array, or cell text",
        )),
    }
}

fn cell_lines(array: &CellArray) -> BuiltinResult<Vec<Cow<'_, str>>> {
    let mut out = Vec::with_capacity(array.data().len());
    for value in array.iter_column_major() {
        out.push(scalar_text(value, "writelines", "cell element")?);
    }
    Ok(out)
}

#[cfg(test)]
mod tests;
