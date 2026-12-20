//! MATLAB-compatible `display` builtin for Command Window variable output.
#[cfg(test)]
use runmat_types::MemberAccess;

#[cfg(test)]
use runmat_builtins::DISPLAY_DESCRIPTOR;
use runmat_builtins::{
    BuiltinErrorDescriptor, DISPLAY_ERROR_ARG_CONFIG, DISPLAY_ERROR_GATHER,
    DISPLAY_ERROR_TOO_MANY_OUTPUTS,
};
use runmat_macros::runtime_builtin;
use runmat_value::Value;

use crate::console::{record_console_line, ConsoleStream};
use crate::gather_if_needed_async;

use super::disp::{empty_return_value, format_for_display};

fn display_error(error: &'static BuiltinErrorDescriptor) -> crate::RuntimeError {
    display_error_with(error, error.message)
}

fn display_error_with(
    error: &'static BuiltinErrorDescriptor,
    message: impl Into<String>,
) -> crate::RuntimeError {
    let mut builder = crate::build_runtime_error(message).with_builtin("display");
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

fn display_gather_error(source: crate::RuntimeError) -> crate::RuntimeError {
    let mut builder = crate::build_runtime_error(format!("display: {source}"))
        .with_builtin("display")
        .with_source(source);
    if let Some(identifier) = DISPLAY_ERROR_GATHER.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

#[runtime_builtin(
    name = "display",
    binding_variant = "default",
    builtin_path = "crate::builtins::io::display"
)]
pub async fn display_builtin(
    value: Value,
    rest: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    if matches!(crate::output_count::current_output_count(), Some(n) if n > 0) {
        return Err(display_error(&DISPLAY_ERROR_TOO_MANY_OUTPUTS));
    }
    if !rest.is_empty() {
        return Err(display_error(&DISPLAY_ERROR_ARG_CONFIG));
    }

    if dispatch_custom_display_method(&value).await? {
        return Ok(empty_return_value());
    }
    if dispatch_custom_disp_method(&value).await? {
        return Ok(empty_return_value());
    }

    let settings_lines = match crate::context::legacy::active() {
        Some(runtime) => crate::context::settings::language::display_lines(&runtime, &value)
            .await
            .transpose()?,
        None => None,
    };
    let host_value = gather_if_needed_async(&value)
        .await
        .map_err(display_gather_error)?;
    let mut lines = settings_lines
        .or_else(|| crate::builtins::deep_learning::display::display_lines(&host_value))
        .unwrap_or_else(|| format_for_display(&host_value));
    // display shows a scalar inline (`x = 42`); the disp field width applies
    // to the line only when it stands alone.
    if lines.len() == 1
        && super::disp::display_atom(&host_value, runmat_value::get_display_presentation())
            .is_some()
    {
        lines[0] = lines[0].trim_start().to_string();
    }
    if !lines.is_empty() {
        let body = match display_label() {
            Some(label) => format_display_body(&label, &host_value, &lines),
            None => lines.join("\n"),
        };
        record_console_line(ConsoleStream::Stdout, body)?;
    }
    Ok(empty_return_value())
}

async fn dispatch_custom_display_method(value: &Value) -> crate::BuiltinResult<bool> {
    match value {
        Value::Object(_) | Value::HandleObject(_) => {}
        _ => return Ok(false),
    }
    let args = vec![value.clone()];
    crate::dispatcher::try_call_registered_instance_method("display", &args, Some(0), None)
        .await
        .map(|result| result.is_some())
}

async fn dispatch_custom_disp_method(value: &Value) -> crate::BuiltinResult<bool> {
    match value {
        Value::Object(_) | Value::HandleObject(_) => {}
        _ => return Ok(false),
    }
    let args = vec![value.clone()];
    crate::dispatcher::try_call_registered_instance_method("disp", &args, Some(0), None)
        .await
        .map(|result| result.is_some())
}

fn display_label() -> Option<String> {
    match crate::callsite::arg_text(0) {
        Some(text) => is_simple_identifier(text.trim()).then(|| text.trim().to_string()),
        None => Some("ans".to_string()),
    }
}

fn is_simple_identifier(text: &str) -> bool {
    let mut chars = text.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    (first == '_' || first.is_ascii_alphabetic())
        && chars.all(|ch| ch == '_' || ch.is_ascii_alphanumeric())
}

fn format_display_body(label: &str, value: &Value, lines: &[String]) -> String {
    if let Some(summary) = implicit_integer_summary(value) {
        return format!("{label} = {summary}\n{}", lines.join("\n"));
    }
    match lines {
        [] => format!("{label} ="),
        [single] if !single.contains('\n') => format!("{label} = {single}"),
        _ => format!("{label} =\n{}", lines.join("\n")),
    }
}

fn implicit_integer_summary(value: &Value) -> Option<String> {
    match value {
        Value::Int(value) => Some(value.class_name().to_string()),
        Value::Tensor(tensor) if tensor.integer_storage().is_some() && !tensor.is_empty() => {
            if tensor.len() == 1 {
                return Some(tensor.numeric_dtype().class_name().to_string());
            }
            let shape = tensor.shape();
            let dimensions = shape
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join("×");
            let kind = match shape {
                [1, columns] if *columns > 1 => " row vector",
                [rows, 1] if *rows > 1 => " column vector",
                _ if shape.len() > 2 => " array",
                _ => "",
            };
            Some(format!(
                "{dimensions} {}{kind}",
                tensor.numeric_dtype().class_name()
            ))
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests;
