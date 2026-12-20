//! MATLAB-compatible `format` builtin for controlling numeric display precision.

#[cfg(test)]
use runmat_builtins::FORMAT_DESCRIPTOR;
use runmat_builtins::{
    BuiltinErrorDescriptor, FormatCommand, FORMAT_ERROR_ARG_CONFIG, FORMAT_ERROR_UNKNOWN_MODE,
};
use runmat_macros::runtime_builtin;
use runmat_value::{
    set_display_format, set_display_spacing, DisplaySpacing, FormatMode, Tensor, Value,
};

use crate::context::FormatChange;
use crate::{build_runtime_error, BuiltinResult};

fn format_error_with(
    error: &'static BuiltinErrorDescriptor,
    message: impl Into<String>,
) -> crate::RuntimeError {
    let mut builder = build_runtime_error(message).with_builtin("format");
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

#[runtime_builtin(
    name = "format",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::io::format"
)]
async fn format_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    if crate::output_count::current_output_count().unwrap_or(0) > 0 {
        return Err(format_error_with(
            &runmat_builtins::FORMAT_ERROR_TOO_MANY_OUTPUTS,
            "format: expected no output arguments",
        ));
    }
    let keyword = match (args.len(), args.first()) {
        (0, _) => {
            // The factory display: short numbers, RunMat's compact spacing.
            set_display_format(FormatMode::Short);
            set_display_spacing(DisplaySpacing::Compact);
            settings_follow(runtime.as_ref(), FormatChange::Reset).await?;
            return Ok(empty_value());
        }
        (1, Some(Value::String(runmat_value::StringElement::Text(s)))) => std::borrow::Cow::Borrowed(s.as_str()),
        (1, Some(value @ Value::CharArray(_))) =>
            std::borrow::Cow::Owned(crate::builtins::common::validation::value_text_scalar_string(value)
                .ok_or_else(|| format_error_with(&FORMAT_ERROR_ARG_CONFIG, "format: unrecognized argument; expected a format name such as 'short' or 'long'"))?),
        _ => {
            return Err(format_error_with(
                &FORMAT_ERROR_ARG_CONFIG,
                "format: unrecognized argument; expected a format name such as 'short' or 'long'",
            ));
        }
    };
    let command = FormatCommand::decode(&keyword).ok_or_else(|| {
        format_error_with(
            &FORMAT_ERROR_UNKNOWN_MODE,
            format!(
                "format: unknown format '{}'; use short, long, shortE, longE, shortG, longG, shortEng, longEng, bank, +, rat, or hex",
                keyword.trim()
            ),
        )
    })?;
    let change = match command {
        FormatCommand::Numeric(mode) => {
            set_display_format(mode);
            FormatChange::Numeric(mode)
        }
        FormatCommand::Compact => {
            set_display_spacing(DisplaySpacing::Compact);
            FormatChange::Spacing(DisplaySpacing::Compact)
        }
        FormatCommand::Loose => {
            set_display_spacing(DisplaySpacing::Loose);
            FormatChange::Spacing(DisplaySpacing::Loose)
        }
    };
    settings_follow(runtime.as_ref(), change).await?;
    Ok(empty_value())
}

/// `format` is session-scoped: it sets the TemporaryValue of
/// `matlab.commandwindow.NumericFormat` or `DisplayLineSpacing`, and a bare
/// `format` clears both so the stored or factory values apply again.
async fn settings_follow(
    runtime: Option<&crate::context::RuntimeContext>,
    change: FormatChange,
) -> BuiltinResult<()> {
    let Some(runtime) = runtime else {
        return Ok(());
    };
    crate::context::format_changed(runtime, change)
        .await
        .map_err(crate::context::settings::language::service_error)
}

fn empty_value() -> Value {
    Value::Tensor(Tensor::zeros(vec![0, 0]))
}

#[cfg(test)]
mod tests;
