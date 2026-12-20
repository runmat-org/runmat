use runmat_builtins::{
    BuiltinErrorDescriptor, LEGEND_ERROR_INTERNAL, LEGEND_ERROR_INVALID_ARGUMENT,
    LEGEND_ERROR_INVALID_AXES,
};
use runmat_macros::runtime_builtin;

use super::op_common::parse_legend_command;
use super::state::{set_legend_for_axes, FigureError};
use crate::{build_runtime_error, RuntimeError};

const BUILTIN_NAME: &str = "legend";

fn legend_error(error: &'static BuiltinErrorDescriptor) -> RuntimeError {
    legend_error_with_message(error.message, error)
}

fn legend_error_with_message(
    message: impl Into<String>,
    error: &'static BuiltinErrorDescriptor,
) -> RuntimeError {
    let mut builder = build_runtime_error(message).with_builtin(BUILTIN_NAME);
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

fn map_legend_figure_error(err: FigureError) -> RuntimeError {
    match err {
        FigureError::InvalidHandle(_)
        | FigureError::InvalidAxesHandle
        | FigureError::InvalidSubplotIndex { .. } => legend_error(&LEGEND_ERROR_INVALID_AXES),
        other => legend_error_with_message(
            format!("{}: {}", LEGEND_ERROR_INTERNAL.message, other),
            &LEGEND_ERROR_INTERNAL,
        ),
    }
}

#[runtime_builtin(
    name = "legend",
    binding_variant = "default",
    builtin_path = "crate::builtins::plotting::legend"
)]
pub fn legend_builtin(args: crate::call::BuiltinArguments) -> crate::BuiltinResult<f64> {
    let command = parse_legend_command(BUILTIN_NAME, args.view()).map_err(|err| {
        legend_error_with_message(
            format!(
                "{}: {}",
                LEGEND_ERROR_INVALID_ARGUMENT.message,
                err.message()
            ),
            &LEGEND_ERROR_INVALID_ARGUMENT,
        )
    })?;
    match (&command.subset, &command.labels) {
        (Some(subset), Some(labels)) => {
            crate::builtins::plotting::state::set_legend_subset_for_axes(
                command.target.0,
                command.target.1,
                subset,
                labels,
                Some(command.style),
            )
        }
        _ => set_legend_for_axes(
            command.target.0,
            command.target.1,
            command.edit,
            command.labels.as_deref(),
            Some(command.style),
        ),
    }
    .map_err(map_legend_figure_error)
}

#[cfg(test)]
#[path = "legend_tests.rs"]
mod tests;
