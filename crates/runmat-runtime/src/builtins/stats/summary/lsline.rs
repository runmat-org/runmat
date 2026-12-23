//! Least-squares line plotting compatibility helper.

#[cfg(test)]
use runmat_builtins::LSLINE_DESCRIPTOR;
use runmat_builtins::{BuiltinErrorDescriptor, ReferenceLineOwner, LSLINE_ERROR_INVALID_ARGUMENT};
use runmat_macros::runtime_builtin;
use runmat_value::Value;

use crate::builtins::plotting::properties::{resolve_plot_handle, PlotHandle};
use crate::{build_runtime_error, BuiltinResult, RuntimeError};

const NAME: &str = "lsline";

fn error(descriptor: &'static BuiltinErrorDescriptor, message: impl Into<String>) -> RuntimeError {
    let mut builder = build_runtime_error(message).with_builtin(NAME);
    if let Some(identifier) = descriptor.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

fn invalid_argument(message: impl Into<String>) -> RuntimeError {
    error(&LSLINE_ERROR_INVALID_ARGUMENT, message)
}

fn invalid_axes_source(source: RuntimeError) -> RuntimeError {
    let span = source.span;
    let mut builder = build_runtime_error("lsline: expected an axes handle")
        .with_builtin(NAME)
        .with_gpu_gather_retry(source.gpu_gather_retry())
        .with_source(source);
    if let Some(identifier) = LSLINE_ERROR_INVALID_ARGUMENT.identifier {
        builder = builder.with_identifier(identifier);
    }
    if let Some(span) = span {
        builder = builder.with_span(span);
    }
    builder.build()
}

fn validate_lsline_args(args: crate::call::FunctionArgumentView<'_>) -> BuiltinResult<()> {
    match (args.len(), args.first()) {
        (0, _) => Ok(()),
        (1, Some(arg)) => match resolve_plot_handle(arg, NAME) {
            Ok(PlotHandle::Axes(_, _)) => Ok(()),
            Ok(_) => Err(invalid_argument("lsline: expected an axes handle")),
            Err(err) => Err(invalid_axes_source(err)),
        },
        _ => Err(invalid_argument(
            "lsline: expected zero inputs or one axes handle",
        )),
    }
}

#[runtime_builtin(
    name = "lsline",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::stats::summary::lsline"
)]
pub(crate) async fn lsline_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    validate_lsline_args(args.view())?;
    super::reference_lines::run_reference_lines(runtime, args, ReferenceLineOwner::Lsline).await
}

#[cfg(test)]
mod tests;
