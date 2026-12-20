#[cfg(test)]
use runmat_builtins::SET_DESCRIPTOR;
use runmat_builtins::{BuiltinErrorDescriptor, SET_ERROR_INTERNAL, SET_ERROR_INVALID_ARGUMENT};
use runmat_macros::runtime_builtin;
use runmat_value::Value;

use super::properties::resolve_plot_handle;
use crate::{build_runtime_error, RuntimeError};

const BUILTIN_NAME: &str = "set";

fn set_error_with_detail(
    error: &'static BuiltinErrorDescriptor,
    detail: impl AsRef<str>,
) -> RuntimeError {
    let mut builder = build_runtime_error(format!("{}: {}", error.message, detail.as_ref()))
        .with_builtin(BUILTIN_NAME);
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

fn map_set_error(err: RuntimeError) -> RuntimeError {
    if err.identifier().is_some() {
        return err;
    }
    let span = err.span;
    let retry = err.gpu_gather_retry();
    let descriptor = if crate::builtins::plotting::error::plot_data_export_failure(&err) {
        &SET_ERROR_INTERNAL
    } else {
        &SET_ERROR_INVALID_ARGUMENT
    };
    let mut builder = build_runtime_error(format!("{}: {}", descriptor.message, err.message))
        .with_builtin(BUILTIN_NAME)
        .with_gpu_gather_retry(retry)
        .with_source(err);
    if let Some(identifier) = descriptor.identifier {
        builder = builder.with_identifier(identifier);
    }
    if let Some(span) = span {
        builder = builder.with_span(span);
    }
    builder.build()
}

#[runtime_builtin(
    name = "set",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::set"
)]
pub async fn set_builtin_registered(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<String> {
    set_builtin_with_runtime(runtime.as_ref(), args).await
}

#[cfg(test)]
pub async fn set_builtin_async(args: Vec<Value>) -> crate::BuiltinResult<String> {
    set_builtin_with_runtime(
        None,
        crate::execution::RootedValues::new(args)
            .map_err(crate::execution::ExecutionServiceError::into_runtime_error)?
            .into(),
    )
    .await
}

async fn set_builtin_with_runtime(
    runtime: Option<&crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<String> {
    if args.len() < 3 || args.len().is_multiple_of(2) {
        return Err(set_error_with_detail(
            &SET_ERROR_INVALID_ARGUMENT,
            "expected a plotting handle followed by property/value pairs",
        ));
    }
    if let Some(handles) = super::op_common::handles::numeric_handle_vector(&args[0]) {
        // set(H, ...) on an array of handles sets the same values on each one.
        let rest: Vec<Value> = args.iter().skip(1).cloned().collect();
        for handle in handles {
            let mut call = vec![Value::Num(handle)];
            call.extend(rest.iter().cloned());
            let arguments = crate::call::BuiltinArguments::from_borrowed(&call, runtime)?;
            Box::pin(set_builtin_with_runtime(runtime, arguments)).await?;
        }
        return Ok("ok".to_string());
    }
    if let Some(()) = super::zoom::set_zoom_object_properties_in_context(
        runtime,
        &args[0],
        args.view().range(1..)?,
        BUILTIN_NAME,
    )? {
        return Ok("ok".to_string());
    }
    if let Some(()) = super::pan::set_pan_object_properties_in_context(
        runtime,
        &args[0],
        args.view().range(1..)?,
        BUILTIN_NAME,
    )? {
        return Ok("ok".to_string());
    }
    if let Some(()) = super::datacursormode::set_data_cursor_object_properties_in_context(
        runtime,
        &args[0],
        args.view().range(1..)?,
        BUILTIN_NAME,
    )? {
        return Ok("ok".to_string());
    }
    if let Some(()) = super::properties::set_receiver_properties_with_runtime(
        runtime,
        &args[0],
        args.view().range(1..)?,
        BUILTIN_NAME,
    )
    .await
    .map_err(map_set_error)?
    {
        return Ok("ok".to_string());
    }
    let handle = resolve_plot_handle(&args[0], BUILTIN_NAME).map_err(map_set_error)?;
    super::properties::set_properties_async_with_runtime(
        runtime,
        handle,
        args.view().range(1..)?,
        BUILTIN_NAME,
    )
    .await
    .map_err(map_set_error)?;
    Ok("ok".to_string())
}

#[cfg(test)]
pub fn set_builtin(args: Vec<Value>) -> crate::BuiltinResult<String> {
    futures::executor::block_on(set_builtin_async(args))
}

#[cfg(test)]
#[path = "set_tests.rs"]
mod tests;
