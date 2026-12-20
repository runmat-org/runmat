use runmat_builtins::{
    MEXCEPTION_ADD_CAUSE_DESCRIPTOR, MEXCEPTION_ADD_CAUSE_INPUT_ERROR,
    MEXCEPTION_ADD_CAUSE_OUTPUT_ERROR, MEXCEPTION_THROW_DESCRIPTOR, MEXCEPTION_THROW_INPUT_ERROR,
    MEXCEPTION_THROW_OUTPUT_ERROR, RETHROW_ACTIVE_CATCH_EXTENSION, RETHROW_ERROR_INVALID_ARITY,
    RETHROW_ERROR_NO_ACTIVE_CATCH, RETHROW_TEXT_EXTENSION,
};
use runmat_value::Value;

#[runmat_macros::runtime_builtin(
    name = "MException.throw",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::diagnostics::rethrow"
)]
pub async fn throw_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    crate::output_count::validate_bounded_outputs_in(
        &MEXCEPTION_THROW_DESCRIPTOR,
        &MEXCEPTION_THROW_OUTPUT_ERROR,
        "throw",
        runtime.as_ref(),
    )?;
    let (1, Some(Value::MException(exception))) = (args.len(), args.into_iter().next()) else {
        return Err(
            crate::build_runtime_error(MEXCEPTION_THROW_INPUT_ERROR.message)
                .with_builtin("throw")
                .with_identifier(MEXCEPTION_THROW_INPUT_ERROR.identifier.expect("identifier"))
                .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
                .build(),
        );
    };
    crate::context::host_allocation::require_unbounded_workspace(
        runtime.as_ref(),
        "throw",
        "there is no finite owner for the new error and its stack",
    )?;
    Err(crate::runtime_error::throw_exception(exception))
}

#[runmat_macros::runtime_builtin(
    name = "MException.addCause",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::diagnostics::rethrow"
)]
pub async fn add_cause_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    crate::output_count::validate_bounded_outputs_in(
        &MEXCEPTION_ADD_CAUSE_DESCRIPTOR,
        &MEXCEPTION_ADD_CAUSE_OUTPUT_ERROR,
        "addCause",
        runtime.as_ref(),
    )?;
    let (2, Some(Value::MException(base)), Some(Value::MException(cause))) =
        (args.len(), args.get(0), args.get(1))
    else {
        return Err(
            crate::build_runtime_error(MEXCEPTION_ADD_CAUSE_INPUT_ERROR.message)
                .with_identifier(
                    MEXCEPTION_ADD_CAUSE_INPUT_ERROR
                        .identifier
                        .expect("identifier"),
                )
                .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
                .build(),
        );
    };
    crate::runtime_error::add_exception_cause_in_context(runtime.as_ref(), base, cause)
        .map(Value::MException)
}

#[runmat_macros::runtime_builtin(
    name = "rethrow",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::diagnostics::rethrow"
)]
pub async fn rethrow_builtin_registered(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    match args.len() {
        0 => {
            crate::compatibility::ensure_builtin_extension_enabled(
                &RETHROW_ACTIVE_CATCH_EXTENSION,
                "rethrow",
            )?;
            let exception = runtime
                .as_ref()
                .and_then(|runtime| runtime.active_catch_exception())
                .ok_or_else(|| {
                    crate::build_runtime_error(RETHROW_ERROR_NO_ACTIVE_CATCH.message)
                        .with_identifier(
                            RETHROW_ERROR_NO_ACTIVE_CATCH
                                .identifier
                                .expect("identifier"),
                        )
                        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
                        .build()
                })?;
            Err(crate::runtime_error::error_from_exception(exception))
        }
        1 => match args.into_iter().next().expect("one rethrow argument") {
            e @ Value::MException(_) => crate::rethrow_builtin(e).await,
            e @ Value::String(_) => {
                crate::compatibility::ensure_builtin_extension_enabled(
                    &RETHROW_TEXT_EXTENSION,
                    "rethrow",
                )?;
                crate::rethrow_builtin(e).await
            }
            other => Err(crate::build_runtime_error(format!(
                "RunMat:error: {__vt_other}",
                __vt_other = crate::value_text!(other)
            ))
            .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
            .build()),
        },
        _ => Err(
            crate::build_runtime_error(RETHROW_ERROR_INVALID_ARITY.message)
                .with_identifier(RETHROW_ERROR_INVALID_ARITY.identifier.expect("identifier"))
                .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
                .build(),
        ),
    }
}

#[cfg(test)]
mod tests;
