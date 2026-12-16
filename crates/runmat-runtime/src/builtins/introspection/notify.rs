use runmat_macros::runtime_builtin;
use runmat_value::Value;

/// Callback dispatch is a non-replayable side effect, including with no output.
#[runtime_builtin(
    name = "notify",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::introspection::notify"
)]
pub async fn notify_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    target: Value,
    event_name: runmat_value::Utf8Text,
    rest: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    crate::output_count::validate_fixed_outputs(
        &runmat_builtins::NOTIFY_DESCRIPTOR,
        &runmat_builtins::NOTIFY_ERROR_OUTPUTS,
        "notify",
    )?;
    if crate::output_count::current_output_count() == Some(1) {
        crate::compatibility::ensure_builtin_extension_enabled(
            &runmat_builtins::NOTIFY_STATUS_EXTENSION,
            "notify",
        )?;
    }
    if rest.len() > 1 {
        crate::compatibility::ensure_builtin_extension_enabled(
            &runmat_builtins::NOTIFY_EXTRA_ARGS_EXTENSION,
            "notify",
        )?;
    }
    crate::notify_builtin(
        runtime.as_ref(),
        target,
        event_name.as_str().to_owned(),
        rest,
    )
    .await
}

#[cfg(test)]
mod tests;
