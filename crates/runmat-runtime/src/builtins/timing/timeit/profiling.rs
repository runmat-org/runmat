//! Language adapters for the session's existing profiler and report publisher.

use crate::call::BuiltinArguments;
use crate::context::RuntimeContext;
use crate::execution::RootedValueSequence;
use crate::{BuiltinResult, RuntimeError};
use runmat_macros::runtime_builtin;
use runmat_value::ValueSequence;

#[runtime_builtin(
    name = "profile",
    binding_variant = "default",
    context = true,
    requested_outputs = true,
    output_sequence = true,
    builtin_path = "crate::builtins::timing::timeit::profiling"
)]
async fn profile_builtin(
    runtime: Option<RuntimeContext>,
    requested_outputs: Option<usize>,
    args: BuiltinArguments,
) -> BuiltinResult<RootedValueSequence> {
    let runtime = selected(runtime, "profile")?;
    let outputs = requested_outputs.unwrap_or(0);
    let result = runtime
        .dispatch_selected_profile_arguments(args, outputs)
        .await?
        .into_language_value(&runtime)
        .await?;
    let Some(value) = result else {
        return Ok(RootedValueSequence::empty());
    };
    let _scope = runtime.enter();
    value.try_map_owned(
        |value| {
            ValueSequence::single(value).map_err(|source| {
                crate::build_runtime_error(source.to_string())
                    .with_builtin("profile")
                    .with_identifier("RunMat:Profiler:InvalidStatusOutput")
                    .build()
            })
        },
        |source| source.into_runtime_error_in_context(Some(&runtime)),
    )
}

#[runtime_builtin(
    name = "profsave",
    binding_variant = "default",
    context = true,
    requested_outputs = true,
    output_sequence = true,
    builtin_path = "crate::builtins::timing::timeit::profiling"
)]
async fn profsave_builtin(
    runtime: Option<RuntimeContext>,
    requested_outputs: Option<usize>,
    args: BuiltinArguments,
) -> BuiltinResult<RootedValueSequence> {
    let runtime = selected(runtime, "profsave")?;
    runtime
        .dispatch_profsave_arguments(args, requested_outputs.unwrap_or(0))
        .await?;
    Ok(RootedValueSequence::empty())
}

fn selected(runtime: Option<RuntimeContext>, name: &'static str) -> BuiltinResult<RuntimeContext> {
    runtime.ok_or_else(|| unavailable(name))
}

fn unavailable(name: &'static str) -> RuntimeError {
    crate::build_runtime_error(format!("{name} requires a selected runtime session"))
        .with_builtin(name)
        .with_identifier("RunMat:Profiler:ControlUnavailable")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}
