use crate::call::BuiltinArguments;
use crate::context::RuntimeContext;
use crate::{BuiltinResult, GpuGatherRetry};
use runmat_value::Value;

#[runmat_macros::runtime_builtin(
    name = "canUseGPU",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::acceleration::gpu::gpudevice"
)]
pub(super) fn can_use_gpu_builtin(
    runtime: Option<RuntimeContext>,
    args: BuiltinArguments,
) -> BuiltinResult<Value> {
    const NAME: &str = "canUseGPU";
    let outputs = crate::output_count::current_output_count_in(runtime.as_ref());
    if !args.is_empty() || outputs.is_some_and(|count| count > 1) {
        return Err(crate::build_runtime_error(
            "canUseGPU: expected no inputs and at most one output",
        )
        .with_builtin(NAME)
        .with_identifier("RunMat:canUseGPU:InvalidArgument")
        .with_gpu_gather_retry(GpuGatherRetry::Never)
        .build());
    }
    let Some(runtime) = runtime.as_ref() else {
        return Ok(Value::Bool(false));
    };
    // Apply the same selection and worker lease authorization as gpuArray,
    // without allocating a list of providers or changing the selection.
    let _scope = runtime.enter();
    Ok(Value::Bool(
        runmat_accelerate_api::provider_without_registry_allocation()
            .is_some_and(|provider| provider.gpu_compute_available()),
    ))
}
