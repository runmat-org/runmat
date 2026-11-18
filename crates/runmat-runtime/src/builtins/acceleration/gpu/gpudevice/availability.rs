use crate::call::BuiltinArguments;
use crate::context::{gpu_device::GpuDeviceSelection, RuntimeContext};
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
    if matches!(
        runtime.gpu_device_selection(),
        GpuDeviceSelection::Resetting(_) | GpuDeviceSelection::ResetFailed(_)
    ) {
        return Ok(Value::Bool(false));
    }
    // Apply the caller's acceleration policy and worker lease authorization.
    // The control query does not select or reset a registered device.
    let _scope = runtime.enter();
    let mut after = None;
    while let Some((id, provider)) = runmat_accelerate_api::next_registered_provider(after) {
        after = Some(id);
        if runmat_accelerate_api::device_control_provider_is_authorized(provider)
            && provider.gpu_compute_available()
        {
            return Ok(Value::Bool(true));
        }
    }
    Ok(Value::Bool(false))
}
