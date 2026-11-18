mod callback;
mod data;
mod error;
mod execute;
mod output;
mod provider;
mod shape;
mod sparse;
mod subscripts;
mod typed_output;

#[cfg(test)]
mod tests;

use runmat_builtins::{
    ACCUMARRAY_DESCRIPTOR, ACCUMARRAY_ERROR_TOO_MANY_INPUTS, ACCUMARRAY_ERROR_TOO_MANY_OUTPUTS,
};
use runmat_macros::runtime_builtin;
use runmat_value::Value;

use crate::BuiltinResult;

#[runtime_builtin(
    name = "accumarray",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::array::accumulation::accumarray"
)]
pub(crate) async fn accumarray_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    subscripts: Value,
    data: Value,
    options: crate::call::BuiltinArguments,
) -> BuiltinResult<crate::execution::RootedValue> {
    let input_count = options.len() + 2;
    if !ACCUMARRAY_DESCRIPTOR
        .signatures
        .iter()
        .any(|signature| signature.inputs.len() == input_count)
    {
        let mut error =
            crate::runtime_descriptor_error("accumarray", &ACCUMARRAY_ERROR_TOO_MANY_INPUTS);
        error.gpu_gather_retry = crate::GpuGatherRetry::Never;
        return Err(error);
    }
    crate::output_count::validate_bounded_outputs_in(
        &ACCUMARRAY_DESCRIPTOR,
        &ACCUMARRAY_ERROR_TOO_MANY_OUTPUTS,
        "accumarray",
        runtime.as_ref(),
    )?;
    let request = provider::materialize(runtime, subscripts, data, options).await?;
    execute::run(request).await
}
