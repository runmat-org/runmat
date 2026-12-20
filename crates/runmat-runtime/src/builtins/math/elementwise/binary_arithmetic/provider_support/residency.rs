use runmat_accelerate_api::GpuTensorHandle;
use runmat_value::Value;

use crate::builtins::common::gpu_helpers;

pub(in crate::builtins::math::elementwise::binary_arithmetic) fn resident_output_from_sources<
    'a,
>(
    output: GpuTensorHandle,
    sources: impl IntoIterator<Item = &'a GpuTensorHandle>,
) -> crate::BuiltinResult<Value> {
    let output = gpu_helpers::propagate_owned_output_provenance(output, sources)?;
    gpu_helpers::resident_gpu_value(output)
}

#[cfg(test)]
mod tests;
