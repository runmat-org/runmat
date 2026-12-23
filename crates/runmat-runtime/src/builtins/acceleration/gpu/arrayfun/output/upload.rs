use crate::builtins::common::gpu_helpers;
use crate::BuiltinResult;
use runmat_accelerate_api::GpuTensorHandle;
use runmat_value::Value;

pub(in crate::builtins::acceleration::gpu::arrayfun) fn maybe_upload_uniform(
    value: Value,
    resident_inputs: &[GpuTensorHandle],
) -> BuiltinResult<Value> {
    let Some(prototype) = resident_inputs.first() else {
        return Ok(value);
    };
    match value {
        value @ (Value::Tensor(_) | Value::LogicalArray(_) | Value::ComplexTensor(_)) => {
            let protected = resident_inputs.iter().collect::<Vec<_>>();
            gpu_helpers::restore_class_preserving_value_protecting(
                prototype, value, "arrayfun", &protected,
            )
        }
        other => Ok(other),
    }
}

#[cfg(test)]
mod tests;
