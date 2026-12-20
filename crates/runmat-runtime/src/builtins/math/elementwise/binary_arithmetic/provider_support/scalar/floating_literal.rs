//! Original ordinary floating scalar class/bits, not the legacy f64 hook ABI.
use runmat_accelerate_api::scalar_program::ScalarLiteral;
use runmat_value::Value;

pub(in crate::builtins::math::elementwise::binary_arithmetic) fn host_floating_scalar_literal(
    value: &Value,
) -> Option<ScalarLiteral> {
    match value {
        Value::Num(value) => Some(ScalarLiteral::F64Bits(value.to_bits())),
        Value::Tensor(value) if crate::builtins::common::tensor::is_scalar_tensor(value) => {
            if let Some(values) = value.as_f32_slice() {
                return values
                    .first()
                    .map(|value| ScalarLiteral::F32Bits(value.to_bits()));
            }
            value
                .as_f64_slice()?
                .first()
                .map(|value| ScalarLiteral::F64Bits(value.to_bits()))
        }
        _ => None,
    }
}

#[cfg(test)]
#[path = "floating_literal_tests.rs"]
mod tests;
