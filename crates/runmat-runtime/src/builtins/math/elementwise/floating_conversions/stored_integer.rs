//! `y = storedInteger(a)`: the stored integer of a fixed-point or half value.
//!
//! A half value stores its IEEE 754 binary16 encoding, so its stored integer
//! is that 16-bit pattern as `uint16` (`storedInteger(half(1))` is 15360).
//! A built-in integer is a fixed-point value with word length equal to its
//! class width and fraction length 0, so its stored integer is the value
//! itself, in its own class. Complex inputs give complex results with the
//! real and imaginary stored integers. The output has the size of `a`.

use runmat_value::{
    ComplexElement, ComplexTensor, IntegerComplexStorage, IntegerStorage, Tensor, Value,
};

use crate::BuiltinResult;

const NAME: &str = "storedInteger";

fn error(identifier: &'static str, message: impl Into<String>) -> crate::RuntimeError {
    crate::build_runtime_error(message)
        .with_builtin(NAME)
        .with_identifier(identifier)
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}

fn invalid_input(class: &str) -> crate::RuntimeError {
    error(
        "RunMat:storedInteger:InvalidInput",
        format!("storedInteger: input must be a half or built-in integer value, not {class}"),
    )
}

#[runmat_macros::runtime_builtin(
    name = "storedInteger",
    binding_variant = "default",
    builtin_path = "crate::builtins::math::elementwise::floating_conversions::stored_integer"
)]
async fn stored_integer_builtin(value: Value) -> BuiltinResult<Value> {
    if matches!(crate::output_count::current_output_count(), Some(count) if count > 1) {
        return Err(error(
            "RunMat:storedInteger:TooManyOutputs",
            "storedInteger: only one output is defined",
        ));
    }
    let value = match value {
        Value::GpuTensor(_) => crate::dispatcher::gather_if_needed_async(&value).await?,
        other => other,
    };
    stored_integer(value)
}

pub(crate) fn stored_integer(value: Value) -> BuiltinResult<Value> {
    if let Some(half) = crate::execution::half::prototype(&value) {
        let shape = half.shape().to_vec();
        let internal = |detail: String| error("RunMat:storedInteger:InvalidInput", detail);
        if let Some(values) = half.as_complex_slice() {
            let real = values
                .iter()
                .map(|ComplexElement(re, _)| re.to_bits())
                .collect();
            let imag = values
                .iter()
                .map(|ComplexElement(_, im)| im.to_bits())
                .collect();
            let storage =
                IntegerComplexStorage::new(IntegerStorage::U16(real), IntegerStorage::U16(imag))
                    .map_err(internal)?;
            return ComplexTensor::new_integer(storage, shape)
                .map(Value::ComplexTensor)
                .map_err(internal);
        }
        let bits = half
            .as_real_slice()
            .unwrap_or_default()
            .iter()
            .map(|value| value.to_bits())
            .collect();
        let tensor = Tensor::new_integer(IntegerStorage::U16(bits), shape).map_err(internal)?;
        return Ok(crate::builtins::common::tensor::tensor_into_value(tensor));
    }
    match value {
        Value::Int(_) => Ok(value),
        Value::Tensor(ref tensor) if tensor.integer_storage().is_some() => Ok(value),
        Value::Tensor(ref tensor) => {
            let class = match tensor.numeric_dtype().class_name() {
                "single" => "single",
                _ => "double",
            };
            Err(invalid_input(class))
        }
        Value::ComplexTensor(ref tensor) if tensor.integer_storage().is_some() => Ok(value),
        Value::Num(_) | Value::Complex(_, _) | Value::ComplexTensor(_) => {
            Err(invalid_input("double"))
        }
        other => Err(invalid_input(
            &crate::builtins::introspection::class_identity::class_name_for_value(&other),
        )),
    }
}
