//! MATLAB-compatible `sinpi` builtin for RunMat.

use runmat_accelerate_api::GpuTensorHandle;
use runmat_builtins::{
    BuiltinErrorDescriptor, SINPI_CHARACTER_INPUT_EXTENSION, SINPI_ERROR_INTERNAL,
    SINPI_ERROR_INVALID_INPUT, SINPI_INTEGER_INPUT_EXTENSION, SINPI_LOGICAL_INPUT_EXTENSION,
};
#[cfg(test)]
use runmat_builtins::{SINPI_DESCRIPTOR, SINPI_INTEGER_CAPABILITIES};
use runmat_macros::runtime_builtin;
use runmat_value::{CharArray, ComplexStorage, ComplexTensor, NumericDType, Tensor, Value};

use crate::builtins::common::random_args::complex_tensor_into_value;
use crate::builtins::common::spec::{
    BroadcastSemantics, BuiltinFusionSpec, BuiltinGpuSpec, ConstantStrategy, GpuOpKind,
    ReductionNaN, ResidencyPolicy, ShapeRequirements,
};
use crate::builtins::common::{gpu_helpers, tensor};
use crate::builtins::math::trigonometry::pi_helpers::{sinpi_complex, sinpi_real};
use crate::{build_runtime_error, BuiltinResult, RuntimeError};

const BUILTIN_NAME: &str = "sinpi";
#[runmat_macros::register_gpu_spec(builtin_path = "crate::builtins::math::trigonometry::sinpi")]
pub const GPU_SPEC: BuiltinGpuSpec = BuiltinGpuSpec {
    name: BUILTIN_NAME,
    op_kind: GpuOpKind::Custom("trig_pi"),
    supported_precisions: &[],
    broadcast: BroadcastSemantics::None,
    provider_hooks: &[],
    constant_strategy: ConstantStrategy::InlineLiteral,
    residency: ResidencyPolicy::GatherImmediately,
    nan_mode: ReductionNaN::Include,
    two_pass_threshold: None,
    workgroup_size: None,
    accepts_nan_mode: false,
    notes: "RunMat gathers gpuArray inputs and evaluates sinpi on the host to preserve exact integer and half-integer results.",
};

#[runmat_macros::register_fusion_spec(builtin_path = "crate::builtins::math::trigonometry::sinpi")]
pub const FUSION_SPEC: BuiltinFusionSpec = BuiltinFusionSpec {
    name: BUILTIN_NAME,
    shape: ShapeRequirements::BroadcastCompatible,
    constant_strategy: ConstantStrategy::InlineLiteral,
    elementwise: None,
    reduction: None,
    emits_nan: false,
    notes:
        "Fusion is disabled because lowering to sin(x*pi) would lose sinpi's exactness guarantees.",
};

#[runtime_builtin(
    name = "sinpi",
    binding_variant = "default",
    builtin_path = "crate::builtins::math::trigonometry::sinpi"
)]
async fn sinpi_builtin(value: Value) -> BuiltinResult<Value> {
    crate::output_count::validate_fixed_outputs(
        &runmat_builtins::SINPI_DESCRIPTOR,
        &runmat_builtins::SINPI_ERROR_TOO_MANY_OUTPUTS,
        "sinpi",
    )?;
    if crate::builtins::common::validation::value_contains_native_integer_class(&value) {
        crate::compatibility::ensure_builtin_extension_enabled(
            &SINPI_INTEGER_INPUT_EXTENSION,
            BUILTIN_NAME,
        )?;
    }
    if matches!(&value, Value::Bool(_) | Value::LogicalArray(_))
        || matches!(&value, Value::GpuTensor(handle) if runmat_accelerate_api::handle_is_logical(handle))
    {
        crate::compatibility::ensure_builtin_extension_enabled(
            &SINPI_LOGICAL_INPUT_EXTENSION,
            BUILTIN_NAME,
        )?;
    }
    if matches!(&value, Value::CharArray(_)) {
        crate::compatibility::ensure_builtin_extension_enabled(
            &SINPI_CHARACTER_INPUT_EXTENSION,
            BUILTIN_NAME,
        )?;
    }
    crate::builtins::common::validation::reject_typed_complex_integer_for(
        &value,
        runmat_builtins::SINPI_CATALOG_ENTRY.identity,
        &runmat_builtins::SINPI_ERROR_INVALID_INPUT,
    )?;
    match value {
        Value::GpuTensor(handle) => sinpi_gpu(handle).await,
        Value::Complex(re, im) => {
            let (out_re, out_im) = sinpi_complex(re, im);
            Ok(Value::Complex(out_re, out_im))
        }
        Value::ComplexTensor(tensor) => sinpi_complex_tensor(tensor),
        Value::CharArray(array) => sinpi_char_array(array),
        Value::String(_) | Value::StringArray(_) => Err(sinpi_error(&SINPI_ERROR_INVALID_INPUT)),
        other => sinpi_real_value(other),
    }
}

fn sinpi_char_array(array: CharArray) -> BuiltinResult<Value> {
    let tensor = Tensor::new(vec![0.0; array.data().len()], array.shape)
        .map_err(|err| sinpi_error_with_detail(&SINPI_ERROR_INTERNAL, err))?;
    Ok(tensor::tensor_into_value(tensor))
}

async fn sinpi_gpu(handle: GpuTensorHandle) -> BuiltinResult<Value> {
    let gathered = gpu_helpers::gather_value_async(&Value::GpuTensor(handle)).await?;
    match gathered {
        Value::Complex(re, im) => {
            let (out_re, out_im) = sinpi_complex(re, im);
            Ok(Value::Complex(out_re, out_im))
        }
        Value::ComplexTensor(tensor) => sinpi_complex_tensor(tensor),
        other => sinpi_real_value(other),
    }
}

fn sinpi_real_value(value: Value) -> BuiltinResult<Value> {
    let tensor = tensor::value_into_tensor_for(BUILTIN_NAME, value)
        .map_err(|err| sinpi_error_with_detail(&SINPI_ERROR_INVALID_INPUT, err))?;
    sinpi_tensor(tensor).map(tensor::tensor_into_value)
}

fn sinpi_tensor(tensor: Tensor) -> BuiltinResult<Tensor> {
    if tensor.integer_storage().is_some() {
        return Tensor::new(vec![0.0; tensor.len()], tensor.shape().to_vec())
            .map_err(|err| sinpi_error_with_detail(&SINPI_ERROR_INTERNAL, err));
    }
    if tensor.numeric_dtype() == NumericDType::F32 {
        let data = tensor
            .as_f32_slice()
            .expect("single tensor storage")
            .iter()
            .map(|&value| sinpi_real(f64::from(value)) as f32)
            .collect();
        return Tensor::from_f32(data, tensor.shape().to_vec())
            .map_err(|err| sinpi_error_with_detail(&SINPI_ERROR_INTERNAL, err));
    }
    let data = tensor::tensor_values_f64_cow(&tensor)
        .iter()
        .map(|&value| sinpi_real(value))
        .collect();
    Tensor::new(data, tensor.shape().to_vec())
        .map_err(|err| sinpi_error_with_detail(&SINPI_ERROR_INTERNAL, err))
}

fn sinpi_complex_tensor(tensor: ComplexTensor) -> BuiltinResult<Value> {
    let (storage, shape) = tensor.into_complex_storage_and_shape();
    let converted = match storage {
        ComplexStorage::F32(values) => ComplexTensor::from_f32(
            values
                .into_iter()
                .map(|(re, im)| {
                    let (out_re, out_im) = sinpi_complex(f64::from(re), f64::from(im));
                    (out_re as f32, out_im as f32)
                })
                .collect(),
            shape,
        ),
        ComplexStorage::F64(values) => ComplexTensor::new(
            values
                .into_iter()
                .map(|(re, im)| sinpi_complex(re, im))
                .collect(),
            shape,
        ),
        ComplexStorage::Integer(_) => Err("typed complex integer input is unsupported".into()),
    }
    .map_err(|err| sinpi_error_with_detail(&SINPI_ERROR_INTERNAL, err))?;
    Ok(complex_tensor_into_value(converted))
}

fn sinpi_error(error: &'static BuiltinErrorDescriptor) -> RuntimeError {
    let mut builder = build_runtime_error(error.message).with_builtin(BUILTIN_NAME);
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

fn sinpi_error_with_detail(
    error: &'static BuiltinErrorDescriptor,
    detail: impl std::fmt::Display,
) -> RuntimeError {
    let mut builder =
        build_runtime_error(format!("{}: {}", error.message, detail)).with_builtin(BUILTIN_NAME);
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

#[cfg(test)]
mod tests;
