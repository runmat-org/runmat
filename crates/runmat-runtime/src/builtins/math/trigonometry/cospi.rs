//! MATLAB-compatible `cospi` builtin for RunMat.

use runmat_accelerate_api::GpuTensorHandle;
use runmat_builtins::{
    BuiltinErrorDescriptor, COSPI_CHARACTER_INPUT_EXTENSION, COSPI_ERROR_INTERNAL,
    COSPI_ERROR_INVALID_INPUT, COSPI_INTEGER_INPUT_EXTENSION, COSPI_LOGICAL_INPUT_EXTENSION,
};
#[cfg(test)]
use runmat_builtins::{COSPI_DESCRIPTOR, COSPI_INTEGER_CAPABILITIES};
use runmat_macros::runtime_builtin;
use runmat_value::{CharArray, ComplexStorage, ComplexTensor, NumericDType, Tensor, Value};

use crate::builtins::common::random_args::complex_tensor_into_value;
use crate::builtins::common::spec::{
    BroadcastSemantics, BuiltinFusionSpec, BuiltinGpuSpec, ConstantStrategy, GpuOpKind,
    ReductionNaN, ResidencyPolicy, ShapeRequirements,
};
use crate::builtins::common::{gpu_helpers, tensor};
use crate::builtins::math::trigonometry::pi_helpers::{cospi_complex, cospi_real};
use crate::{build_runtime_error, BuiltinResult, RuntimeError};

const BUILTIN_NAME: &str = "cospi";

#[runmat_macros::register_gpu_spec(builtin_path = "crate::builtins::math::trigonometry::cospi")]
pub const GPU_SPEC: BuiltinGpuSpec = BuiltinGpuSpec {
    name: BUILTIN_NAME,
    op_kind: GpuOpKind::Custom("trig_pi"),
    supported_precisions: &[],
    broadcast: BroadcastSemantics::None,
    provider_hooks: &[],
    constant_strategy: ConstantStrategy::InlineLiteral,
    residency: ResidencyPolicy::NewHandle,
    nan_mode: ReductionNaN::Include,
    two_pass_threshold: None,
    workgroup_size: None,
    accepts_nan_mode: false,
    notes: "RunMat gathers gpuArray inputs, evaluates cospi on the host to preserve exact integer and half-integer results, and uploads a new result handle to the input's owning provider.",
};

#[runmat_macros::register_fusion_spec(builtin_path = "crate::builtins::math::trigonometry::cospi")]
pub const FUSION_SPEC: BuiltinFusionSpec = BuiltinFusionSpec {
    name: BUILTIN_NAME,
    shape: ShapeRequirements::BroadcastCompatible,
    constant_strategy: ConstantStrategy::InlineLiteral,
    elementwise: None,
    reduction: None,
    emits_nan: false,
    notes:
        "Fusion is disabled because lowering to cos(x*pi) would lose cospi's exactness guarantees.",
};

#[runtime_builtin(
    name = "cospi",
    binding_variant = "default",
    builtin_path = "crate::builtins::math::trigonometry::cospi"
)]
async fn cospi_builtin(value: Value) -> BuiltinResult<Value> {
    crate::output_count::validate_fixed_outputs(
        &runmat_builtins::COSPI_DESCRIPTOR,
        &runmat_builtins::COSPI_ERROR_TOO_MANY_OUTPUTS,
        "cospi",
    )?;
    ensure_extensions(&value)?;
    crate::builtins::common::validation::reject_typed_complex_integer_for(
        &value,
        runmat_builtins::COSPI_CATALOG_ENTRY.identity,
        &runmat_builtins::COSPI_ERROR_INVALID_INPUT,
    )?;
    match value {
        Value::GpuTensor(handle) => cospi_gpu(handle).await,
        Value::Complex(re, im) => {
            let (out_re, out_im) = cospi_complex(re, im);
            Ok(Value::Complex(out_re, out_im))
        }
        Value::ComplexTensor(tensor) => cospi_complex_tensor(tensor),
        Value::CharArray(array) => cospi_char_array(array),
        Value::String(_) | Value::StringArray(_) => Err(cospi_error(&COSPI_ERROR_INVALID_INPUT)),
        other => cospi_real_value(other),
    }
}

fn cospi_char_array(array: CharArray) -> BuiltinResult<Value> {
    let data = array
        .iter_column_major()
        .map(|value| if u32::from(value) % 2 == 0 { 1.0 } else { -1.0 })
        .collect();
    let tensor = Tensor::new(data, array.shape)
        .map_err(|err| cospi_error_with_detail(&COSPI_ERROR_INTERNAL, err))?;
    Ok(tensor::tensor_into_value(tensor))
}

fn ensure_extensions(value: &Value) -> BuiltinResult<()> {
    if is_integer(value) {
        crate::compatibility::ensure_builtin_extension_enabled(
            &COSPI_INTEGER_INPUT_EXTENSION,
            BUILTIN_NAME,
        )?;
    }
    if matches!(value, Value::Bool(_) | Value::LogicalArray(_))
        || matches!(value, Value::GpuTensor(h) if runmat_accelerate_api::handle_is_logical(h))
    {
        crate::compatibility::ensure_builtin_extension_enabled(
            &COSPI_LOGICAL_INPUT_EXTENSION,
            BUILTIN_NAME,
        )?;
    }
    if matches!(value, Value::CharArray(_)) {
        crate::compatibility::ensure_builtin_extension_enabled(
            &COSPI_CHARACTER_INPUT_EXTENSION,
            BUILTIN_NAME,
        )?;
    }
    Ok(())
}
fn is_integer(value: &Value) -> bool {
    crate::builtins::common::validation::value_contains_native_integer_class(value)
}

async fn cospi_gpu(handle: GpuTensorHandle) -> BuiltinResult<Value> {
    let source = handle.clone();
    let gathered = gpu_helpers::gather_value_async(&Value::GpuTensor(handle)).await?;
    let host = match gathered {
        Value::Complex(re, im) => {
            let (out_re, out_im) = cospi_complex(re, im);
            Ok(Value::Complex(out_re, out_im))
        }
        Value::ComplexTensor(tensor) => cospi_complex_tensor(tensor),
        other => cospi_real_value(other),
    }?;
    let host = crate::builtins::math::resident_real_unary::preserve_elementwise_scalar_shape(
        host,
        source.shape(),
        BUILTIN_NAME,
    )?;
    gpu_helpers::restore_class_preserving_value(&source, host, BUILTIN_NAME)
}

fn cospi_real_value(value: Value) -> BuiltinResult<Value> {
    if let Value::Int(ref integer) = value {
        return Ok(Value::Num(if integer_is_even(integer) {
            1.0
        } else {
            -1.0
        }));
    }
    let tensor = tensor::value_into_tensor_for(BUILTIN_NAME, value)
        .map_err(|err| cospi_error_with_detail(&COSPI_ERROR_INVALID_INPUT, err))?;
    cospi_tensor(tensor).map(tensor::tensor_into_value)
}

fn cospi_tensor(tensor: Tensor) -> BuiltinResult<Tensor> {
    if let Some(storage) = tensor.integer_storage() {
        let data = storage
            .exact_values()
            .iter()
            .map(|v| if integer_is_even(v) { 1.0 } else { -1.0 })
            .collect();
        return Tensor::new(data, tensor.shape().to_vec())
            .map_err(|err| cospi_error_with_detail(&COSPI_ERROR_INTERNAL, err));
    }
    if tensor.numeric_dtype() == NumericDType::F32 {
        let data = tensor
            .as_f32_slice()
            .expect("single tensor storage")
            .iter()
            .map(|&v| cospi_real(f64::from(v)) as f32)
            .collect();
        return Tensor::from_f32(data, tensor.shape().to_vec())
            .map_err(|err| cospi_error_with_detail(&COSPI_ERROR_INTERNAL, err));
    }
    let data = tensor::tensor_values_f64_cow(&tensor)
        .iter()
        .map(|&value| cospi_real(value))
        .collect();
    Tensor::new(data, tensor.shape().to_vec())
        .map_err(|err| cospi_error_with_detail(&COSPI_ERROR_INTERNAL, err))
}

fn integer_is_even(value: &runmat_value::IntValue) -> bool {
    match value {
        runmat_value::IntValue::I8(v) => v % 2 == 0,
        runmat_value::IntValue::I16(v) => v % 2 == 0,
        runmat_value::IntValue::I32(v) => v % 2 == 0,
        runmat_value::IntValue::I64(v) => v % 2 == 0,
        runmat_value::IntValue::U8(v) => v % 2 == 0,
        runmat_value::IntValue::U16(v) => v % 2 == 0,
        runmat_value::IntValue::U32(v) => v % 2 == 0,
        runmat_value::IntValue::U64(v) => v % 2 == 0,
    }
}

fn cospi_complex_tensor(tensor: ComplexTensor) -> BuiltinResult<Value> {
    let (storage, shape) = tensor.into_complex_storage_and_shape();
    let converted = match storage {
        ComplexStorage::F32(values) => ComplexTensor::from_f32(
            values
                .into_iter()
                .map(|(re, im)| {
                    let (re, im) = cospi_complex(f64::from(re), f64::from(im));
                    (re as f32, im as f32)
                })
                .collect(),
            shape,
        ),
        ComplexStorage::F64(values) => ComplexTensor::new(
            values
                .into_iter()
                .map(|(re, im)| cospi_complex(re, im))
                .collect(),
            shape,
        ),
        ComplexStorage::Integer(_) => Err("typed complex integer input is unsupported".into()),
    }
    .map_err(|err| cospi_error_with_detail(&COSPI_ERROR_INTERNAL, err))?;
    Ok(complex_tensor_into_value(converted))
}

fn cospi_error(error: &'static BuiltinErrorDescriptor) -> RuntimeError {
    let mut builder = build_runtime_error(error.message).with_builtin(BUILTIN_NAME);
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

fn cospi_error_with_detail(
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
