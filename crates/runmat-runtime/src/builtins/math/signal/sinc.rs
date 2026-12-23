//! MATLAB-compatible normalized `sinc` builtin for RunMat.

use runmat_accelerate_api::{AccelProvider, GpuTensorHandle, GpuTensorStorage};
use runmat_builtins::{
    BuiltinErrorDescriptor, SINC_ERROR_GATHER_FAILED, SINC_ERROR_INTERNAL,
    SINC_ERROR_INVALID_INPUT, SINC_ERROR_MALFORMED_COMPLEX_BUFFER, SINC_ERROR_PROVIDER_FAILED,
    SINC_NONFLOATING_INPUT_EXTENSION,
};
use runmat_macros::runtime_builtin;
use runmat_value::{
    ComplexElement, ComplexStorage, ComplexTensor, HostComplexBuffer, NumericDType, Tensor, Value,
};

use crate::builtins::common::random_args::complex_tensor_into_value;
use crate::builtins::common::spec::{
    BroadcastSemantics, BuiltinFusionSpec, BuiltinGpuSpec, ConstantStrategy, FusionError,
    FusionKernelTemplate, GpuOpKind, ProviderHook, ReductionNaN, ResidencyPolicy, ScalarType,
    ShapeRequirements,
};
use crate::builtins::common::{gpu_helpers, tensor};
use crate::builtins::math::signal::common::output_precision::SignalPrecision;
use crate::builtins::math::signal::common::{
    admit_resident_waveform_operand, map_real_waveform, prepared_real_integer_tensor,
    waveform_input_tensor, SignalCooperation, WaveformOutputMode,
};
use crate::{build_runtime_error, BuiltinResult, RuntimeError};

const BUILTIN_NAME: &str = "sinc";

#[runmat_macros::register_gpu_spec(builtin_path = "crate::builtins::math::signal::sinc")]
pub const GPU_SPEC: BuiltinGpuSpec = BuiltinGpuSpec {
    name: BUILTIN_NAME,
    op_kind: GpuOpKind::Elementwise,
    supported_precisions: &[ScalarType::F32, ScalarType::F64],
    broadcast: BroadcastSemantics::Matlab,
    provider_hooks: &[ProviderHook::Unary { name: "unary_sinc" }],
    constant_strategy: ConstantStrategy::InlineLiteral,
    residency: ResidencyPolicy::NewHandle,
    nan_mode: ReductionNaN::Include,
    two_pass_threshold: None,
    workgroup_size: None,
    accepts_nan_mode: false,
    notes: "Providers may execute normalized sinc on-device via unary_sinc for real and complex-interleaved gpuArrays; unsupported hooks gather and apply the MATLAB-compatible host implementation.",
};

#[runmat_macros::register_fusion_spec(builtin_path = "crate::builtins::math::signal::sinc")]
pub const FUSION_SPEC: BuiltinFusionSpec = BuiltinFusionSpec {
    name: BUILTIN_NAME,
    shape: ShapeRequirements::BroadcastCompatible,
    constant_strategy: ConstantStrategy::InlineLiteral,
    elementwise: Some(FusionKernelTemplate {
        scalar_precisions: &[ScalarType::F32, ScalarType::F64],
        wgsl_body: crate::builtins::common::spec::FusionExprBuilder::new(|ctx, writer| {
            let input = ctx.inputs.first().ok_or(FusionError::MissingInput(0))?;
            writer.write_formatted(format_args!("select(select(sin((3.141592653589793 * {input})) / (3.141592653589793 * {input}), 0.0, isFinite({input}) && floor(abs({input})) == abs({input})), 1.0, {input} == 0.0)"))
        }),
    }),
    reduction: None,
    emits_nan: true,
    notes:
        "Fusion emits a guarded normalized sinc expression with explicit zero and integer branches.",
};

fn sinc_error(error: &'static BuiltinErrorDescriptor) -> RuntimeError {
    sinc_error_with_message(error.message, error)
}

fn sinc_error_with_detail(
    error: &'static BuiltinErrorDescriptor,
    detail: impl AsRef<str>,
) -> RuntimeError {
    sinc_error_with_message(format!("{}: {}", error.message, detail.as_ref()), error)
}

fn sinc_error_with_message(
    message: impl Into<String>,
    error: &'static BuiltinErrorDescriptor,
) -> RuntimeError {
    let mut builder = build_runtime_error(message).with_builtin(BUILTIN_NAME);
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

fn provider_error(err: anyhow::Error) -> RuntimeError {
    crate::runtime_error::with_provider_execution_source(
        sinc_error_with_detail(&SINC_ERROR_PROVIDER_FAILED, err.to_string()),
        err.into(),
    )
}

#[runtime_builtin(
    name = "sinc",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::math::signal::sinc"
)]
async fn sinc_builtin_registered(
    runtime: Option<crate::context::RuntimeContext>,
    value: Value,
) -> BuiltinResult<Value> {
    sinc_in_runtime(runtime.as_ref(), value).await
}

#[cfg(test)]
async fn sinc_builtin(value: Value) -> BuiltinResult<Value> {
    sinc_in_runtime(None, value).await
}

async fn sinc_in_runtime(
    runtime: Option<&crate::context::RuntimeContext>,
    value: Value,
) -> BuiltinResult<Value> {
    let mut cooperation = SignalCooperation::new(runtime, BUILTIN_NAME)
        .with_integer_error_descriptor(&SINC_ERROR_INTERNAL);
    cooperation.completed(0).await?;
    if is_supported_nonfloating_input(&value) {
        crate::compatibility::ensure_builtin_extension_enabled(
            &SINC_NONFLOATING_INPUT_EXTENSION,
            BUILTIN_NAME,
        )?;
    }
    crate::builtins::common::validation::reject_typed_complex_integer(&value, BUILTIN_NAME)?;
    admit_resident_waveform_operand(&value, BUILTIN_NAME, "input", &SINC_ERROR_INTERNAL)?;
    // Only a resident wide integer needs a retained native readback. Host
    // integer sinc has an exact zero/nonzero rule and must not do a separate
    // binary64-exactness scan before its numerical pass.
    let prepared_payload = match &value {
        Value::GpuTensor(handle)
            if runmat_accelerate_api::handle_integer_type(handle)
                .is_some_and(|element| element.element_size() > 4) =>
        {
            cooperation
                .prepare_integer_receipt(&value, &SINC_NONFLOATING_INPUT_EXTENSION)
                .await?
                .into_resident_payload()
        }
        _ => None,
    };
    match value {
        Value::GpuTensor(handle) => sinc_gpu(handle, prepared_payload, &mut cooperation).await,
        Value::Complex(re, im) => {
            let (out_re, out_im) = sinc_complex_value(re, im);
            Ok(Value::Complex(out_re, out_im))
        }
        Value::ComplexTensor(tensor) => sinc_complex_tensor(tensor, &mut cooperation).await,
        Value::CharArray(_) | Value::String(_) | Value::StringArray(_) => {
            Err(sinc_error(&SINC_ERROR_INVALID_INPUT))
        }
        other => sinc_real(other, &mut cooperation).await,
    }
}

fn is_supported_nonfloating_input(value: &Value) -> bool {
    match value {
        Value::Int(_) | Value::Bool(_) | Value::LogicalArray(_) => true,
        Value::Tensor(tensor) => !matches!(
            tensor.numeric_dtype(),
            NumericDType::F64 | NumericDType::F32
        ),
        Value::GpuTensor(handle) => {
            runmat_accelerate_api::handle_is_logical(handle)
                || runmat_accelerate_api::handle_integer_type(handle).is_some()
        }
        _ => false,
    }
}

async fn sinc_gpu(
    handle: GpuTensorHandle,
    prepared_payload: Option<crate::builtins::common::validation::PreparedIntegerPayload>,
    cooperation: &mut SignalCooperation,
) -> BuiltinResult<Value> {
    if runmat_accelerate_api::handle_integer_type(&handle).is_some()
        || runmat_accelerate_api::handle_is_logical(&handle)
    {
        let tensor = match prepared_real_integer_tensor(prepared_payload)
            .map_err(|detail| sinc_error_with_detail(&SINC_ERROR_INVALID_INPUT, detail))?
        {
            Some(tensor) => tensor,
            None => gpu_helpers::gather_tensor_async(&handle)
                .await
                .map_err(|source| {
                    let mut error =
                        sinc_error_with_detail(&SINC_ERROR_GATHER_FAILED, source.message());
                    error.source = Some(Box::new(source));
                    error.gpu_gather_retry = crate::GpuGatherRetry::Never;
                    error
                })?,
        };
        let host = tensor::tensor_into_value(
            sinc_tensor_mode(tensor, WaveformOutputMode::Double, cooperation).await?,
        );
        return gpu_helpers::restore_class_preserving_value(&handle, host, BUILTIN_NAME);
    }
    if let Some(provider) = gpu_helpers::exact_provider_for_handle(&handle) {
        if runmat_accelerate_api::handle_precision(&handle)
            .is_some_and(|precision| precision != provider.precision())
            || runmat_accelerate_api::handle_integer_type(&handle).is_some()
            || runmat_accelerate_api::handle_is_logical(&handle)
        {
            return sinc_gpu_host_fallback(provider, &handle, cooperation).await;
        }
        match provider.unary_sinc(&handle).await {
            Ok(out) => {
                let contract = gpu_helpers::UnaryGpuOutputContract {
                    storage: runmat_accelerate_api::handle_storage(&handle),
                    precision: runmat_accelerate_api::handle_precision(&handle),
                    integer: None,
                    logical: false,
                    alias: gpu_helpers::GpuOutputAliasPolicy::RequireDistinctAllocation,
                };
                if !gpu_helpers::unary_gpu_output_matches(&out, &handle, provider, contract) {
                    let mut error = sinc_error_with_detail(
                        &SINC_ERROR_INTERNAL,
                        "provider returned malformed or aliased unary output",
                    );
                    error.gpu_gather_retry = crate::GpuGatherRetry::Never;
                    return Err(gpu_helpers::reject_gpu_output(out, error));
                }
                let out = gpu_helpers::propagate_owned_output_provenance(out, [&handle])?;
                return gpu_helpers::resident_gpu_value(out);
            }
            Err(err) if gpu_helpers::provider_hook_allows_host_fallback(&err) => {
                return sinc_gpu_host_fallback(provider, &handle, cooperation).await;
            }
            Err(err) => return Err(provider_error(err)),
        }
    }
    let tensor = gpu_helpers::gather_tensor_async(&handle).await?;
    Ok(tensor::tensor_into_value(
        sinc_tensor(tensor, cooperation).await?,
    ))
}

async fn sinc_gpu_host_fallback(
    provider: &dyn AccelProvider,
    handle: &GpuTensorHandle,
    cooperation: &mut SignalCooperation,
) -> BuiltinResult<Value> {
    let host = gpu_helpers::download_floating_projection_async(provider, handle)
        .await
        .map_err(|err| {
            let mut failure = sinc_error_with_detail(&SINC_ERROR_GATHER_FAILED, err.to_string());
            failure.source = Some(Box::new(err));
            failure.gpu_gather_retry = crate::GpuGatherRetry::Never;
            failure
        })?;

    let runmat_accelerate_api::HostTensorOwned {
        mut data,
        shape,
        storage,
    } = host;
    let precision = SignalPrecision::of_handle(handle);
    if precision == SignalPrecision::Single {
        for chunk in data.chunks_mut(4096) {
            for value in chunk.iter_mut() {
                *value = (*value as f32) as f64;
            }
            cooperation.completed(chunk.len() as u64).await?;
        }
    }

    if storage == GpuTensorStorage::ComplexInterleaved {
        let chunks = data.chunks_exact(2);
        if !chunks.remainder().is_empty() {
            return Err(sinc_error(&SINC_ERROR_MALFORMED_COMPLEX_BUFFER));
        }
        let mut complex = Vec::new();
        complex.try_reserve_exact(data.len() / 2).map_err(|cause| {
            crate::builtins::math::signal::common::WaveformMapError::Allocation(cause)
                .into_runtime_error(BUILTIN_NAME, &SINC_ERROR_INTERNAL)
        })?;
        for chunk in data.chunks(4096) {
            for pair in chunk.chunks_exact(2) {
                complex.push((pair[0], pair[1]));
            }
            cooperation.completed(chunk.len() as u64).await?;
        }
        let dtype = match precision {
            SignalPrecision::Single => NumericDType::F32,
            SignalPrecision::Double => NumericDType::F64,
        };
        let tensor = ComplexTensor::from_f64_values_with_dtype(complex, shape, dtype)
            .map_err(|e| sinc_error_with_detail(&SINC_ERROR_INTERNAL, &e))?;
        let host = sinc_complex_tensor(tensor, cooperation).await?;
        return gpu_helpers::restore_class_preserving_value(handle, host, BUILTIN_NAME);
    }

    let dtype = match precision {
        SignalPrecision::Single => NumericDType::F32,
        SignalPrecision::Double => NumericDType::F64,
    };
    let tensor = Tensor::new_with_dtype(data, shape, dtype)
        .map_err(|e| sinc_error_with_detail(&SINC_ERROR_INTERNAL, &e))?;
    let host = tensor::tensor_into_value(sinc_tensor(tensor, cooperation).await?);
    gpu_helpers::restore_class_preserving_value(handle, host, BUILTIN_NAME)
}

async fn sinc_real(value: Value, cooperation: &mut SignalCooperation) -> BuiltinResult<Value> {
    let tensor = waveform_input_tensor(value, BUILTIN_NAME, cooperation)
        .await?
        .map_err(|error| {
            error.into_runtime_error(
                BUILTIN_NAME,
                &SINC_ERROR_INVALID_INPUT,
                &SINC_ERROR_INTERNAL,
            )
        })?;
    Ok(tensor::tensor_into_value(
        sinc_tensor(tensor, cooperation).await?,
    ))
}

async fn sinc_tensor(tensor: Tensor, cooperation: &mut SignalCooperation) -> BuiltinResult<Tensor> {
    sinc_tensor_mode(tensor, WaveformOutputMode::PreserveSingle, cooperation).await
}

async fn sinc_tensor_mode(
    tensor: Tensor,
    output_mode: WaveformOutputMode,
    cooperation: &mut SignalCooperation,
) -> BuiltinResult<Tensor> {
    map_real_waveform(tensor, output_mode, sinc_real_value, cooperation)
        .await?
        .map_err(|error| error.into_runtime_error(BUILTIN_NAME, &SINC_ERROR_INTERNAL))
}

async fn sinc_complex_tensor(
    tensor: ComplexTensor,
    cooperation: &mut SignalCooperation,
) -> BuiltinResult<Value> {
    cooperation.completed(0).await?;
    let (storage, shape) = tensor.into_complex_storage_and_shape();
    let storage = match storage {
        ComplexStorage::F64(values) => ComplexStorage::F64(
            map_complex_values(
                values,
                std::convert::identity,
                std::convert::identity,
                cooperation,
            )
            .await?,
        ),
        ComplexStorage::F32(values) => ComplexStorage::F32(
            map_complex_values(
                values,
                |(re, im)| (f64::from(re), f64::from(im)),
                |(re, im)| (re as f32, im as f32),
                cooperation,
            )
            .await?,
        ),
        ComplexStorage::Integer(_) => return Err(sinc_error(&SINC_ERROR_INVALID_INPUT)),
    };
    let tensor = ComplexTensor::from_complex_storage(storage, shape)
        .map_err(|e| sinc_error_with_detail(&SINC_ERROR_INTERNAL, &e))?;
    Ok(complex_tensor_into_value(tensor))
}

async fn map_complex_values<Input: Copy, Output: Copy>(
    values: HostComplexBuffer<Input>,
    into_double: impl Fn((Input, Input)) -> (f64, f64),
    from_double: impl Fn((f64, f64)) -> (Output, Output),
    cooperation: &mut SignalCooperation,
) -> BuiltinResult<HostComplexBuffer<Output>> {
    let mut result = Vec::new();
    result.try_reserve_exact(values.len()).map_err(|cause| {
        crate::builtins::math::signal::common::WaveformMapError::Allocation(cause)
            .into_runtime_error(BUILTIN_NAME, &SINC_ERROR_INTERNAL)
    })?;
    for chunk in values.chunks(4096) {
        for &value in chunk {
            let (re, im) = into_double((value.0, value.1));
            let (re, im) = from_double(sinc_complex_value(re, im));
            result.push(ComplexElement(re, im));
        }
        cooperation.completed(chunk.len() as u64).await?;
    }
    Ok(HostComplexBuffer::from_elements(result))
}

#[inline]
fn sinc_real_value(value: f64) -> f64 {
    if value == 0.0 {
        return 1.0;
    }
    if value.is_finite() && value.fract() == 0.0 {
        return 0.0;
    }
    let scaled = std::f64::consts::PI * value;
    scaled.sin() / scaled
}

fn sinc_complex_value(re: f64, im: f64) -> (f64, f64) {
    if im == 0.0 {
        return (sinc_real_value(re), 0.0);
    }

    let scaled_re = std::f64::consts::PI * re;
    let scaled_im = std::f64::consts::PI * im;
    let num_re = scaled_re.sin() * scaled_im.cosh();
    let num_im = scaled_re.cos() * scaled_im.sinh();
    let denom_norm = scaled_re.mul_add(scaled_re, scaled_im * scaled_im);
    (
        (num_re * scaled_re + num_im * scaled_im) / denom_norm,
        (num_im * scaled_re - num_re * scaled_im) / denom_norm,
    )
}

#[cfg(test)]
mod tests;
