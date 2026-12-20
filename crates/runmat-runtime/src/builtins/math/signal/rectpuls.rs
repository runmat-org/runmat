//! MATLAB-compatible `rectpuls` builtin for rectangular pulse samples.

use runmat_accelerate_api::GpuTensorHandle;
use runmat_builtins::{
    BuiltinErrorDescriptor, RECTPULS_ERROR_ARG_COUNT, RECTPULS_ERROR_INTERNAL,
    RECTPULS_ERROR_INVALID_INPUT, RECTPULS_ERROR_WIDTH_INVALID, RECTPULS_EXPLICIT_GPU_EXTENSION,
    RECTPULS_INTEGER_T_EXTENSION, RECTPULS_INTEGER_W_EXTENSION,
};
use runmat_macros::runtime_builtin;
use runmat_value::{Tensor, Value};

use crate::builtins::common::gpu_helpers;
use crate::builtins::common::tensor::tensor_into_value;
use crate::builtins::math::signal::common::{
    admit_real_waveform_sample, admit_resident_waveform_operand, map_real_waveform,
    prepared_real_integer_tensor, waveform_input_tensor, PreparedWaveformControl,
    SignalCooperation, WaveformControlError, WaveformOutputMode,
};
use crate::{build_runtime_error, BuiltinResult, RuntimeError};

const BUILTIN_NAME: &str = "rectpuls";

fn rectpuls_error(error: &'static BuiltinErrorDescriptor) -> RuntimeError {
    rectpuls_error_with_message(error.message, error)
}

fn rectpuls_error_with_detail(
    error: &'static BuiltinErrorDescriptor,
    detail: impl AsRef<str>,
) -> RuntimeError {
    rectpuls_error_with_message(format!("{}: {}", error.message, detail.as_ref()), error)
}

fn rectpuls_error_with_message(
    message: impl Into<String>,
    error: &'static BuiltinErrorDescriptor,
) -> RuntimeError {
    let mut builder = build_runtime_error(message).with_builtin(BUILTIN_NAME);
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

fn rectpuls_error_with_source(
    error: &'static BuiltinErrorDescriptor,
    detail: impl AsRef<str>,
    source: RuntimeError,
) -> RuntimeError {
    let mut builder = build_runtime_error(format!("{}: {}", error.message, detail.as_ref()))
        .with_builtin(BUILTIN_NAME)
        .with_source(source);
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    let mut failure = builder.build();
    failure.gpu_gather_retry = crate::GpuGatherRetry::Never;
    failure
}

pub(crate) fn rectpuls_scalar(t: f64, width: f64) -> f64 {
    if t.is_nan() {
        return f64::NAN;
    }
    // Doubling a finite sample is exact in binary64 unless it overflows,
    // whereas halving the smallest positive width can round to zero.
    let doubled_time = t * 2.0;
    if doubled_time >= -width && doubled_time < width {
        1.0
    } else {
        0.0
    }
}

pub(crate) fn validate_width(width: f64) -> Result<f64, String> {
    if !width.is_finite() || width <= 0.0 {
        Err(format!("got {width}"))
    } else {
        Ok(width)
    }
}

#[runtime_builtin(
    name = "rectpuls",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::math::signal::rectpuls"
)]
async fn rectpuls_builtin_registered(
    runtime: Option<crate::context::RuntimeContext>,
    t: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    rectpuls_in_runtime(runtime.as_ref(), t, rest).await
}

#[cfg(test)]
async fn rectpuls_builtin(t: Value, rest: Vec<Value>) -> BuiltinResult<Value> {
    let rest =
        crate::execution::RootedValues::new(rest).map_err(|error| error.into_runtime_error())?;
    rectpuls_in_runtime(None, t, rest.into()).await
}

async fn rectpuls_in_runtime(
    runtime: Option<&crate::context::RuntimeContext>,
    t: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    let mut cooperation = SignalCooperation::new(runtime, BUILTIN_NAME)
        .with_integer_error_descriptor(&RECTPULS_ERROR_INTERNAL);
    cooperation.completed(0).await?;
    ensure_rectpuls_compatibility(&t, rest.view())?;
    let mut width = prepare_width(rest.view())?;
    crate::builtins::common::validation::reject_typed_complex_integer(&t, BUILTIN_NAME)?;
    admit_real_waveform_sample(&t).map_err(|_| rectpuls_error(&RECTPULS_ERROR_INVALID_INPUT))?;
    if let Some(control) = &mut width {
        control
            .admit_host_boundary(&mut cooperation)
            .await
            .map_err(width_control_error)?;
    }
    if let Some(control) = &width {
        control
            .admit_resident_metadata(BUILTIN_NAME, &RECTPULS_ERROR_INTERNAL)
            .map_err(width_control_error)?;
    }
    admit_resident_waveform_operand(&t, BUILTIN_NAME, "sample", &RECTPULS_ERROR_INTERNAL)?;
    // Authenticate every resident operand before preparation can download a
    // wide integer sample. The same handles later protect output restoration.
    let (gpu_source, resident_inputs) = rectpuls_gpu_source(&t, rest.view())?;
    let prepared = cooperation
        .prepare_integer_boundary(&t, &RECTPULS_INTEGER_T_EXTENSION, "T")
        .await?;
    let prepared_payload = prepared.into_resident_payload();
    let width = resolve_width(width, &mut cooperation).await?;
    let tensor = match prepared_real_integer_tensor(prepared_payload)
        .map_err(|detail| rectpuls_error_with_detail(&RECTPULS_ERROR_INVALID_INPUT, detail))?
    {
        Some(tensor) => tensor,
        None => rectpuls_input_tensor(t, &mut cooperation).await?,
    };
    let output = map_real_waveform(
        tensor,
        WaveformOutputMode::Double,
        |value| rectpuls_scalar(value, width),
        &mut cooperation,
    )
    .await?
    .map_err(|error| error.into_runtime_error(BUILTIN_NAME, &RECTPULS_ERROR_INTERNAL))?;
    let Some(source) = gpu_source else {
        return Ok(tensor_into_value(output));
    };
    let protected: Vec<_> = resident_inputs.iter().collect();
    let restored = gpu_helpers::restore_class_preserving_value_protecting(
        &source,
        Value::Tensor(output),
        BUILTIN_NAME,
        &protected,
    )?;
    if runmat_accelerate_api::handle_is_explicit(&source)
        && !matches!(restored, Value::GpuTensor(_))
    {
        return Err(rectpuls_error_with_detail(
            &RECTPULS_ERROR_INTERNAL,
            "provider cannot preserve explicit gpuArray output residency",
        ));
    }
    Ok(restored)
}

fn ensure_rectpuls_compatibility(
    t: &Value,
    rest: crate::call::FunctionArgumentView<'_>,
) -> BuiltinResult<()> {
    if crate::builtins::common::validation::value_has_native_integer_class(t) {
        crate::compatibility::ensure_builtin_extension_enabled(
            &RECTPULS_INTEGER_T_EXTENSION,
            BUILTIN_NAME,
        )?;
    }
    if std::iter::once(t)
        .chain(rest.iter())
        .any(|value| matches!(value, Value::GpuTensor(handle) if runmat_accelerate_api::handle_is_explicit(handle)))
    {
        crate::compatibility::ensure_builtin_extension_enabled(
            &RECTPULS_EXPLICIT_GPU_EXTENSION,
            BUILTIN_NAME,
        )?;
    }
    Ok(())
}

fn rectpuls_gpu_source(
    t: &Value,
    rest: crate::call::FunctionArgumentView<'_>,
) -> BuiltinResult<(Option<GpuTensorHandle>, Vec<GpuTensorHandle>)> {
    let handles: Vec<_> = std::iter::once(t)
        .chain(rest.iter())
        .filter_map(|value| match value {
            Value::GpuTensor(handle) => Some(handle.clone()),
            _ => None,
        })
        .collect();
    let source = gpu_helpers::select_resident_output_source(handles.iter().cloned(), BUILTIN_NAME)?;
    Ok((source, handles))
}

fn prepare_width<'a>(
    rest: crate::call::FunctionArgumentView<'a>,
) -> BuiltinResult<Option<PreparedWaveformControl<'a>>> {
    match rest.len() {
        0 => Ok(None),
        1 => {
            let prepared = PreparedWaveformControl::admit(
                rest.first().expect("single width operand was checked"),
                &RECTPULS_INTEGER_W_EXTENSION,
                BUILTIN_NAME,
                "W",
            )
            .map_err(width_control_error)?;
            if let Some(raw) = prepared.host_value() {
                validate_width(raw).map_err(|err| {
                    rectpuls_error_with_detail(&RECTPULS_ERROR_WIDTH_INVALID, err)
                })?;
            }
            Ok(Some(prepared))
        }
        _ => Err(rectpuls_error_with_detail(
            &RECTPULS_ERROR_ARG_COUNT,
            format!("got {}", rest.len() + 1),
        )),
    }
}

async fn resolve_width(
    control: Option<PreparedWaveformControl<'_>>,
    cooperation: &mut SignalCooperation,
) -> BuiltinResult<f64> {
    let Some(control) = control else {
        return Ok(1.0);
    };
    let raw = control
        .resolve(cooperation)
        .await
        .map_err(width_control_error)?;
    validate_width(raw)
        .map_err(|err| rectpuls_error_with_detail(&RECTPULS_ERROR_WIDTH_INVALID, err))
}

fn width_control_error(error: WaveformControlError) -> RuntimeError {
    match error {
        WaveformControlError::Invalid(detail) => {
            rectpuls_error_with_detail(&RECTPULS_ERROR_WIDTH_INVALID, detail)
        }
        WaveformControlError::Boundary(source) => source,
        WaveformControlError::Provider(source) => {
            rectpuls_error_with_source(&RECTPULS_ERROR_INTERNAL, "control admission failed", source)
        }
    }
}

async fn rectpuls_input_tensor(
    value: Value,
    cooperation: &mut SignalCooperation,
) -> BuiltinResult<Tensor> {
    match value {
        Value::GpuTensor(handle) => {
            gpu_helpers::gather_tensor_async(&handle)
                .await
                .map_err(|source| {
                    rectpuls_error_with_source(
                        &RECTPULS_ERROR_INTERNAL,
                        "gpu gather failed",
                        source,
                    )
                })
        }
        Value::Complex(_, _) | Value::ComplexTensor(_) => {
            Err(rectpuls_error(&RECTPULS_ERROR_INVALID_INPUT))
        }
        Value::String(_) | Value::StringArray(_) | Value::CharArray(_) => {
            Err(rectpuls_error(&RECTPULS_ERROR_INVALID_INPUT))
        }
        other => waveform_input_tensor(other, BUILTIN_NAME, cooperation)
            .await?
            .map_err(|error| {
                error.into_runtime_error(
                    BUILTIN_NAME,
                    &RECTPULS_ERROR_INVALID_INPUT,
                    &RECTPULS_ERROR_INTERNAL,
                )
            }),
    }
}

#[cfg(test)]
mod tests;
