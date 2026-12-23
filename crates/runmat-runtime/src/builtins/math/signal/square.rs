//! MATLAB-compatible `square` builtin for RunMat.
//!
//! `y = square(t)` evaluates a square wave with period `2*pi` at the sample
//! times in `t`, taking the value `+1` over the first half of each period and
//! `-1` over the second half. The optional second argument `duty ∈ [0, 100]`
//! is the duty cycle expressed as a percentage: the output is `+1` over the
//! first `duty/100 * 2*pi` of every period and `-1` over the remainder.

use std::f64::consts::PI;

use runmat_accelerate_api::GpuTensorHandle;
use runmat_builtins::{
    BuiltinErrorDescriptor, SQUARE_ERROR_ARG_COUNT, SQUARE_ERROR_COMPLEX_UNSUPPORTED,
    SQUARE_ERROR_DUTY_INVALID, SQUARE_ERROR_DUTY_RANGE, SQUARE_ERROR_INTERNAL,
    SQUARE_ERROR_INVALID_INPUT, SQUARE_GPU_INPUT_EXTENSION, SQUARE_NONFLOATING_INPUT_EXTENSION,
};
use runmat_macros::runtime_builtin;
use runmat_value::{NumericDType, Value};

use crate::builtins::common::gpu_helpers;
use crate::builtins::common::tensor::tensor_into_value;
use crate::builtins::math::signal::common::{
    admit_real_waveform_sample, admit_resident_waveform_operand, map_real_waveform,
    prepared_real_integer_tensor, waveform_input_tensor, PreparedWaveformControl,
    SignalCooperation, WaveformControlError, WaveformOutputMode, WaveformSampleError,
};
use crate::{build_runtime_error, BuiltinResult, RuntimeError};

const BUILTIN_NAME: &str = "square";
const TWO_PI: f64 = 2.0 * PI;

fn square_error(error: &'static BuiltinErrorDescriptor) -> RuntimeError {
    square_error_with_message(error.message, error)
}

fn square_error_with_detail(
    error: &'static BuiltinErrorDescriptor,
    detail: impl AsRef<str>,
) -> RuntimeError {
    square_error_with_message(format!("{}: {}", error.message, detail.as_ref()), error)
}

fn square_error_with_message(
    message: impl Into<String>,
    error: &'static BuiltinErrorDescriptor,
) -> RuntimeError {
    let mut builder = build_runtime_error(message).with_builtin(BUILTIN_NAME);
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

fn square_error_with_source(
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

/// Element-wise scalar square wave.
///
/// Returns `+1` while the reduced phase is strictly less than
/// `duty/100 * 2π` and `-1` for the remainder of the period. `duty = 0`
/// therefore degenerates to a constant `-1` and `duty = 100` to a constant
/// `+1`, matching MATLAB's documented half-open interval convention.
#[inline]
fn square_scalar(t: f64, duty: f64) -> f64 {
    if !t.is_finite() {
        return f64::NAN;
    }
    if duty == 0.0 {
        return -1.0;
    }
    if duty == 100.0 {
        return 1.0;
    }
    let phi = t.rem_euclid(TWO_PI);
    // Keep the percentage comparison in its non-underflowing scale. A
    // positive subnormal duty still includes phase zero.
    if phi * 100.0 < duty * TWO_PI {
        1.0
    } else {
        -1.0
    }
}

#[runtime_builtin(
    name = "square",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::math::signal::square"
)]
async fn square_builtin_registered(
    runtime: Option<crate::context::RuntimeContext>,
    t: Value,
    varargin: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    square_in_runtime(runtime.as_ref(), t, varargin).await
}

#[cfg(test)]
async fn square_builtin(t: Value, varargin: Vec<Value>) -> BuiltinResult<Value> {
    let varargin = crate::execution::RootedValues::new(varargin)
        .map_err(|error| error.into_runtime_error())?;
    square_in_runtime(None, t, varargin.into()).await
}

async fn square_in_runtime(
    runtime: Option<&crate::context::RuntimeContext>,
    t: Value,
    varargin: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    let mut cooperation = SignalCooperation::new(runtime, BUILTIN_NAME)
        .with_integer_error_descriptor(&SQUARE_ERROR_INTERNAL);
    cooperation.completed(0).await?;
    if crate::builtins::common::validation::value_contains_explicit_gpu(&t)
        || varargin
            .iter()
            .any(crate::builtins::common::validation::value_contains_explicit_gpu)
    {
        crate::compatibility::ensure_builtin_extension_enabled(
            &SQUARE_GPU_INPUT_EXTENSION,
            BUILTIN_NAME,
        )?;
    }
    if varargin.len() <= 1
        && (is_supported_nonfloating_argument(&t)
            || varargin.iter().any(is_supported_nonfloating_argument))
    {
        crate::compatibility::ensure_builtin_extension_enabled(
            &SQUARE_NONFLOATING_INPUT_EXTENSION,
            BUILTIN_NAME,
        )?;
    }
    let mut duty = prepare_duty(varargin.view())?;
    admit_real_waveform_sample(&t).map_err(|error| match error {
        WaveformSampleError::Complex => square_error(&SQUARE_ERROR_COMPLEX_UNSUPPORTED),
        WaveformSampleError::Unsupported => square_error(&SQUARE_ERROR_INVALID_INPUT),
    })?;
    if let Some(control) = &mut duty {
        control
            .admit_host_boundary(&mut cooperation)
            .await
            .map_err(duty_control_error)?;
    }
    if let Some(control) = &duty {
        control
            .admit_resident_metadata(BUILTIN_NAME, &SQUARE_ERROR_INTERNAL)
            .map_err(duty_control_error)?;
    }
    admit_resident_waveform_operand(&t, BUILTIN_NAME, "sample", &SQUARE_ERROR_INTERNAL)?;
    let prepared = cooperation
        .prepare_integer_boundary(&t, &SQUARE_NONFLOATING_INPUT_EXTENSION, "sample-time")
        .await?;
    let prepared_payload = prepared.into_resident_payload();
    let duty = resolve_duty(duty, &mut cooperation).await?;
    match t {
        Value::GpuTensor(handle) => {
            square_gpu(handle, duty, prepared_payload, &mut cooperation).await
        }
        Value::Complex(_, _) | Value::ComplexTensor(_) => {
            Err(square_error(&SQUARE_ERROR_COMPLEX_UNSUPPORTED))
        }
        Value::String(_) | Value::StringArray(_) | Value::CharArray(_) => {
            Err(square_error(&SQUARE_ERROR_INVALID_INPUT))
        }
        other => square_real(other, duty, &mut cooperation).await,
    }
}

fn is_supported_nonfloating_argument(value: &Value) -> bool {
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

fn prepare_duty<'a>(
    varargin: crate::call::FunctionArgumentView<'a>,
) -> BuiltinResult<Option<PreparedWaveformControl<'a>>> {
    match varargin.len() {
        0 => Ok(None),
        1 => {
            let control = PreparedWaveformControl::admit(
                varargin.first().expect("single duty operand was checked"),
                &SQUARE_NONFLOATING_INPUT_EXTENSION,
                BUILTIN_NAME,
                "duty-cycle",
            )
            .map_err(duty_control_error)?;
            if let Some(raw) = control.host_value() {
                validate_duty(raw)?;
            }
            Ok(Some(control))
        }
        _ => Err(square_error_with_detail(
            &SQUARE_ERROR_ARG_COUNT,
            format!("got {}", varargin.len() + 1),
        )),
    }
}

async fn resolve_duty(
    control: Option<PreparedWaveformControl<'_>>,
    cooperation: &mut SignalCooperation,
) -> BuiltinResult<f64> {
    let Some(control) = control else {
        return Ok(50.0);
    };
    validate_duty(
        control
            .resolve(cooperation)
            .await
            .map_err(duty_control_error)?,
    )
}

fn validate_duty(raw: f64) -> BuiltinResult<f64> {
    if !raw.is_finite() || !(0.0..=100.0).contains(&raw) {
        return Err(square_error_with_detail(
            &SQUARE_ERROR_DUTY_RANGE,
            format!("got {raw}"),
        ));
    }
    Ok(raw)
}

fn duty_control_error(error: WaveformControlError) -> RuntimeError {
    match error {
        WaveformControlError::Invalid(detail) => {
            square_error_with_detail(&SQUARE_ERROR_DUTY_INVALID, detail)
        }
        WaveformControlError::Boundary(source) => source,
        WaveformControlError::Provider(source) => {
            square_error_with_source(&SQUARE_ERROR_INTERNAL, "control download failed", source)
        }
    }
}

async fn square_gpu(
    handle: GpuTensorHandle,
    duty: f64,
    prepared_payload: Option<crate::builtins::common::validation::PreparedIntegerPayload>,
    cooperation: &mut SignalCooperation,
) -> BuiltinResult<Value> {
    let tensor = match prepared_real_integer_tensor(prepared_payload)
        .map_err(|detail| square_error_with_detail(&SQUARE_ERROR_INVALID_INPUT, detail))?
    {
        Some(tensor) => tensor,
        None => gpu_helpers::gather_tensor_async(&handle)
            .await
            .map_err(|source| {
                square_error_with_source(&SQUARE_ERROR_INTERNAL, "gpu gather failed", source)
            })?,
    };
    map_real_waveform(
        tensor,
        WaveformOutputMode::PreserveSingle,
        |value| square_scalar(value, duty),
        cooperation,
    )
    .await?
    .map(tensor_into_value)
    .map_err(|error| error.into_runtime_error(BUILTIN_NAME, &SQUARE_ERROR_INTERNAL))
}

async fn square_real(
    value: Value,
    duty: f64,
    cooperation: &mut SignalCooperation,
) -> BuiltinResult<Value> {
    let tensor = waveform_input_tensor(value, BUILTIN_NAME, cooperation)
        .await?
        .map_err(|error| {
            error.into_runtime_error(
                BUILTIN_NAME,
                &SQUARE_ERROR_INVALID_INPUT,
                &SQUARE_ERROR_INTERNAL,
            )
        })?;
    map_real_waveform(
        tensor,
        WaveformOutputMode::PreserveSingle,
        |sample| square_scalar(sample, duty),
        cooperation,
    )
    .await?
    .map(tensor_into_value)
    .map_err(|error| error.into_runtime_error(BUILTIN_NAME, &SQUARE_ERROR_INTERNAL))
}

#[cfg(test)]
mod tests;
