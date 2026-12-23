//! MATLAB-compatible `sawtooth` builtin for RunMat.
//!
//! `y = sawtooth(t)` evaluates a sawtooth waveform with period `2*pi` at the
//! sample times in `t`. The optional second argument `xmax ∈ [0, 1]` controls
//! the position of the peak inside each period: `xmax = 1` (default) produces
//! a rising sawtooth, `xmax = 0` produces a falling sawtooth, and any value
//! in between (e.g. `xmax = 0.5` for a triangle wave) interpolates between
//! the two via a piecewise-linear ramp.

use std::f64::consts::PI;

use runmat_accelerate_api::GpuTensorHandle;
use runmat_builtins::{
    BuiltinErrorDescriptor, SAWTOOTH_ERROR_ARG_COUNT, SAWTOOTH_ERROR_COMPLEX_UNSUPPORTED,
    SAWTOOTH_ERROR_INTERNAL, SAWTOOTH_ERROR_INVALID_INPUT, SAWTOOTH_ERROR_XMAX_INVALID,
    SAWTOOTH_ERROR_XMAX_RANGE, SAWTOOTH_GPU_INPUT_EXTENSION, SAWTOOTH_NONDOUBLE_INPUT_EXTENSION,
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

const BUILTIN_NAME: &str = "sawtooth";
const TWO_PI: f64 = 2.0 * PI;

fn sawtooth_error(error: &'static BuiltinErrorDescriptor) -> RuntimeError {
    sawtooth_error_with_message(error.message, error)
}

fn sawtooth_error_with_detail(
    error: &'static BuiltinErrorDescriptor,
    detail: impl AsRef<str>,
) -> RuntimeError {
    sawtooth_error_with_message(format!("{}: {}", error.message, detail.as_ref()), error)
}

fn sawtooth_error_with_message(
    message: impl Into<String>,
    error: &'static BuiltinErrorDescriptor,
) -> RuntimeError {
    let mut builder = build_runtime_error(message).with_builtin(BUILTIN_NAME);
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

fn sawtooth_error_with_source(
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

/// Element-wise scalar sawtooth.
///
/// `width = xmax * 2π` is the peak position within the period. For phase
/// values in `[0, width)` the output rises linearly from `-1` to `+1`. For
/// phase values in `[width, 2π)` the output falls linearly from `+1` back to
/// `-1`. The boundary cases `xmax == 0` (pure falling) and `xmax == 1` (pure
/// rising) reduce naturally because `phi ∈ [0, 2π)` never reaches the open
/// upper bound of the rising branch.
#[inline]
fn sawtooth_scalar(t: f64, xmax: f64) -> f64 {
    if !t.is_finite() {
        return f64::NAN;
    }
    let phi = t.rem_euclid(TWO_PI);
    let width = xmax * TWO_PI;
    if width <= 0.0 {
        1.0 - phi / PI
    } else if phi < width {
        -1.0 + 2.0 * phi / width
    } else {
        let falling_width = TWO_PI - width;
        if falling_width <= 0.0 {
            -1.0 + 2.0 * phi / width
        } else {
            1.0 - 2.0 * (phi - width) / falling_width
        }
    }
}

#[runtime_builtin(
    name = "sawtooth",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::math::signal::sawtooth"
)]
async fn sawtooth_builtin_registered(
    runtime: Option<crate::context::RuntimeContext>,
    t: Value,
    varargin: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    sawtooth_in_runtime(runtime.as_ref(), t, varargin).await
}

#[cfg(test)]
async fn sawtooth_builtin(t: Value, varargin: Vec<Value>) -> BuiltinResult<Value> {
    let varargin = crate::execution::RootedValues::new(varargin)
        .map_err(|error| error.into_runtime_error())?;
    sawtooth_in_runtime(None, t, varargin.into()).await
}

async fn sawtooth_in_runtime(
    runtime: Option<&crate::context::RuntimeContext>,
    t: Value,
    varargin: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    let mut cooperation = SignalCooperation::new(runtime, BUILTIN_NAME)
        .with_integer_error_descriptor(&SAWTOOTH_ERROR_INTERNAL);
    cooperation.completed(0).await?;
    if crate::builtins::common::validation::value_contains_explicit_gpu(&t)
        || varargin
            .iter()
            .any(crate::builtins::common::validation::value_contains_explicit_gpu)
    {
        crate::compatibility::ensure_builtin_extension_enabled(
            &SAWTOOTH_GPU_INPUT_EXTENSION,
            BUILTIN_NAME,
        )?;
    }
    if varargin.len() <= 1
        && (is_supported_nondouble_argument(&t)
            || varargin.iter().any(is_supported_nondouble_argument))
    {
        crate::compatibility::ensure_builtin_extension_enabled(
            &SAWTOOTH_NONDOUBLE_INPUT_EXTENSION,
            BUILTIN_NAME,
        )?;
    }
    let mut xmax = prepare_xmax(varargin.view())?;
    admit_real_waveform_sample(&t).map_err(|error| match error {
        WaveformSampleError::Complex => sawtooth_error(&SAWTOOTH_ERROR_COMPLEX_UNSUPPORTED),
        WaveformSampleError::Unsupported => sawtooth_error(&SAWTOOTH_ERROR_INVALID_INPUT),
    })?;
    if let Some(control) = &mut xmax {
        control
            .admit_host_boundary(&mut cooperation)
            .await
            .map_err(xmax_control_error)?;
    }
    if let Some(control) = &xmax {
        control
            .admit_resident_metadata(BUILTIN_NAME, &SAWTOOTH_ERROR_INTERNAL)
            .map_err(xmax_control_error)?;
    }
    admit_resident_waveform_operand(&t, BUILTIN_NAME, "sample", &SAWTOOTH_ERROR_INTERNAL)?;
    let prepared = cooperation
        .prepare_integer_boundary(&t, &SAWTOOTH_NONDOUBLE_INPUT_EXTENSION, "t")
        .await?;
    let prepared_payload = prepared.into_resident_payload();
    let xmax = resolve_xmax(xmax, &mut cooperation).await?;
    match t {
        Value::GpuTensor(handle) => {
            sawtooth_gpu(handle, xmax, prepared_payload, &mut cooperation).await
        }
        Value::Complex(_, _) | Value::ComplexTensor(_) => {
            Err(sawtooth_error(&SAWTOOTH_ERROR_COMPLEX_UNSUPPORTED))
        }
        Value::String(_) | Value::StringArray(_) | Value::CharArray(_) => {
            Err(sawtooth_error(&SAWTOOTH_ERROR_INVALID_INPUT))
        }
        other => sawtooth_real(other, xmax, &mut cooperation).await,
    }
}

fn is_supported_nondouble_argument(value: &Value) -> bool {
    match value {
        Value::Int(_) | Value::Bool(_) | Value::LogicalArray(_) => true,
        Value::Tensor(tensor) => tensor.numeric_dtype() != NumericDType::F64,
        Value::GpuTensor(handle) => {
            runmat_accelerate_api::handle_is_logical(handle)
                || runmat_accelerate_api::handle_integer_type(handle).is_some()
                || runmat_accelerate_api::handle_precision(handle)
                    == Some(runmat_accelerate_api::ProviderPrecision::F32)
        }
        _ => false,
    }
}

fn prepare_xmax<'a>(
    varargin: crate::call::FunctionArgumentView<'a>,
) -> BuiltinResult<Option<PreparedWaveformControl<'a>>> {
    match varargin.len() {
        0 => Ok(None),
        1 => {
            let control = PreparedWaveformControl::admit(
                varargin.first().expect("single xmax operand was checked"),
                &SAWTOOTH_NONDOUBLE_INPUT_EXTENSION,
                BUILTIN_NAME,
                "xmax",
            )
            .map_err(xmax_control_error)?;
            if let Some(raw) = control.host_value() {
                validate_xmax(raw)?;
            }
            Ok(Some(control))
        }
        _ => Err(sawtooth_error_with_detail(
            &SAWTOOTH_ERROR_ARG_COUNT,
            format!("got {}", varargin.len() + 1),
        )),
    }
}

async fn resolve_xmax(
    control: Option<PreparedWaveformControl<'_>>,
    cooperation: &mut SignalCooperation,
) -> BuiltinResult<f64> {
    let Some(control) = control else {
        return Ok(1.0);
    };
    validate_xmax(
        control
            .resolve(cooperation)
            .await
            .map_err(xmax_control_error)?,
    )
}

fn validate_xmax(raw: f64) -> BuiltinResult<f64> {
    if !raw.is_finite() || !(0.0..=1.0).contains(&raw) {
        return Err(sawtooth_error_with_detail(
            &SAWTOOTH_ERROR_XMAX_RANGE,
            format!("got {raw}"),
        ));
    }
    Ok(raw)
}

fn xmax_control_error(error: WaveformControlError) -> RuntimeError {
    match error {
        WaveformControlError::Invalid(detail) => {
            sawtooth_error_with_detail(&SAWTOOTH_ERROR_XMAX_INVALID, detail)
        }
        WaveformControlError::Boundary(source) => source,
        WaveformControlError::Provider(source) => {
            sawtooth_error_with_source(&SAWTOOTH_ERROR_INTERNAL, "control download failed", source)
        }
    }
}

async fn sawtooth_gpu(
    handle: GpuTensorHandle,
    xmax: f64,
    prepared_payload: Option<crate::builtins::common::validation::PreparedIntegerPayload>,
    cooperation: &mut SignalCooperation,
) -> BuiltinResult<Value> {
    let tensor = match prepared_real_integer_tensor(prepared_payload)
        .map_err(|detail| sawtooth_error_with_detail(&SAWTOOTH_ERROR_INVALID_INPUT, detail))?
    {
        Some(tensor) => tensor,
        None => gpu_helpers::gather_tensor_async(&handle)
            .await
            .map_err(|source| {
                sawtooth_error_with_source(&SAWTOOTH_ERROR_INTERNAL, "gpu gather failed", source)
            })?,
    };
    map_real_waveform(
        tensor,
        WaveformOutputMode::Double,
        |value| sawtooth_scalar(value, xmax),
        cooperation,
    )
    .await?
    .map(tensor_into_value)
    .map_err(|error| error.into_runtime_error(BUILTIN_NAME, &SAWTOOTH_ERROR_INTERNAL))
}

async fn sawtooth_real(
    value: Value,
    xmax: f64,
    cooperation: &mut SignalCooperation,
) -> BuiltinResult<Value> {
    let tensor = waveform_input_tensor(value, BUILTIN_NAME, cooperation)
        .await?
        .map_err(|error| {
            error.into_runtime_error(
                BUILTIN_NAME,
                &SAWTOOTH_ERROR_INVALID_INPUT,
                &SAWTOOTH_ERROR_INTERNAL,
            )
        })?;
    map_real_waveform(
        tensor,
        WaveformOutputMode::Double,
        |sample| sawtooth_scalar(sample, xmax),
        cooperation,
    )
    .await?
    .map(tensor_into_value)
    .map_err(|error| error.into_runtime_error(BUILTIN_NAME, &SAWTOOTH_ERROR_INTERNAL))
}

#[cfg(test)]
mod tests;
