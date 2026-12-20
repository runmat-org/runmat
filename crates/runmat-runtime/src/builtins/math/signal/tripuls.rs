//! MATLAB-compatible `tripuls` builtin for triangular pulse samples.

use runmat_accelerate_api::GpuTensorHandle;
use runmat_builtins::{
    BuiltinErrorDescriptor, TRIPULS_ERROR_ARG_COUNT, TRIPULS_ERROR_INTERNAL,
    TRIPULS_ERROR_INVALID_INPUT, TRIPULS_ERROR_SKEW_INVALID, TRIPULS_ERROR_WIDTH_INVALID,
    TRIPULS_GPU_INPUT_EXTENSION, TRIPULS_INTEGER_CONTROL_EXTENSION, TRIPULS_INTEGER_DATA_EXTENSION,
};
use runmat_macros::runtime_builtin;
#[cfg(test)]
use runmat_value::Tensor;
use runmat_value::Value;

use crate::builtins::common::gpu_helpers;
use crate::builtins::common::tensor::tensor_into_value;
use crate::builtins::math::signal::common::{
    admit_real_waveform_sample, admit_resident_waveform_operand, map_real_waveform,
    prepared_real_integer_tensor, waveform_input_tensor, PreparedWaveformControl,
    SignalCooperation, WaveformControlError, WaveformOutputMode,
};
use crate::{build_runtime_error, BuiltinResult, RuntimeError};

const BUILTIN_NAME: &str = "tripuls";

fn tripuls_error(error: &'static BuiltinErrorDescriptor) -> RuntimeError {
    tripuls_error_with_message(error.message, error)
}

fn tripuls_error_with_detail(
    error: &'static BuiltinErrorDescriptor,
    detail: impl AsRef<str>,
) -> RuntimeError {
    tripuls_error_with_message(format!("{}: {}", error.message, detail.as_ref()), error)
}

fn tripuls_error_with_message(
    message: impl Into<String>,
    error: &'static BuiltinErrorDescriptor,
) -> RuntimeError {
    let mut builder = build_runtime_error(message).with_builtin(BUILTIN_NAME);
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

fn tripuls_error_with_source(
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

pub(crate) fn tripuls_scalar(t: f64, width: f64, skew: f64) -> f64 {
    if t.is_nan() {
        return f64::NAN;
    }
    let left = -width / 2.0;
    let right = width / 2.0;
    if t < left || t > right {
        return 0.0;
    }
    let peak = skew * width / 2.0;
    if t == peak {
        return 1.0;
    }
    if t < peak {
        let span = peak - left;
        if span <= 0.0 {
            1.0
        } else {
            (t - left) / span
        }
    } else {
        let span = right - peak;
        if span <= 0.0 {
            1.0
        } else {
            (right - t) / span
        }
    }
}

pub(crate) fn validate_width(width: f64) -> Result<f64, String> {
    if !width.is_finite() || width <= 0.0 {
        Err(format!("got {width}"))
    } else {
        Ok(width)
    }
}

pub(crate) fn validate_skew(skew: f64) -> Result<f64, String> {
    if !skew.is_finite() || !(-1.0..=1.0).contains(&skew) {
        Err(format!("got {skew}"))
    } else {
        Ok(skew)
    }
}

#[runtime_builtin(
    name = "tripuls",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::math::signal::tripuls"
)]
async fn tripuls_builtin_registered(
    runtime: Option<crate::context::RuntimeContext>,
    t: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    tripuls_in_runtime(runtime.as_ref(), t, rest).await
}

#[cfg(test)]
async fn tripuls_builtin(t: Value, rest: Vec<Value>) -> BuiltinResult<Value> {
    let rest =
        crate::execution::RootedValues::new(rest).map_err(|error| error.into_runtime_error())?;
    tripuls_in_runtime(None, t, rest.into()).await
}

async fn tripuls_in_runtime(
    runtime: Option<&crate::context::RuntimeContext>,
    t: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    let mut cooperation = SignalCooperation::new(runtime, BUILTIN_NAME)
        .with_integer_error_descriptor(&TRIPULS_ERROR_INTERNAL);
    cooperation.completed(0).await?;
    if crate::builtins::common::validation::value_contains_explicit_gpu(&t)
        || rest
            .iter()
            .any(crate::builtins::common::validation::value_contains_explicit_gpu)
    {
        crate::compatibility::ensure_builtin_extension_enabled(
            &TRIPULS_GPU_INPUT_EXTENSION,
            BUILTIN_NAME,
        )?;
    }
    if crate::builtins::common::validation::value_has_native_integer_class(&t) {
        crate::compatibility::ensure_builtin_extension_enabled(
            &TRIPULS_INTEGER_DATA_EXTENSION,
            BUILTIN_NAME,
        )?;
    }
    let mut controls = prepare_options(rest.view())?;
    admit_real_waveform_sample(&t).map_err(|_| tripuls_error(&TRIPULS_ERROR_INVALID_INPUT))?;
    if let Some(width) = &mut controls.0 {
        width
            .admit_host_boundary(&mut cooperation)
            .await
            .map_err(|error| control_error(error, &TRIPULS_ERROR_WIDTH_INVALID))?;
    }
    if let Some(skew) = &mut controls.1 {
        skew.admit_host_boundary(&mut cooperation)
            .await
            .map_err(|error| control_error(error, &TRIPULS_ERROR_SKEW_INVALID))?;
    }
    if let Some(width) = &controls.0 {
        width
            .admit_resident_metadata(BUILTIN_NAME, &TRIPULS_ERROR_INTERNAL)
            .map_err(|error| control_error(error, &TRIPULS_ERROR_WIDTH_INVALID))?;
    }
    if let Some(skew) = &controls.1 {
        skew.admit_resident_metadata(BUILTIN_NAME, &TRIPULS_ERROR_INTERNAL)
            .map_err(|error| control_error(error, &TRIPULS_ERROR_SKEW_INVALID))?;
    }
    admit_resident_waveform_operand(&t, BUILTIN_NAME, "sample", &TRIPULS_ERROR_INTERNAL)?;
    let resident_inputs: Vec<_> = std::iter::once(&t)
        .chain(rest.iter())
        .filter_map(|value| match value {
            Value::GpuTensor(handle) => Some(handle.clone()),
            _ => None,
        })
        .collect();
    gpu_helpers::select_resident_output_source(resident_inputs.iter().cloned(), BUILTIN_NAME)?;
    let prepared = cooperation
        .prepare_integer_boundary(&t, &TRIPULS_INTEGER_DATA_EXTENSION, "sample times")
        .await?;
    let prepared_payload = prepared.into_resident_payload();
    let (width, skew) = resolve_options(controls, &mut cooperation).await?;
    match t {
        Value::GpuTensor(handle) => {
            tripuls_gpu(
                handle,
                width,
                skew,
                prepared_payload,
                &resident_inputs,
                &mut cooperation,
            )
            .await
        }
        Value::Complex(_, _) | Value::ComplexTensor(_) => {
            Err(tripuls_error(&TRIPULS_ERROR_INVALID_INPUT))
        }
        Value::String(_) | Value::StringArray(_) | Value::CharArray(_) => {
            Err(tripuls_error(&TRIPULS_ERROR_INVALID_INPUT))
        }
        other => tripuls_real(other, width, skew, &mut cooperation).await,
    }
}

type TripulsControls<'a> = (
    Option<PreparedWaveformControl<'a>>,
    Option<PreparedWaveformControl<'a>>,
);

fn prepare_options<'a>(
    rest: crate::call::FunctionArgumentView<'a>,
) -> BuiltinResult<TripulsControls<'a>> {
    if rest.len() > 2 {
        return Err(tripuls_error_with_detail(
            &TRIPULS_ERROR_ARG_COUNT,
            format!("got {}", rest.len() + 1),
        ));
    }
    let width = match rest.first() {
        Some(value) => {
            let control = PreparedWaveformControl::admit(
                value,
                &TRIPULS_INTEGER_CONTROL_EXTENSION,
                BUILTIN_NAME,
                "width or skew",
            )
            .map_err(|error| control_error(error, &TRIPULS_ERROR_WIDTH_INVALID))?;
            if let Some(raw) = control.host_value() {
                validate_width(raw)
                    .map_err(|err| tripuls_error_with_detail(&TRIPULS_ERROR_WIDTH_INVALID, err))?;
            }
            Some(control)
        }
        None => None,
    };
    let skew = match rest.get(1) {
        Some(value) => {
            let control = PreparedWaveformControl::admit(
                value,
                &TRIPULS_INTEGER_CONTROL_EXTENSION,
                BUILTIN_NAME,
                "width or skew",
            )
            .map_err(|error| control_error(error, &TRIPULS_ERROR_SKEW_INVALID))?;
            if let Some(raw) = control.host_value() {
                validate_skew(raw)
                    .map_err(|err| tripuls_error_with_detail(&TRIPULS_ERROR_SKEW_INVALID, err))?;
            }
            Some(control)
        }
        None => None,
    };
    Ok((width, skew))
}

async fn resolve_options(
    controls: TripulsControls<'_>,
    cooperation: &mut SignalCooperation,
) -> BuiltinResult<(f64, f64)> {
    let width = match controls.0 {
        Some(control) => {
            let raw = control
                .resolve(cooperation)
                .await
                .map_err(|error| control_error(error, &TRIPULS_ERROR_WIDTH_INVALID))?;
            validate_width(raw)
                .map_err(|err| tripuls_error_with_detail(&TRIPULS_ERROR_WIDTH_INVALID, err))?
        }
        None => 1.0,
    };
    let skew = match controls.1 {
        Some(control) => {
            let raw = control
                .resolve(cooperation)
                .await
                .map_err(|error| control_error(error, &TRIPULS_ERROR_SKEW_INVALID))?;
            validate_skew(raw)
                .map_err(|err| tripuls_error_with_detail(&TRIPULS_ERROR_SKEW_INVALID, err))?
        }
        None => 0.0,
    };
    Ok((width, skew))
}

fn control_error(
    error: WaveformControlError,
    invalid: &'static BuiltinErrorDescriptor,
) -> RuntimeError {
    match error {
        WaveformControlError::Invalid(detail) => tripuls_error_with_detail(invalid, detail),
        WaveformControlError::Boundary(source) => source,
        WaveformControlError::Provider(source) => {
            tripuls_error_with_source(&TRIPULS_ERROR_INTERNAL, "control download failed", source)
        }
    }
}

async fn tripuls_gpu(
    handle: GpuTensorHandle,
    width: f64,
    skew: f64,
    prepared_payload: Option<crate::builtins::common::validation::PreparedIntegerPayload>,
    resident_inputs: &[GpuTensorHandle],
    cooperation: &mut SignalCooperation,
) -> BuiltinResult<Value> {
    let tensor = match prepared_real_integer_tensor(prepared_payload)
        .map_err(|detail| tripuls_error_with_detail(&TRIPULS_ERROR_INVALID_INPUT, detail))?
    {
        Some(tensor) => tensor,
        None => gpu_helpers::gather_tensor_async(&handle)
            .await
            .map_err(|source| {
                tripuls_error_with_source(&TRIPULS_ERROR_INTERNAL, "gpu gather failed", source)
            })?,
    };
    let result = map_real_waveform(
        tensor,
        WaveformOutputMode::PreserveSingle,
        |value| tripuls_scalar(value, width, skew),
        cooperation,
    )
    .await?
    .map_err(|error| error.into_runtime_error(BUILTIN_NAME, &TRIPULS_ERROR_INTERNAL))?;
    let protected: Vec<_> = resident_inputs.iter().collect();
    let restored = gpu_helpers::restore_class_preserving_value_protecting(
        &handle,
        Value::Tensor(result),
        BUILTIN_NAME,
        &protected,
    )?;
    if resident_inputs
        .iter()
        .any(runmat_accelerate_api::handle_is_explicit)
        && !matches!(restored, Value::GpuTensor(_))
    {
        return Err(tripuls_error_with_detail(
            &TRIPULS_ERROR_INTERNAL,
            "provider cannot preserve explicit gpuArray output residency",
        ));
    }
    Ok(restored)
}

async fn tripuls_real(
    value: Value,
    width: f64,
    skew: f64,
    cooperation: &mut SignalCooperation,
) -> BuiltinResult<Value> {
    let tensor = waveform_input_tensor(value, BUILTIN_NAME, cooperation)
        .await?
        .map_err(|error| {
            error.into_runtime_error(
                BUILTIN_NAME,
                &TRIPULS_ERROR_INVALID_INPUT,
                &TRIPULS_ERROR_INTERNAL,
            )
        })?;
    map_real_waveform(
        tensor,
        WaveformOutputMode::PreserveSingle,
        |sample| tripuls_scalar(sample, width, skew),
        cooperation,
    )
    .await?
    .map(tensor_into_value)
    .map_err(|error| error.into_runtime_error(BUILTIN_NAME, &TRIPULS_ERROR_INTERNAL))
}

#[cfg(test)]
mod tests;
