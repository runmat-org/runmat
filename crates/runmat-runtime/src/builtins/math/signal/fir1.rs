//! Focused MATLAB-compatible `fir1` FIR-window design.

use num_complex::Complex;
use runmat_builtins::{
    BuiltinErrorDescriptor, BuiltinExtensionDescriptor, FIR1_ERROR_INTERNAL,
    FIR1_ERROR_INVALID_FREQUENCY, FIR1_ERROR_INVALID_OPTION, FIR1_ERROR_INVALID_ORDER,
    FIR1_ERROR_TOO_MANY_OUTPUTS, FIR1_INTEGER_CUTOFF_EXTENSION, FIR1_INTEGER_ORDER_EXTENSION,
    FIR1_INTEGER_WINDOW_EXTENSION, FIR1_LOGICAL_CUTOFF_EXTENSION, FIR1_LOGICAL_ORDER_EXTENSION,
    FIR1_LOGICAL_WINDOW_EXTENSION, FIR1_SINGLE_CUTOFF_EXTENSION, FIR1_SINGLE_ORDER_EXTENSION,
    FIR1_SINGLE_WINDOW_EXTENSION,
};
use runmat_macros::runtime_builtin;
use runmat_value::{NumericDType, Value};

use crate::builtins::common::spec::{
    BroadcastSemantics, BuiltinFusionSpec, BuiltinGpuSpec, ConstantStrategy, GpuOpKind,
    ReductionNaN, ResidencyPolicy, ShapeRequirements,
};
use crate::builtins::math::signal::common::{
    keyword, parse_nonnegative_integer, real_vector_to_row_value, value_to_complex_vector,
    SignalCooperation, SIGNAL_WORK_CHUNK,
};
use crate::{build_runtime_error, BuiltinResult, RuntimeError};

const BUILTIN_NAME: &str = "fir1";
const EPS: f64 = 1.0e-12;

#[runmat_macros::register_gpu_spec(builtin_path = "crate::builtins::math::signal::fir1")]
pub const GPU_SPEC: BuiltinGpuSpec = BuiltinGpuSpec {
    name: "fir1",
    op_kind: GpuOpKind::Custom("fir-design"),
    supported_precisions: &[],
    broadcast: BroadcastSemantics::None,
    provider_hooks: &[],
    constant_strategy: ConstantStrategy::InlineLiteral,
    residency: ResidencyPolicy::GatherImmediately,
    nan_mode: ReductionNaN::Include,
    two_pass_threshold: None,
    workgroup_size: None,
    accepts_nan_mode: false,
    notes: "The current implementation gathers resident numeric arguments and returns host double coefficients; restoring documented GPU output residency remains a tracked compatibility gap.",
};

#[runmat_macros::register_fusion_spec(builtin_path = "crate::builtins::math::signal::fir1")]
pub const FUSION_SPEC: BuiltinFusionSpec = BuiltinFusionSpec {
    name: "fir1",
    shape: ShapeRequirements::Any,
    constant_strategy: ConstantStrategy::InlineLiteral,
    elementwise: None,
    reduction: None,
    emits_nan: false,
    notes: "fir1 materialises coefficient vectors and is not fused.",
};

fn fir1_error(error: &'static BuiltinErrorDescriptor) -> RuntimeError {
    fir1_error_with_message(error.message, error)
}

fn fir1_error_with_detail(
    error: &'static BuiltinErrorDescriptor,
    detail: impl AsRef<str>,
) -> RuntimeError {
    fir1_error_with_message(format!("{}: {}", error.message, detail.as_ref()), error)
}

fn fir1_error_with_source(
    error: &'static BuiltinErrorDescriptor,
    source: RuntimeError,
) -> RuntimeError {
    let mut builder = build_runtime_error(format!("{}: {}", error.message, source.message()))
        .with_builtin(BUILTIN_NAME)
        .with_source(source)
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never);
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

fn fir1_error_with_message(
    message: impl Into<String>,
    error: &'static BuiltinErrorDescriptor,
) -> RuntimeError {
    let mut builder = build_runtime_error(message).with_builtin(BUILTIN_NAME);
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

#[runtime_builtin(
    name = "fir1",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::math::signal::fir1"
)]
async fn fir1_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    n: Value,
    wn: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    evaluate_in_runtime(runtime.as_ref(), n, wn, rest.view()).await
}

pub async fn evaluate(n: Value, wn: Value, rest: &[Value]) -> BuiltinResult<Value> {
    evaluate_in_runtime(
        None,
        n,
        wn,
        crate::call::FunctionArgumentView::from_slice(rest),
    )
    .await
}

async fn evaluate_in_runtime(
    runtime: Option<&crate::context::RuntimeContext>,
    n: Value,
    wn: Value,
    rest: crate::call::FunctionArgumentView<'_>,
) -> BuiltinResult<Value> {
    let mut cooperation = SignalCooperation::new(runtime, BUILTIN_NAME);
    evaluate_with_cooperation(n, wn, rest, &mut cooperation).await
}

async fn evaluate_with_cooperation(
    n: Value,
    wn: Value,
    rest: crate::call::FunctionArgumentView<'_>,
    cooperation: &mut SignalCooperation,
) -> BuiltinResult<Value> {
    cooperation.completed(0).await?;
    if crate::output_count::current_output_count().is_some_and(|count| count > 1) {
        return Err(fir1_error(&FIR1_ERROR_TOO_MANY_OUTPUTS));
    }
    ensure_input_extensions(&n, &wn, rest)?;
    let n = gather_signal_value(n).await?;
    let requested_order = parse_nonnegative_integer(BUILTIN_NAME, "order", &n)
        .map_err(|err| fir1_error_with_source(&FIR1_ERROR_INVALID_ORDER, err))?;
    let cutoff = parse_cutoff(wn).await?;
    let mut options = Fir1Options::default_for_cutoff(&cutoff);
    let mut window: Option<Value> = None;

    for arg in rest {
        if let Some(word) = keyword(arg).map_err(|source| {
            let mut error = fir1_error(&FIR1_ERROR_INVALID_OPTION);
            error.source = Some(Box::new(source));
            error
        })? {
            match word.as_str() {
                "low" | "lowpass" => options.kind = FilterKind::Lowpass,
                "high" | "highpass" => options.kind = FilterKind::Highpass,
                "bandpass" | "pass" => options.kind = FilterKind::Bandpass,
                "stop" | "bandstop" | "bandreject" => options.kind = FilterKind::Bandstop,
                "scale" => options.scale = true,
                "noscale" => options.scale = false,
                _ => {
                    return Err(fir1_error_with_detail(
                        &FIR1_ERROR_INVALID_OPTION,
                        format!("unknown option '{word}'"),
                    ));
                }
            }
        } else {
            if window.is_some() {
                return Err(fir1_error_with_detail(
                    &FIR1_ERROR_INVALID_OPTION,
                    "multiple window vectors supplied",
                ));
            }
            window = Some(arg.clone());
        }
    }

    validate_kind_cutoff(options.kind, &cutoff)?;
    let order = adjusted_order(requested_order, options.kind)
        .ok_or_else(|| fir1_error(&FIR1_ERROR_INVALID_ORDER))?;
    let tap_count = order
        .checked_add(1)
        .ok_or_else(|| fir1_error(&FIR1_ERROR_INVALID_ORDER))?;
    let window = if let Some(window) = window {
        parse_window(window, tap_count).await?
    } else {
        hamming_window(tap_count, cooperation).await?
    };
    let mut coeffs = ideal_impulse_response(order, &cutoff, options.kind, cooperation).await?;
    for (idx, (coeff, win)) in coeffs.iter_mut().zip(window.iter()).enumerate() {
        *coeff *= *win;
        if (idx + 1) % SIGNAL_WORK_CHUNK as usize == 0 {
            cooperation.completed(SIGNAL_WORK_CHUNK).await?;
        }
    }
    cooperation
        .completed((tap_count % SIGNAL_WORK_CHUNK as usize) as u64)
        .await?;
    if options.scale {
        scale_coefficients(&mut coeffs, &cutoff, options.kind, cooperation).await?;
    }
    real_vector_to_row_value(coeffs)
        .map_err(|err| fir1_error_with_source(&FIR1_ERROR_INTERNAL, err))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FilterKind {
    Lowpass,
    Highpass,
    Bandpass,
    Bandstop,
}

#[derive(Clone, Copy)]
struct Fir1Options {
    kind: FilterKind,
    scale: bool,
}

impl Fir1Options {
    fn default_for_cutoff(cutoff: &[f64]) -> Self {
        Self {
            kind: if cutoff.len() == 1 {
                FilterKind::Lowpass
            } else {
                FilterKind::Bandpass
            },
            scale: true,
        }
    }
}

async fn parse_cutoff(value: Value) -> BuiltinResult<Vec<f64>> {
    let value = gather_signal_value(value).await?;
    ensure_exact_integer_boundary(&value, "Wn", &FIR1_ERROR_INVALID_FREQUENCY)?;
    let input = value_to_complex_vector(BUILTIN_NAME, "Wn", value)
        .await
        .map_err(|err| fir1_error_with_source(&FIR1_ERROR_INVALID_FREQUENCY, err))?;
    if input.data.is_empty() || input.data.len() > 2 || input.data.iter().any(|z| z.im.abs() > EPS)
    {
        return Err(fir1_error(&FIR1_ERROR_INVALID_FREQUENCY));
    }
    let cutoff = input.data.iter().map(|z| z.re).collect::<Vec<_>>();
    if cutoff
        .iter()
        .any(|value| !value.is_finite() || *value <= 0.0 || *value >= 1.0)
        || (cutoff.len() == 2 && cutoff[0] >= cutoff[1])
    {
        return Err(fir1_error(&FIR1_ERROR_INVALID_FREQUENCY));
    }
    Ok(cutoff)
}

async fn parse_window(value: Value, expected_len: usize) -> BuiltinResult<Vec<f64>> {
    let value = gather_signal_value(value).await?;
    ensure_exact_integer_boundary(&value, "window", &FIR1_ERROR_INVALID_OPTION)?;
    let input = value_to_complex_vector(BUILTIN_NAME, "window", value)
        .await
        .map_err(|err| fir1_error_with_source(&FIR1_ERROR_INVALID_OPTION, err))?;
    if input.data.len() != expected_len || input.data.iter().any(|z| z.im.abs() > EPS) {
        return Err(fir1_error_with_detail(
            &FIR1_ERROR_INVALID_OPTION,
            format!("window must be a real vector of length {expected_len}"),
        ));
    }
    Ok(input.data.iter().map(|z| z.re).collect())
}

fn is_typed_integer_value(value: &Value) -> bool {
    matches!(value, Value::Int(_))
        || matches!(value, Value::Tensor(tensor) if tensor.integer_storage().is_some())
        || matches!(value, Value::GpuTensor(handle) if runmat_accelerate_api::handle_integer_type(handle).is_some())
}

fn is_logical_value(value: &Value) -> bool {
    matches!(value, Value::Bool(_) | Value::LogicalArray(_))
        || matches!(value, Value::GpuTensor(handle) if runmat_accelerate_api::handle_is_logical(handle))
}

fn is_single_value(value: &Value) -> bool {
    matches!(value, Value::Tensor(tensor) if tensor.numeric_dtype() == NumericDType::F32)
        || matches!(value, Value::GpuTensor(handle)
            if runmat_accelerate_api::handle_integer_type(handle).is_none()
                && !runmat_accelerate_api::handle_is_logical(handle)
                && runmat_accelerate_api::handle_precision(handle)
                    == Some(runmat_accelerate_api::ProviderPrecision::F32))
}

fn ensure_role_extensions(
    value: &Value,
    integer: &'static BuiltinExtensionDescriptor,
    logical: &'static BuiltinExtensionDescriptor,
    single: &'static BuiltinExtensionDescriptor,
) -> BuiltinResult<()> {
    if is_typed_integer_value(value) {
        crate::compatibility::ensure_builtin_extension_enabled(integer, BUILTIN_NAME)?;
    }
    if is_logical_value(value) {
        crate::compatibility::ensure_builtin_extension_enabled(logical, BUILTIN_NAME)?;
    }
    if is_single_value(value) {
        crate::compatibility::ensure_builtin_extension_enabled(single, BUILTIN_NAME)?;
    }
    Ok(())
}

fn ensure_input_extensions(
    n: &Value,
    wn: &Value,
    rest: crate::call::FunctionArgumentView<'_>,
) -> BuiltinResult<()> {
    ensure_role_extensions(
        n,
        &FIR1_INTEGER_ORDER_EXTENSION,
        &FIR1_LOGICAL_ORDER_EXTENSION,
        &FIR1_SINGLE_ORDER_EXTENSION,
    )?;
    ensure_role_extensions(
        wn,
        &FIR1_INTEGER_CUTOFF_EXTENSION,
        &FIR1_LOGICAL_CUTOFF_EXTENSION,
        &FIR1_SINGLE_CUTOFF_EXTENSION,
    )?;
    for value in rest.iter() {
        if keyword(value)
            .map_err(|source| {
                let mut error = fir1_error(&FIR1_ERROR_INVALID_OPTION);
                error.source = Some(Box::new(source));
                error
            })?
            .is_some()
        {
            continue;
        }
        ensure_role_extensions(
            value,
            &FIR1_INTEGER_WINDOW_EXTENSION,
            &FIR1_LOGICAL_WINDOW_EXTENSION,
            &FIR1_SINGLE_WINDOW_EXTENSION,
        )?;
    }
    Ok(())
}

async fn gather_signal_value(value: Value) -> BuiltinResult<Value> {
    if matches!(value, Value::GpuTensor(_)) {
        crate::builtins::common::gpu_helpers::gather_value_async(&value)
            .await
            .map_err(|err| fir1_error_with_source(&FIR1_ERROR_INTERNAL, err))
    } else {
        Ok(value)
    }
}

fn ensure_exact_integer_boundary(
    value: &Value,
    role: &str,
    error: &'static BuiltinErrorDescriptor,
) -> BuiltinResult<()> {
    let exact = crate::builtins::common::validation::integer_is_exact_f64;
    let representable = match value {
        Value::Int(value) => exact(value),
        Value::Tensor(tensor) => tensor
            .integer_storage()
            .is_none_or(|storage| storage.exact_values().iter().all(exact)),
        _ => true,
    };
    if representable {
        Ok(())
    } else {
        Err(fir1_error_with_detail(
            error,
            format!("integer {role} values must be exactly representable as double"),
        ))
    }
}

fn validate_kind_cutoff(kind: FilterKind, cutoff: &[f64]) -> BuiltinResult<()> {
    match (kind, cutoff.len()) {
        (FilterKind::Lowpass | FilterKind::Highpass, 1)
        | (FilterKind::Bandpass | FilterKind::Bandstop, 2) => Ok(()),
        _ => Err(fir1_error_with_detail(
            &FIR1_ERROR_INVALID_OPTION,
            "filter type is incompatible with Wn shape",
        )),
    }
}

fn adjusted_order(order: usize, kind: FilterKind) -> Option<usize> {
    match kind {
        FilterKind::Highpass | FilterKind::Bandstop if order % 2 == 1 => order.checked_add(1),
        _ => Some(order),
    }
}

async fn hamming_window(
    len: usize,
    cooperation: &mut SignalCooperation,
) -> BuiltinResult<Vec<f64>> {
    let mut window = Vec::new();
    window
        .try_reserve_exact(len)
        .map_err(|cause| fir1_error_with_detail(&FIR1_ERROR_INTERNAL, cause.to_string()))?;
    for idx in 0..len {
        let value = if len == 1 {
            1.0
        } else {
            let phase = 2.0 * std::f64::consts::PI * idx as f64 / (len - 1) as f64;
            0.54 - 0.46 * phase.cos()
        };
        window.push(value);
        if (idx + 1) % SIGNAL_WORK_CHUNK as usize == 0 {
            cooperation.completed(SIGNAL_WORK_CHUNK).await?;
        }
    }
    cooperation
        .completed((len % SIGNAL_WORK_CHUNK as usize) as u64)
        .await?;
    Ok(window)
}

async fn ideal_impulse_response(
    order: usize,
    cutoff: &[f64],
    kind: FilterKind,
    cooperation: &mut SignalCooperation,
) -> BuiltinResult<Vec<f64>> {
    let center = order as f64 / 2.0;
    let len = order + 1;
    let mut impulse = Vec::new();
    impulse
        .try_reserve_exact(len)
        .map_err(|cause| fir1_error_with_detail(&FIR1_ERROR_INTERNAL, cause.to_string()))?;
    for idx in 0..len {
        let m = idx as f64 - center;
        impulse.push(match kind {
            FilterKind::Lowpass => lowpass_sample(cutoff[0], m),
            FilterKind::Highpass => delta(m) - lowpass_sample(cutoff[0], m),
            FilterKind::Bandpass => lowpass_sample(cutoff[1], m) - lowpass_sample(cutoff[0], m),
            FilterKind::Bandstop => {
                delta(m) - (lowpass_sample(cutoff[1], m) - lowpass_sample(cutoff[0], m))
            }
        });
        if (idx + 1) % SIGNAL_WORK_CHUNK as usize == 0 {
            cooperation.completed(SIGNAL_WORK_CHUNK).await?;
        }
    }
    cooperation
        .completed((len % SIGNAL_WORK_CHUNK as usize) as u64)
        .await?;
    Ok(impulse)
}

fn lowpass_sample(cutoff: f64, m: f64) -> f64 {
    cutoff * sinc(cutoff * m)
}

fn sinc(x: f64) -> f64 {
    if x.abs() <= EPS {
        1.0
    } else {
        let pix = std::f64::consts::PI * x;
        pix.sin() / pix
    }
}

fn delta(m: f64) -> f64 {
    if m.abs() <= EPS {
        1.0
    } else {
        0.0
    }
}

async fn scale_coefficients(
    coeffs: &mut [f64],
    cutoff: &[f64],
    kind: FilterKind,
    cooperation: &mut SignalCooperation,
) -> BuiltinResult<()> {
    let omega = match kind {
        FilterKind::Lowpass | FilterKind::Bandstop => 0.0,
        FilterKind::Highpass => std::f64::consts::PI,
        FilterKind::Bandpass => std::f64::consts::PI * (cutoff[0] + cutoff[1]) / 2.0,
    };
    let mut response = Complex::new(0.0, 0.0);
    for (idx, coeff) in coeffs.iter().enumerate() {
        let phase = -omega * idx as f64;
        response += Complex::new(phase.cos(), phase.sin()) * *coeff;
        if (idx + 1) % SIGNAL_WORK_CHUNK as usize == 0 {
            cooperation.completed(SIGNAL_WORK_CHUNK).await?;
        }
    }
    cooperation
        .completed((coeffs.len() % SIGNAL_WORK_CHUNK as usize) as u64)
        .await?;
    let response = response.norm();
    if response <= EPS || !response.is_finite() {
        return Err(fir1_error_with_detail(
            &FIR1_ERROR_INVALID_OPTION,
            "cannot scale filter with near-zero passband response",
        ));
    }
    for (idx, coeff) in coeffs.iter_mut().enumerate() {
        *coeff /= response;
        if (idx + 1) % SIGNAL_WORK_CHUNK as usize == 0 {
            cooperation.completed(SIGNAL_WORK_CHUNK).await?;
        }
    }
    cooperation
        .completed((coeffs.len() % SIGNAL_WORK_CHUNK as usize) as u64)
        .await?;
    Ok(())
}

#[cfg(test)]
fn frequency_response(coeffs: &[f64], omega: f64) -> Complex<f64> {
    coeffs
        .iter()
        .enumerate()
        .fold(Complex::new(0.0, 0.0), |acc, (idx, coeff)| {
            let phase = -omega * idx as f64;
            acc + Complex::new(phase.cos(), phase.sin()) * *coeff
        })
}

#[cfg(test)]
mod tests;
