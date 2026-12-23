//! Focused MATLAB-compatible `freqz` digital filter response.

use num_complex::Complex;
use runmat_builtins::{
    BuiltinErrorDescriptor, BuiltinExtensionDescriptor, FREQZ_ERROR_ARG_COUNT,
    FREQZ_ERROR_INTERNAL, FREQZ_ERROR_INVALID_COEFFICIENTS, FREQZ_ERROR_INVALID_FS,
    FREQZ_ERROR_INVALID_N, FREQZ_INTEGER_COEFFICIENT_EXTENSION, FREQZ_INTEGER_FS_EXTENSION,
    FREQZ_INTEGER_N_EXTENSION, FREQZ_LOGICAL_COEFFICIENT_EXTENSION, FREQZ_LOGICAL_FS_EXTENSION,
    FREQZ_LOGICAL_N_EXTENSION, FREQZ_RESIDENT_INPUT_EXTENSION, FREQZ_SINGLE_FS_EXTENSION,
    FREQZ_SINGLE_N_EXTENSION,
};
use runmat_macros::runtime_builtin;
use runmat_value::{ComplexStorage, ComplexTensor, NumericDType, Tensor, Value};

use crate::builtins::common::spec::{
    BroadcastSemantics, BuiltinFusionSpec, BuiltinGpuSpec, ConstantStrategy, GpuOpKind,
    ReductionNaN, ResidencyPolicy, ShapeRequirements,
};
use crate::builtins::math::signal::common::{
    parse_nonnegative_integer, parse_scalar_f64, value_to_complex_vector, SignalCooperation,
    SIGNAL_WORK_CHUNK,
};
use crate::{build_runtime_error, BuiltinResult, RuntimeError};

#[cfg(feature = "plot-core")]
use runmat_builtins::FREQZ_ERROR_PLOT;

const BUILTIN_NAME: &str = "freqz";

#[cfg(feature = "plot-core")]
mod presentation;

#[runmat_macros::register_gpu_spec(builtin_path = "crate::builtins::math::signal::freqz")]
pub const GPU_SPEC: BuiltinGpuSpec = BuiltinGpuSpec {
    name: "freqz",
    op_kind: GpuOpKind::Custom("frequency-response"),
    supported_precisions: &[],
    broadcast: BroadcastSemantics::None,
    provider_hooks: &[],
    constant_strategy: ConstantStrategy::InlineLiteral,
    residency: ResidencyPolicy::GatherImmediately,
    nan_mode: ReductionNaN::Include,
    two_pass_threshold: None,
    workgroup_size: None,
    accepts_nan_mode: false,
    notes: "Interactive resident inputs are a RunMat-only extension; after compatibility preflight they gather through the owning provider and produce host outputs.",
};

#[runmat_macros::register_fusion_spec(builtin_path = "crate::builtins::math::signal::freqz")]
pub const FUSION_SPEC: BuiltinFusionSpec = BuiltinFusionSpec {
    name: "freqz",
    shape: ShapeRequirements::Any,
    constant_strategy: ConstantStrategy::InlineLiteral,
    elementwise: None,
    reduction: None,
    emits_nan: false,
    notes: "freqz materialises response vectors and is not fused.",
};

fn freqz_error(error: &'static BuiltinErrorDescriptor) -> RuntimeError {
    freqz_error_with_message(error.message, error)
}

fn freqz_error_with_detail(
    error: &'static BuiltinErrorDescriptor,
    detail: impl AsRef<str>,
) -> RuntimeError {
    freqz_error_with_message(format!("{}: {}", error.message, detail.as_ref()), error)
}

fn freqz_error_with_source(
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

fn freqz_error_with_message(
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
    name = "freqz",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::math::signal::freqz"
)]
async fn freqz_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    b: Value,
    a: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    evaluate_in_runtime(runtime.as_ref(), b, a, rest.view()).await
}

pub async fn evaluate(b: Value, a: Value, rest: &[Value]) -> BuiltinResult<Value> {
    evaluate_in_runtime(
        None,
        b,
        a,
        crate::call::FunctionArgumentView::from_slice(rest),
    )
    .await
}

async fn evaluate_in_runtime(
    runtime: Option<&crate::context::RuntimeContext>,
    b: Value,
    a: Value,
    rest: crate::call::FunctionArgumentView<'_>,
) -> BuiltinResult<Value> {
    let mut cooperation = SignalCooperation::new(runtime, BUILTIN_NAME);
    evaluate_with_cooperation(b, a, rest, &mut cooperation).await
}

async fn evaluate_with_cooperation(
    b: Value,
    a: Value,
    rest: crate::call::FunctionArgumentView<'_>,
    cooperation: &mut SignalCooperation,
) -> BuiltinResult<Value> {
    cooperation.completed(0).await?;
    if rest.len() > 2 {
        return Err(freqz_error(&FREQZ_ERROR_ARG_COUNT));
    }
    let plot_requested = crate::output_count::no_outputs_requested();
    #[cfg(not(feature = "plot-core"))]
    if plot_requested {
        return Err(crate::plotting_hooks::unavailable_presentation());
    }
    ensure_input_extensions(&b, &a, rest)?;
    let single_response = is_single_value(&b) || is_single_value(&a);
    let b = gather_freqz_value(b).await?;
    let a = gather_freqz_value(a).await?;
    let rest = gather_freqz_values(rest).await?;
    crate::builtins::common::validation::reject_typed_complex_integer(&b, BUILTIN_NAME)?;
    crate::builtins::common::validation::reject_typed_complex_integer(&a, BUILTIN_NAME)?;
    for value in &rest {
        crate::builtins::common::validation::reject_typed_complex_integer(value, BUILTIN_NAME)?;
    }
    ensure_exact_integer_boundary(&b, "numerator", &FREQZ_ERROR_INVALID_COEFFICIENTS)?;
    ensure_exact_integer_boundary(&a, "denominator", &FREQZ_ERROR_INVALID_COEFFICIENTS)?;
    let b = value_to_complex_vector(BUILTIN_NAME, "numerator", b)
        .await
        .map_err(|err| freqz_error_with_source(&FREQZ_ERROR_INVALID_COEFFICIENTS, err))?
        .data;
    let a = value_to_complex_vector(BUILTIN_NAME, "denominator", a)
        .await
        .map_err(|err| freqz_error_with_source(&FREQZ_ERROR_INVALID_COEFFICIENTS, err))?
        .data;
    if b.is_empty() || a.is_empty() {
        return Err(freqz_error_with_detail(
            &FREQZ_ERROR_INVALID_COEFFICIENTS,
            "coefficient vectors cannot be empty",
        ));
    }
    let n = if let Some(value) = rest.first() {
        if is_empty_value(value) {
            512
        } else {
            let parsed = parse_nonnegative_integer(BUILTIN_NAME, "n", value)
                .map_err(|err| freqz_error_with_source(&FREQZ_ERROR_INVALID_N, err))?;
            if parsed < 2 {
                return Err(freqz_error(&FREQZ_ERROR_INVALID_N));
            }
            parsed
        }
    } else {
        512
    };
    let fs = if let Some(value) = rest.get(1) {
        ensure_exact_integer_boundary(value, "fs", &FREQZ_ERROR_INVALID_FS)?;
        let fs = parse_scalar_f64(BUILTIN_NAME, "fs", value)
            .map_err(|err| freqz_error_with_source(&FREQZ_ERROR_INVALID_FS, err))?;
        if fs <= 0.0 {
            return Err(freqz_error(&FREQZ_ERROR_INVALID_FS));
        }
        Some(fs)
    } else {
        None
    };

    let eval = evaluate_response(&b, &a, n, fs, single_response, cooperation).await?;
    #[cfg(feature = "plot-core")]
    if plot_requested {
        presentation::plot_response(&eval, fs.is_some())?;
        return Ok(Value::output_list(Vec::new()));
    }
    #[cfg(not(feature = "plot-core"))]
    let _ = plot_requested;
    if let Some(out_count) = crate::output_count::current_output_count() {
        if out_count == 1 {
            return Ok(Value::output_list(vec![eval.h_value()?]));
        }
        return Ok(crate::output_count::output_list_with_padding(
            out_count,
            vec![eval.h_value()?, eval.w_value()?],
        ));
    }
    eval.h_value()
}

struct FreqzEvaluation {
    h: Vec<Complex<f64>>,
    w: Vec<f64>,
    single_response: bool,
}

impl FreqzEvaluation {
    fn h_value(&self) -> BuiltinResult<Value> {
        let storage = if self.single_response {
            ComplexStorage::F32(self.h.iter().map(|z| (z.re as f32, z.im as f32)).collect())
        } else {
            ComplexStorage::F64(self.h.iter().map(|z| (z.re, z.im)).collect())
        };
        ComplexTensor::from_complex_storage(storage, vec![self.h.len(), 1])
            .map(Value::ComplexTensor)
            .map_err(|e| freqz_error_with_detail(&FREQZ_ERROR_INTERNAL, e))
    }

    fn w_value(&self) -> BuiltinResult<Value> {
        Tensor::new(self.w.clone(), vec![self.w.len(), 1])
            .map(Value::Tensor)
            .map_err(|e| freqz_error_with_detail(&FREQZ_ERROR_INTERNAL, e))
    }
}

async fn evaluate_response(
    b: &[Complex<f64>],
    a: &[Complex<f64>],
    n: usize,
    fs: Option<f64>,
    single_response: bool,
    cooperation: &mut SignalCooperation,
) -> BuiltinResult<FreqzEvaluation> {
    let mut h = Vec::new();
    h.try_reserve_exact(n)
        .map_err(|cause| freqz_error_with_detail(&FREQZ_ERROR_INTERNAL, cause.to_string()))?;
    let mut w = Vec::new();
    w.try_reserve_exact(n)
        .map_err(|cause| freqz_error_with_detail(&FREQZ_ERROR_INTERNAL, cause.to_string()))?;
    for idx in 0..n {
        let omega = std::f64::consts::PI * idx as f64 / n as f64;
        let point = Complex::new(omega.cos(), -omega.sin());
        let numerator = polynomial_in_z_inverse(b, point, cooperation).await?;
        let denominator = polynomial_in_z_inverse(a, point, cooperation).await?;
        h.push(numerator / denominator);
        w.push(match fs {
            Some(fs) => fs * idx as f64 / (2.0 * n as f64),
            None => omega,
        });
        if (idx + 1) % SIGNAL_WORK_CHUNK as usize == 0 {
            cooperation.completed(SIGNAL_WORK_CHUNK).await?;
        }
    }
    cooperation
        .completed((n % SIGNAL_WORK_CHUNK as usize) as u64)
        .await?;
    Ok(FreqzEvaluation {
        h,
        w,
        single_response,
    })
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
        || matches!(value, Value::ComplexTensor(tensor) if tensor.numeric_dtype() == NumericDType::F32)
        || matches!(value, Value::GpuTensor(handle)
            if runmat_accelerate_api::handle_integer_type(handle).is_none()
                && !runmat_accelerate_api::handle_is_logical(handle)
                && runmat_accelerate_api::handle_precision(handle)
                    == Some(runmat_accelerate_api::ProviderPrecision::F32))
}

fn ensure_extension_if(
    condition: bool,
    extension: &'static BuiltinExtensionDescriptor,
) -> BuiltinResult<()> {
    if condition {
        crate::compatibility::ensure_builtin_extension_enabled(extension, BUILTIN_NAME)?;
    }
    Ok(())
}

fn ensure_input_extensions(
    b: &Value,
    a: &Value,
    rest: crate::call::FunctionArgumentView<'_>,
) -> BuiltinResult<()> {
    for coefficient in [b, a] {
        ensure_extension_if(
            is_typed_integer_value(coefficient),
            &FREQZ_INTEGER_COEFFICIENT_EXTENSION,
        )?;
        ensure_extension_if(
            is_logical_value(coefficient),
            &FREQZ_LOGICAL_COEFFICIENT_EXTENSION,
        )?;
    }
    if let Some(n) = rest.first().filter(|value| !is_empty_value(value)) {
        ensure_extension_if(is_typed_integer_value(n), &FREQZ_INTEGER_N_EXTENSION)?;
        ensure_extension_if(is_logical_value(n), &FREQZ_LOGICAL_N_EXTENSION)?;
        ensure_extension_if(is_single_value(n), &FREQZ_SINGLE_N_EXTENSION)?;
    }
    if let Some(fs) = rest.get(1) {
        ensure_extension_if(is_typed_integer_value(fs), &FREQZ_INTEGER_FS_EXTENSION)?;
        ensure_extension_if(is_logical_value(fs), &FREQZ_LOGICAL_FS_EXTENSION)?;
        ensure_extension_if(is_single_value(fs), &FREQZ_SINGLE_FS_EXTENSION)?;
    }
    ensure_extension_if(
        std::iter::once(b)
            .chain(std::iter::once(a))
            .chain(rest.iter())
            .any(|value| matches!(value, Value::GpuTensor(_))),
        &FREQZ_RESIDENT_INPUT_EXTENSION,
    )
}

async fn gather_freqz_value(value: Value) -> BuiltinResult<Value> {
    if matches!(value, Value::GpuTensor(_)) {
        crate::builtins::common::gpu_helpers::gather_value_async(&value)
            .await
            .map_err(|err| freqz_error_with_source(&FREQZ_ERROR_INTERNAL, err))
    } else {
        Ok(value)
    }
}

async fn gather_freqz_values(
    values: crate::call::FunctionArgumentView<'_>,
) -> BuiltinResult<Vec<Value>> {
    let mut gathered = Vec::with_capacity(values.len());
    for value in values {
        gathered.push(gather_freqz_value(value.clone()).await?);
    }
    Ok(gathered)
}

fn is_empty_value(value: &Value) -> bool {
    matches!(value, Value::Tensor(tensor) if tensor.is_empty())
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
        Err(freqz_error_with_detail(
            error,
            format!("integer {role} values must be exactly representable as double"),
        ))
    }
}

async fn polynomial_in_z_inverse(
    coeffs: &[Complex<f64>],
    point: Complex<f64>,
    cooperation: &mut SignalCooperation,
) -> BuiltinResult<Complex<f64>> {
    let mut acc = Complex::new(0.0, 0.0);
    let mut power = Complex::new(1.0, 0.0);
    for (idx, coeff) in coeffs.iter().enumerate() {
        acc += *coeff * power;
        power *= point;
        if (idx + 1) % SIGNAL_WORK_CHUNK as usize == 0 {
            cooperation.completed(SIGNAL_WORK_CHUNK).await?;
        }
    }
    cooperation
        .completed((coeffs.len() % SIGNAL_WORK_CHUNK as usize) as u64)
        .await?;
    Ok(acc)
}

#[cfg(test)]
mod tests;
