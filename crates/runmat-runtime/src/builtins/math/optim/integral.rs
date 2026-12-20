//! `integral` numerical integration over real finite and improper domains.

#[cfg(test)]
use runmat_builtins::{
    BuiltinCompletionPolicy, BuiltinDescriptor, BuiltinOutputMode, BuiltinParamArity,
    BuiltinParamDescriptor, BuiltinParamType, BuiltinSignatureDescriptor, INTEGRAL_DESCRIPTOR,
};
use runmat_builtins::{
    BuiltinErrorDescriptor, IntegralOptionName, INTEGRAL_ERROR_INVALID_ARGUMENT,
    INTEGRAL_ERROR_INVALID_INPUT, INTEGRAL_ERROR_TOO_MANY_OUTPUTS,
    INTEGRAL_INTEGER_BOUND_EXTENSION, INTEGRAL_INTEGER_OPTION_EXTENSION,
    INTEGRAL_LOGICAL_BOUND_EXTENSION, INTEGRAL_LOGICAL_NUMERIC_OPTION_EXTENSION,
    INTEGRAL_RENAMED_TOLERANCE_EXTENSION,
};
use runmat_macros::runtime_builtin;
use runmat_value::{LogicalArray, Tensor, Value};

use crate::builtins::common::spec::{
    BroadcastSemantics, BuiltinFusionSpec, BuiltinGpuSpec, ConstantStrategy, GpuOpKind,
    ReductionNaN, ResidencyPolicy, ShapeRequirements,
};
use crate::builtins::common::tensor;
use crate::builtins::math::optim::quadrature::{
    QuadratureArithmeticError, QuadratureCooperation, QuadratureIdentity,
};
use crate::{build_runtime_error, BuiltinResult, RuntimeError};

mod contour;
mod options;
mod path;
mod waypoints;

use options::IntegralOptions;

const NAME: &str = "integral";
const DEFAULT_MAX_FUN_EVALS: usize = 10_000;
// The open rule is iterative. Let representable interior geometry and the
// independent callback/interval budgets, rather than an arbitrary recursion
// depth, determine when further refinement is impossible.
const MAX_DEPTH: usize = usize::MAX;

fn integral_error_with_detail(
    error: &'static BuiltinErrorDescriptor,
    detail: impl AsRef<str>,
) -> RuntimeError {
    let detail = detail.as_ref();
    let message = if detail.starts_with("integral:") {
        detail.to_string()
    } else {
        format!("{}: {detail}", error.message)
    };
    let mut builder = build_runtime_error(message).with_builtin(NAME);
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

fn integral_map_error(
    err: RuntimeError,
    fallback: &'static BuiltinErrorDescriptor,
) -> RuntimeError {
    if err.identifier().is_some() {
        err
    } else {
        let mut mapped = integral_error_with_detail(fallback, err.message());
        mapped.span = err.span;
        mapped.context = err.context.clone();
        mapped.context.builtin = Some(NAME.to_string());
        mapped.gpu_gather_retry = err.gpu_gather_retry;
        mapped.source = Some(Box::new(err));
        mapped
    }
}

fn quadrature_arithmetic_error(error: QuadratureArithmeticError) -> RuntimeError {
    match error {
        QuadratureArithmeticError::Resource(source) => {
            build_runtime_error("integral: could not reserve array-valued quadrature workspace")
                .with_identifier("RunMat:Internal")
                .with_builtin(NAME)
                .with_source(source)
                .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
                .build()
        }
        QuadratureArithmeticError::InconsistentComponents => integral_error_with_detail(
            &INTEGRAL_ERROR_INVALID_INPUT,
            "array-valued callback changed its output size",
        ),
        QuadratureArithmeticError::Execution(source) => *source,
    }
}

#[runmat_macros::register_gpu_spec(builtin_path = "crate::builtins::math::optim::integral")]
pub const GPU_SPEC: BuiltinGpuSpec = BuiltinGpuSpec {
    name: "integral",
    op_kind: GpuOpKind::Custom("adaptive-quadrature"),
    supported_precisions: &[],
    broadcast: BroadcastSemantics::None,
    provider_hooks: &[],
    constant_strategy: ConstantStrategy::InlineLiteral,
    residency: ResidencyPolicy::GatherImmediately,
    nan_mode: ReductionNaN::Include,
    two_pass_threshold: None,
    workgroup_size: None,
    accepts_nan_mode: false,
    notes: "Host adaptive quadrature solver. Callback computations may use GPU-aware builtins, but the adaptive integration loop runs on the CPU.",
};

#[runmat_macros::register_fusion_spec(builtin_path = "crate::builtins::math::optim::integral")]
pub const FUSION_SPEC: BuiltinFusionSpec = BuiltinFusionSpec {
    name: "integral",
    shape: ShapeRequirements::Any,
    constant_strategy: ConstantStrategy::InlineLiteral,
    elementwise: None,
    reduction: None,
    emits_nan: false,
    notes: "Adaptive integration repeatedly invokes user code and terminates fusion planning.",
};

#[runtime_builtin(
    name = "integral",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::math::optim::integral"
)]
async fn integral_builtin_registered(
    runtime: Option<crate::context::RuntimeContext>,
    function: Value,
    a: Value,
    b: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    integral_in_runtime(runtime.as_ref(), function, a, b, rest).await
}

#[cfg(test)]
async fn integral_builtin(
    function: Value,
    a: Value,
    b: Value,
    rest: Vec<Value>,
) -> BuiltinResult<Value> {
    integral_in_runtime(
        None,
        function,
        a,
        b,
        crate::builtins::common::test_support::builtin_arguments(rest),
    )
    .await
}

async fn integral_in_runtime(
    runtime: Option<&crate::context::RuntimeContext>,
    function: Value,
    a: Value,
    b: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    let mut cooperation = QuadratureCooperation::new(QuadratureIdentity::Integral, runtime);
    integral_with_cooperation(function, a, b, rest, &mut cooperation).await
}

async fn integral_with_cooperation(
    function: Value,
    a: Value,
    b: Value,
    rest: crate::call::BuiltinArguments,
    cooperation: &mut QuadratureCooperation,
) -> BuiltinResult<Value> {
    cooperation.completed(0).await?;
    if matches!(crate::output_count::current_output_count(), Some(count) if count > 1) {
        return Err(integral_error_with_detail(
            &INTEGRAL_ERROR_TOO_MANY_OUTPUTS,
            "integral: too many output arguments; maximum is 1",
        ));
    }
    preflight_integral_bound_extensions(&a, &b)?;
    let admitted_options = admit_option_headers(rest.view())?;
    preflight_integral_option_extensions(&admitted_options)?;
    crate::call::admission::admit_feval_target(&function)?;
    for (label, value) in [("lower bound", &a), ("upper bound", &b)] {
        preflight_integral_bound(label, value)?;
    }
    let waypoint_receipts = IntegralOptions::preflight_host(&admitted_options, cooperation).await?;
    let complex_path = contour::has_complex_class(&a)
        || contour::has_complex_class(&b)
        || admitted_options
            .iter()
            .rev()
            .find(|(name, _)| *name == IntegralOptionName::Waypoints)
            .is_some_and(|(_, value)| contour::has_complex_class(value));
    let prepared_path = if complex_path {
        None
    } else {
        path::preflight_host_path(&a, &b, &admitted_options, &waypoint_receipts, cooperation)
            .await?
    };
    authenticate_integral_residents(&a, &b, &admitted_options)?;
    let options = IntegralOptions::parse(&admitted_options, waypoint_receipts, cooperation)
        .await
        .map_err(|err| integral_map_error(err, &INTEGRAL_ERROR_INVALID_ARGUMENT))?;
    if complex_path {
        let lower = contour::scalar_bound("lower bound", &a).await?;
        let upper = contour::scalar_bound("upper bound", &b).await?;
        let segments =
            contour::ordered_segments(lower, upper, &options.waypoints, cooperation).await?;
        let result = contour::integrate_contour(
            &function,
            &options,
            &segments,
            1.0,
            false,
            lower,
            cooperation,
        )
        .await?;
        cooperation.completed(0).await?;
        return Ok(result);
    }
    let a = scalar_bound("lower bound", a)
        .await
        .map_err(|err| integral_map_error(err, &INTEGRAL_ERROR_INVALID_INPUT))?;
    let b = scalar_bound("upper bound", b)
        .await
        .map_err(|err| integral_map_error(err, &INTEGRAL_ERROR_INVALID_INPUT))?;
    let segments = match prepared_path {
        Some(segments) => segments,
        None => path::real_segments(a, b, &options.waypoints, cooperation).await?,
    };
    if options
        .max_interval_count
        .is_some_and(|limit| segments.len() > limit.get())
    {
        return Err(integral_error_with_detail(
            &INTEGRAL_ERROR_INVALID_INPUT,
            "exceeded MaxIntervalCount adaptive subintervals",
        ));
    }
    // The numerical rule owns its minimum callback count and checks it before
    // any callback effect. Do not mirror a fixed batch-size policy here.
    let sign = if b < a { -1.0 } else { 1.0 };
    let result = contour::integrate_contour(
        &function,
        &options,
        &segments,
        sign,
        true,
        num_complex::Complex::new(a, 0.0),
        cooperation,
    )
    .await?;
    cooperation.completed(0).await?;
    Ok(result)
}

fn preflight_integral_bound_extensions(a: &Value, b: &Value) -> BuiltinResult<()> {
    use crate::builtins::common::validation::{
        value_has_logical_class, value_has_native_integer_class,
    };
    for bound in [a, b] {
        if value_has_native_integer_class(bound) {
            crate::compatibility::ensure_builtin_extension_enabled(
                &INTEGRAL_INTEGER_BOUND_EXTENSION,
                NAME,
            )?;
        }
        if value_has_logical_class(bound) {
            crate::compatibility::ensure_builtin_extension_enabled(
                &INTEGRAL_LOGICAL_BOUND_EXTENSION,
                NAME,
            )?;
        }
    }
    Ok(())
}

fn preflight_integral_option_extensions(
    options: &[(IntegralOptionName, &Value)],
) -> BuiltinResult<()> {
    use crate::builtins::common::validation::{
        value_has_logical_class, value_has_native_integer_class,
    };
    for &(name, value) in options {
        if value_has_native_integer_class(value) {
            crate::compatibility::ensure_builtin_extension_enabled(
                &INTEGRAL_INTEGER_OPTION_EXTENSION,
                NAME,
            )?;
        }
        if name.is_numeric() && value_has_logical_class(value) {
            crate::compatibility::ensure_builtin_extension_enabled(
                &INTEGRAL_LOGICAL_NUMERIC_OPTION_EXTENSION,
                NAME,
            )?;
        }
    }
    Ok(())
}

fn preflight_integral_bound(label: &str, value: &Value) -> BuiltinResult<()> {
    if let Value::GpuTensor(handle) = value {
        use runmat_accelerate_api::{handle_storage, GpuTensorStorage};
        let scalar = handle
            .shape()
            .iter()
            .try_fold(1_usize, |count, axis| count.checked_mul(*axis))
            == Some(1);
        if !scalar
            || !matches!(
                handle_storage(handle),
                GpuTensorStorage::Real | GpuTensorStorage::ComplexInterleaved
            )
        {
            return Err(integral_error_with_detail(
                &INTEGRAL_ERROR_INVALID_INPUT,
                format!("{label} must be a real scalar"),
            ));
        }
        return Ok(());
    }
    if contour::has_complex_class(value) {
        contour::scalar_bound_host(label, value).map(|_| ())
    } else {
        scalar_bound_host(label, value).map(|_| ())
    }
}

fn authenticate_integral_residents(
    a: &Value,
    b: &Value,
    options: &[(IntegralOptionName, &Value)],
) -> BuiltinResult<()> {
    for (label, value) in [("lower bound", a), ("upper bound", b)].into_iter().chain(
        options
            .iter()
            .map(|(name, value)| (name.display_name(), *value)),
    ) {
        let Value::GpuTensor(handle) = value else {
            continue;
        };
        handle
            .allocation_lease()
            .validate_live()
            .map_err(|source| {
                build_runtime_error(format!("integral: {label} has an invalid resident lease"))
                    .with_builtin(NAME)
                    .with_source(source)
                    .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
                    .build()
            })?;
    }
    Ok(())
}

fn admit_option_headers(
    rest: crate::call::FunctionArgumentView<'_>,
) -> BuiltinResult<Vec<(IntegralOptionName, &Value)>> {
    if let Some(Value::Struct(fields)) = rest.first().filter(|_| rest.len() == 1) {
        let mut admitted = Vec::new();
        admitted
            .try_reserve_exact(fields.fields.len())
            .map_err(|source| {
                integral_error_with_detail(&INTEGRAL_ERROR_INVALID_ARGUMENT, source.to_string())
            })?;
        for (name, value) in &fields.fields {
            admitted.push((decode_option_name(name)?, value));
        }
        return Ok(admitted);
    }
    if !rest.len().is_multiple_of(2) {
        return Err(integral_error_with_detail(
            &INTEGRAL_ERROR_INVALID_ARGUMENT,
            "expected option name/value pairs",
        ));
    }
    let mut admitted = Vec::new();
    admitted
        .try_reserve_exact(rest.len() / 2)
        .map_err(|source| {
            integral_error_with_detail(&INTEGRAL_ERROR_INVALID_ARGUMENT, source.to_string())
        })?;
    for index in (0..rest.len()).step_by(2) {
        let name = rest.get(index).expect("bounded integral option name");
        let value = rest.get(index + 1).expect("bounded integral option value");
        admitted.push((option_name(name)?, value));
    }
    Ok(admitted)
}

fn option_name(value: &Value) -> BuiltinResult<IntegralOptionName> {
    let text = match value {
        Value::String(runmat_value::StringElement::Text(s)) => s.as_str(),
        Value::StringArray(sa) if sa.data().len() == 1 => {
            sa.data()[0].as_str().ok_or_else(|| {
                integral_error_with_detail(
                    &INTEGRAL_ERROR_INVALID_ARGUMENT,
                    "option names must be nonmissing text",
                )
            })?
        }
        Value::CharArray(chars) if chars.rows == 1 => {
            return decode_option_name(
                &runmat_value::decode_utf16_code_units(chars.data()).map_err(|source| {
                    let mut error = integral_error_with_detail(
                        &INTEGRAL_ERROR_INVALID_ARGUMENT,
                        source.to_string(),
                    );
                    error.source = Some(Box::new(source));
                    error
                })?,
            );
        }
        other => Err(integral_error_with_detail(
            &INTEGRAL_ERROR_INVALID_ARGUMENT,
            format!(
                "option names must be strings, got {__vt_other}",
                __vt_other = crate::value_text!(other)
            ),
        ))?,
    };
    decode_option_name(text)
}

fn decode_option_name(text: &str) -> BuiltinResult<IntegralOptionName> {
    let identity = IntegralOptionName::parse(text).ok_or_else(|| {
        integral_error_with_detail(
            &INTEGRAL_ERROR_INVALID_ARGUMENT,
            format!("unsupported option {text}"),
        )
    })?;
    if identity.is_versioned_tolerance_alias() {
        crate::compatibility::ensure_builtin_feature_enabled(
            &INTEGRAL_RENAMED_TOLERANCE_EXTENSION,
            NAME,
        )?;
    }
    Ok(identity)
}

async fn scalar_bound(label: &str, value: Value) -> BuiltinResult<f64> {
    let value = crate::dispatcher::gather_if_needed_async(&value).await?;
    scalar_bound_host(label, &value)
}

fn scalar_bound_host(label: &str, value: &Value) -> BuiltinResult<f64> {
    if !crate::builtins::common::validation::native_integer_value_is_exact_f64(value) {
        return Err(integral_error_with_detail(
            &INTEGRAL_ERROR_INVALID_INPUT,
            format!("{label} must be exactly representable as double"),
        ));
    }
    let parsed = match value {
        Value::Num(n) => *n,
        Value::Int(i) => i.to_f64(),
        Value::Bool(b) => {
            if *b {
                1.0
            } else {
                0.0
            }
        }
        Value::Tensor(tensor) if tensor::is_scalar_tensor(tensor) => scalar_tensor_value(tensor)
            .ok_or_else(|| {
                integral_error_with_detail(
                    &INTEGRAL_ERROR_INVALID_INPUT,
                    format!("{label} must be a real scalar"),
                )
            })?,
        Value::LogicalArray(LogicalArray { data, .. }) if data.len() == 1 => {
            if data[0] != 0 {
                1.0
            } else {
                0.0
            }
        }
        other => {
            return Err(integral_error_with_detail(
                &INTEGRAL_ERROR_INVALID_INPUT,
                format!(
                    "{label} must be a real scalar, got {__vt_other}",
                    __vt_other = crate::value_text!(other)
                ),
            ));
        }
    };
    if !parsed.is_nan() {
        Ok(parsed)
    } else {
        Err(integral_error_with_detail(
            &INTEGRAL_ERROR_INVALID_INPUT,
            format!("{label} must not be NaN"),
        ))
    }
}

fn scalar_tensor_value(tensor: &Tensor) -> Option<f64> {
    tensor::is_scalar_tensor(tensor).then(|| tensor::tensor_value_f64(tensor, 0))
}

#[cfg(test)]
mod tests;
