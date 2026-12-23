//! MATLAB-compatible `interp1` builtin for dense real numeric data.

use runmat_accelerate_api::{
    GpuTensorHandle, GpuTensorStorage, HostTensorView, ProviderInterp1Extrapolation,
    ProviderInterp1Method, ProviderInterp1Request,
};
#[cfg(test)]
use runmat_builtins::INTERP1_DESCRIPTOR;
use runmat_builtins::{
    BuiltinErrorDescriptor, INTERP1_ERROR_INTERNAL, INTERP1_ERROR_INVALID_ARGUMENT,
    INTERP1_ERROR_INVALID_INPUT, INTERP1_INTEGER_EXTRAPOLATION_EXTENSION,
    INTERP1_INTEGER_QUERY_EXTENSION, INTERP1_INTEGER_SAMPLE_EXTENSION,
    INTERP1_LOGICAL_INPUT_EXTENSION,
};
use runmat_macros::runtime_builtin;
use runmat_value::Value;

use crate::builtins::common::spec::{
    BroadcastSemantics, BuiltinFusionSpec, BuiltinGpuSpec, ConstantStrategy, GpuOpKind,
    ProviderHook, ReductionNaN, ResidencyPolicy, ScalarType, ShapeRequirements,
};

use super::pp::{
    build_makima_pp, build_pchip_pp, build_spline_pp, evaluate_linear_or_nearest, evaluate_pp,
    implicit_series_from_values, interp1_series_from_plan, is_spline_execution_failure,
    is_vector_shape, parse_extrapolation, parse_method, prepare_interp1_samples, query_points,
    Extrapolation, Interp1SamplePlan, InterpMethod, PpOutputLayout,
};
use crate::builtins::common::{gpu_helpers, tensor};
use crate::{build_runtime_error, RuntimeError};

const NAME: &str = "interp1";

fn interp1_error_with_message(
    message: impl Into<String>,
    error: &'static BuiltinErrorDescriptor,
) -> RuntimeError {
    let mut builder = build_runtime_error(message).with_builtin(NAME);
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

fn interp1_invalid_argument(detail: impl AsRef<str>) -> RuntimeError {
    interp1_error_with_message(
        format!(
            "{}: {}",
            INTERP1_ERROR_INVALID_ARGUMENT.message,
            detail.as_ref()
        ),
        &INTERP1_ERROR_INVALID_ARGUMENT,
    )
}

fn interp1_map_error(err: RuntimeError, fallback: &'static BuiltinErrorDescriptor) -> RuntimeError {
    if err.identifier().is_some() {
        err
    } else {
        interp1_error_with_message(err.message().to_string(), fallback)
    }
}

#[runmat_macros::register_gpu_spec(builtin_path = "crate::builtins::math::interpolation::interp1")]
pub const GPU_SPEC: BuiltinGpuSpec = BuiltinGpuSpec {
    name: NAME,
    op_kind: GpuOpKind::Custom("interpolation-1d"),
    supported_precisions: &[ScalarType::F32, ScalarType::F64],
    broadcast: BroadcastSemantics::Matlab,
    provider_hooks: &[ProviderHook::Custom("interp1")],
    constant_strategy: ConstantStrategy::InlineLiteral,
    residency: ResidencyPolicy::NewHandle,
    nan_mode: ReductionNaN::Include,
    two_pass_threshold: None,
    workgroup_size: None,
    accepts_nan_mode: false,
    notes: "Linear and nearest interpolation keep resident real Y/query inputs on the provider when X is implicit or host-validated; spline/pchip and resident-X validation fall back to host.",
};

#[runmat_macros::register_fusion_spec(
    builtin_path = "crate::builtins::math::interpolation::interp1"
)]
pub const FUSION_SPEC: BuiltinFusionSpec = BuiltinFusionSpec {
    name: NAME,
    shape: ShapeRequirements::Any,
    constant_strategy: ConstantStrategy::InlineLiteral,
    elementwise: None,
    reduction: None,
    emits_nan: true,
    notes: "Interpolation is currently a runtime sink.",
};

#[runtime_builtin(
    name = "interp1",
    binding_variant = "default",
    builtin_path = "crate::builtins::math::interpolation::interp1",
    context = true
)]
async fn interp1_builtin_registered(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    let explicit = args.len() >= 3 && !third_arg_is_option(args.view())?;
    if args.len() >= 2 {
        let data = [
            &args[0],
            &args[1],
            if explicit { &args[2] } else { &args[1] },
        ];
        gpu_helpers::require_resident_compute_values(&data, false, || {
            interp1_error_with_message(
                "interp1: resident input has no exact provider owner",
                &INTERP1_ERROR_INTERNAL,
            )
        })?;
    }
    let sample_plan = if explicit {
        preflight_interp1_explicit_x(&args[0]).await?;
        Some(
            prepare_interp1_samples(&args[0], NAME)
                .await
                .map_err(|err| interp1_map_error(err, &INTERP1_ERROR_INVALID_INPUT))?,
        )
    } else {
        None
    };
    preflight_interp1_inputs(args.view(), explicit).await?;
    if let Some(output) = try_interp1_gpu(args.view(), sample_plan.as_ref()).await? {
        return Ok(output);
    }
    let parsed = ParsedInterp1::parse(args, sample_plan)
        .await
        .map_err(|err| interp1_map_error(err, &INTERP1_ERROR_INVALID_INPUT))?;
    match parsed.method {
        InterpMethod::Linear | InterpMethod::Nearest => evaluate_linear_or_nearest(
            &parsed.series,
            &parsed.query,
            parsed.method,
            &parsed.extrap,
            NAME,
        )
        .map_err(|err| interp1_map_error(err, &INTERP1_ERROR_INTERNAL)),
        InterpMethod::Spline => {
            let mut work = runtime
                .as_ref()
                .map(crate::context::RuntimeContext::cpu_cooperation);
            let pp = build_spline_pp(&parsed.series, NAME, &mut work)
                .await
                .map_err(|err| {
                    if is_spline_execution_failure(&err) {
                        crate::builtins::common::map_control_flow_with_builtin(err, NAME)
                    } else {
                        interp1_map_error(err, &INTERP1_ERROR_INTERNAL)
                    }
                })?;
            evaluate_pp(
                &pp,
                &parsed.query,
                &parsed.extrap_for_cubic(),
                PpOutputLayout::QueryLeading,
                NAME,
            )
            .map_err(|err| interp1_map_error(err, &INTERP1_ERROR_INTERNAL))
        }
        InterpMethod::Pchip | InterpMethod::Cubic => {
            let pp = build_pchip_pp(&parsed.series, NAME)
                .map_err(|err| interp1_map_error(err, &INTERP1_ERROR_INTERNAL))?;
            evaluate_pp(
                &pp,
                &parsed.query,
                &parsed.extrap_for_cubic(),
                PpOutputLayout::QueryLeading,
                NAME,
            )
            .map_err(|err| interp1_map_error(err, &INTERP1_ERROR_INTERNAL))
        }
        InterpMethod::Makima => {
            let pp = build_makima_pp(&parsed.series, NAME)
                .map_err(|err| interp1_map_error(err, &INTERP1_ERROR_INTERNAL))?;
            evaluate_pp(
                &pp,
                &parsed.query,
                &parsed.extrap_for_cubic(),
                PpOutputLayout::QueryLeading,
                NAME,
            )
            .map_err(|err| interp1_map_error(err, &INTERP1_ERROR_INTERNAL))
        }
    }
}

#[cfg(test)]
async fn interp1_builtin(args: Vec<Value>) -> crate::BuiltinResult<Value> {
    let args = crate::call::BuiltinArguments::from_borrowed(&args, None)?;
    interp1_builtin_registered(None, args).await
}

async fn preflight_interp1_explicit_x(value: &Value) -> crate::BuiltinResult<()> {
    use crate::builtins::common::validation::{
        native_integer_value_is_exact_f64_async, value_has_logical_class,
        value_has_native_integer_class,
    };
    if value_has_native_integer_class(value) {
        crate::compatibility::ensure_builtin_extension_enabled(
            &INTERP1_INTEGER_SAMPLE_EXTENSION,
            NAME,
        )?;
        if !native_integer_value_is_exact_f64_async(value).await? {
            return Err(interp1_error_with_message(
                "interp1: integer samples must be exactly representable as double",
                &INTERP1_ERROR_INVALID_INPUT,
            ));
        }
    }
    if value_has_logical_class(value) {
        crate::compatibility::ensure_builtin_extension_enabled(
            &INTERP1_LOGICAL_INPUT_EXTENSION,
            NAME,
        )?;
    }
    Ok(())
}

async fn preflight_interp1_inputs(
    args: crate::call::FunctionArgumentView<'_>,
    explicit_x_admitted: bool,
) -> crate::BuiltinResult<()> {
    use crate::builtins::common::validation::{
        native_integer_value_is_exact_f64_async, value_has_logical_class,
        value_has_native_integer_class,
    };
    if args.len() < 2 {
        return Ok(());
    }
    let explicit = args.len() >= 3 && !third_arg_is_option(args)?;
    let (samples, query) = if explicit {
        (args.range(..2).expect("interp1 samples"), &args[2])
    } else {
        (args.range(..1).expect("interp1 samples"), &args[1])
    };
    for value in samples.iter().skip(usize::from(explicit_x_admitted)) {
        if value_has_native_integer_class(value) {
            crate::compatibility::ensure_builtin_extension_enabled(
                &INTERP1_INTEGER_SAMPLE_EXTENSION,
                NAME,
            )?;
            if !native_integer_value_is_exact_f64_async(value).await? {
                return Err(interp1_error_with_message(
                    "interp1: integer samples must be exactly representable as double",
                    &INTERP1_ERROR_INVALID_INPUT,
                ));
            }
        }
    }
    if value_has_native_integer_class(query) {
        crate::compatibility::ensure_builtin_extension_enabled(
            &INTERP1_INTEGER_QUERY_EXTENSION,
            NAME,
        )?;
        if !native_integer_value_is_exact_f64_async(query).await? {
            return Err(interp1_error_with_message(
                "interp1: integer query coordinates must be exactly representable as double",
                &INTERP1_ERROR_INVALID_INPUT,
            ));
        }
    }
    if samples
        .iter()
        .chain(std::iter::once(query))
        .any(value_has_logical_class)
    {
        crate::compatibility::ensure_builtin_extension_enabled(
            &INTERP1_LOGICAL_INPUT_EXTENSION,
            NAME,
        )?;
    }
    let option_start = if explicit { 3 } else { 2 };
    for option in args.iter().skip(option_start) {
        if value_has_native_integer_class(option) {
            crate::compatibility::ensure_builtin_extension_enabled(
                &INTERP1_INTEGER_EXTRAPOLATION_EXTENSION,
                NAME,
            )?;
            if !native_integer_value_is_exact_f64_async(option).await? {
                return Err(interp1_error_with_message(
                    "interp1: integer extrapolation value must be exactly representable as double",
                    &INTERP1_ERROR_INVALID_INPUT,
                ));
            }
        }
        if value_has_logical_class(option) {
            crate::compatibility::ensure_builtin_extension_enabled(
                &INTERP1_LOGICAL_INPUT_EXTENSION,
                NAME,
            )?;
        }
    }
    Ok(())
}

struct GpuInterp1Series<'a> {
    x: std::borrow::Cow<'a, [f64]>,
    y: &'a GpuTensorHandle,
    sample_len: usize,
    series_count: usize,
    trailing_shape: Vec<usize>,
}

struct GpuInterp1Query {
    handle: GpuTensorHandle,
    shape: Vec<usize>,
    len: usize,
    owned: bool,
}

#[cfg(test)]
#[path = "interp1/owning_tests.rs"]
mod owning_tests;

async fn try_interp1_gpu(
    args: crate::call::FunctionArgumentView<'_>,
    explicit_plan: Option<&Interp1SamplePlan>,
) -> crate::BuiltinResult<Option<Value>> {
    if args.len() < 2 {
        return Ok(None);
    }

    let mut method = InterpMethod::Linear;
    let mut extrap = Extrapolation::Nan;
    let (series, query_value, options) = if args.len() == 2 || third_arg_is_option(args)? {
        let Some(series) = implicit_gpu_series(&args[0])? else {
            return Ok(None);
        };
        (
            series,
            &args[1],
            args.range(2..).expect("interp1 option suffix"),
        )
    } else {
        if matches!(&args[0], Value::GpuTensor(_)) {
            return Ok(None);
        }
        let Some(series) = explicit_gpu_series(explicit_plan.expect("explicit X plan"), &args[1])?
        else {
            return Ok(None);
        };
        (
            series,
            &args[2],
            args.range(3..).expect("interp1 option suffix"),
        )
    };

    for option in options {
        if let Some(parsed) = parse_extrapolation(option, NAME).await? {
            extrap = parsed;
            continue;
        }
        if let Some(parsed) = parse_method(option, NAME)? {
            method = parsed;
            continue;
        }
        return Ok(None);
    }
    if !matches!(method, InterpMethod::Linear | InterpMethod::Nearest) {
        return Ok(None);
    }

    let provider = gpu_helpers::require_resident_compute_owner(series.y, || {
        interp1_error_with_message(
            "interp1: no acceleration provider owns the resident Y input",
            &INTERP1_ERROR_INTERNAL,
        )
    })?;
    let series_shape = series.y.shape().to_vec();
    let _series_residency = gpu_helpers::ResidencyRestoreGuard::new(series.y);
    let resident_query = match query_value {
        Value::GpuTensor(handle) => Some(handle),
        _ => None,
    };
    let _query_residency = resident_query.map(gpu_helpers::ResidencyRestoreGuard::new);
    let series_precision = runmat_accelerate_api::handle_precision(series.y);
    if series_precision != Some(provider.precision())
        || !valid_interp1_gpu_input(series.y, &series_shape, series_precision, provider, &[])
    {
        return Err(interp1_error_with_message(
            "interp1: resident Y has contradictory floating metadata",
            &INTERP1_ERROR_INTERNAL,
        ));
    }
    let x_shape = [1, series.sample_len];
    let x_upload = provider.upload(&HostTensorView {
        data: &series.x,
        shape: &x_shape,
    });
    let x_handle = match x_upload {
        Ok(handle) => handle,
        Err(error) => {
            let mut failure = interp1_error_with_message(
                format!("interp1: X upload failed: {error}"),
                &INTERP1_ERROR_INTERNAL,
            );
            failure = crate::runtime_error::with_provider_execution_source(failure, error.into());
            return Err(failure);
        }
    };
    let mut x_protected = vec![series.y];
    if let Some(handle) = resident_query {
        x_protected.push(handle);
    }
    if !valid_interp1_gpu_input(series.y, &series_shape, series_precision, provider, &[])
        || !valid_interp1_gpu_input(
            &x_handle,
            &x_shape,
            series_precision,
            provider,
            &x_protected,
        )
    {
        return Err(gpu_helpers::reject_gpu_output(
            x_handle,
            interp1_error_with_message(
                "interp1: provider returned an invalid X upload",
                &INTERP1_ERROR_INTERNAL,
            ),
        ));
    }

    let query_result = gpu_query_points(query_value, provider).await;
    let query = match query_result {
        Ok(Some(query)) => query,
        Ok(None) => return Ok(None),
        Err(err) => return Err(err),
    };
    let owned_query_protected = [series.y, &x_handle];
    let borrowed_query_protected = [&x_handle];
    let query_protected: &[&GpuTensorHandle] = if query.owned {
        &owned_query_protected
    } else {
        &borrowed_query_protected
    };
    if !valid_interp1_gpu_input(series.y, &series_shape, series_precision, provider, &[])
        || !valid_interp1_gpu_input(&x_handle, &x_shape, series_precision, provider, &[series.y])
        || !valid_interp1_gpu_input(
            &query.handle,
            &query.shape,
            series_precision,
            provider,
            query_protected,
        )
    {
        return Err(gpu_helpers::reject_gpu_output(
            query.handle,
            interp1_error_with_message(
                "interp1: invalid resident Xq input",
                &INTERP1_ERROR_INTERNAL,
            ),
        ));
    }

    let output_shape =
        interp1_gpu_output_shape(&query.shape, series.series_count, &series.trailing_shape);
    let request = ProviderInterp1Request {
        x: &x_handle,
        y: series.y,
        xq: &query.handle,
        sample_len: series.sample_len,
        series_count: series.series_count,
        query_len: query.len,
        output_shape: &output_shape,
        method: provider_interp1_method(method),
        extrapolation: provider_interp1_extrapolation(&extrap),
        extrapolation_value: match extrap {
            Extrapolation::Value(value) => value,
            _ => f64::NAN,
        },
    };
    let result = provider.interp1(&request).await;
    let valid = result.as_ref().is_ok_and(|output| {
        valid_interp1_gpu_output(
            output,
            &output_shape,
            series.y,
            &x_handle,
            &query.handle,
            provider,
            series_precision,
        )
    });
    match result {
        Ok(output) if valid => {
            let output = gpu_helpers::propagate_owned_output_provenance(output, x_protected)?;
            gpu_helpers::resident_gpu_value(output).map(Some)
        }
        Ok(output) => Err(gpu_helpers::reject_gpu_output(
            output,
            interp1_error_with_message(
                "interp1: provider returned an invalid interpolation result",
                &INTERP1_ERROR_INTERNAL,
            ),
        )),
        Err(error)
            if gpu_helpers::provider_hook_allows_host_fallback(&error)
                || error.to_string() == "interp1 not supported by provider" =>
        {
            Ok(None)
        }
        Err(error) => {
            let mut failure =
                build_runtime_error(format!("interp1: provider execution failed: {error}"))
                    .with_builtin(NAME)
                    .with_identifier(
                        INTERP1_ERROR_INTERNAL
                            .identifier
                            .expect("interp1 internal descriptor identifier"),
                    )
                    .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
                    .build();
            failure = crate::runtime_error::with_provider_execution_source(failure, error.into());
            Err(failure)
        }
    }
}

fn valid_interp1_gpu_output(
    output: &GpuTensorHandle,
    output_shape: &[usize],
    y: &GpuTensorHandle,
    x: &GpuTensorHandle,
    xq: &GpuTensorHandle,
    provider: &dyn runmat_accelerate_api::AccelProvider,
    expected_precision: Option<runmat_accelerate_api::ProviderPrecision>,
) -> bool {
    output.shape() == output_shape
        && output.device_id() == y.device_id()
        && ![y, x, xq]
            .iter()
            .any(|input| input.shares_allocation_with(output))
        && gpu_helpers::exact_provider_for_handle(output)
            .is_some_and(|owner| runmat_accelerate_api::same_provider_instance(owner, provider))
        && runmat_accelerate_api::handle_storage(output) == GpuTensorStorage::Real
        && runmat_accelerate_api::handle_precision(output) == expected_precision
        && runmat_accelerate_api::handle_integer_type(output).is_none()
        && !runmat_accelerate_api::handle_is_logical(output)
        && gpu_helpers::gpu_class_metadata_matches(output, expected_precision, None, false)
}

fn valid_interp1_gpu_input(
    handle: &GpuTensorHandle,
    expected_shape: &[usize],
    expected_precision: Option<runmat_accelerate_api::ProviderPrecision>,
    provider: &dyn runmat_accelerate_api::AccelProvider,
    protected: &[&GpuTensorHandle],
) -> bool {
    handle.shape() == expected_shape
        && handle.device_id() == provider.device_id()
        && !protected
            .iter()
            .any(|input| input.shares_allocation_with(handle))
        && gpu_helpers::exact_provider_for_handle(handle)
            .is_some_and(|owner| runmat_accelerate_api::same_provider_instance(owner, provider))
        && runmat_accelerate_api::handle_storage(handle) == GpuTensorStorage::Real
        && runmat_accelerate_api::handle_precision(handle) == expected_precision
        && runmat_accelerate_api::handle_integer_type(handle).is_none()
        && !runmat_accelerate_api::handle_is_logical(handle)
        && gpu_helpers::gpu_class_metadata_matches(handle, expected_precision, None, false)
}

fn implicit_gpu_series(value: &Value) -> crate::BuiltinResult<Option<GpuInterp1Series<'_>>> {
    let Value::GpuTensor(handle) = value else {
        return Ok(None);
    };
    if runmat_accelerate_api::handle_storage(handle) != GpuTensorStorage::Real
        || runmat_accelerate_api::handle_integer_type(handle).is_some()
        || runmat_accelerate_api::handle_is_logical(handle)
    {
        return Ok(None);
    }
    let Some((sample_len, series_count, trailing_shape)) = gpu_y_layout(handle, None)? else {
        return Ok(None);
    };
    let x = (1..=sample_len)
        .map(|value| value as f64)
        .collect::<Vec<_>>();
    Ok(Some(GpuInterp1Series {
        x: x.into(),
        y: handle,
        sample_len,
        series_count,
        trailing_shape,
    }))
}

fn explicit_gpu_series<'a>(
    plan: &'a Interp1SamplePlan,
    y_value: &'a Value,
) -> crate::BuiltinResult<Option<GpuInterp1Series<'a>>> {
    let Value::GpuTensor(handle) = y_value else {
        return Ok(None);
    };
    if runmat_accelerate_api::handle_storage(handle) != GpuTensorStorage::Real
        || runmat_accelerate_api::handle_integer_type(handle).is_some()
        || runmat_accelerate_api::handle_is_logical(handle)
    {
        return Ok(None);
    }
    // The provider hook indexes Y in its original order. A distinct but
    // nonascending X must take the host path, which permutes X and Y together.
    if !plan.is_ascending() {
        return Ok(None);
    }
    let x = std::borrow::Cow::Borrowed(plan.x());
    let Some((sample_len, series_count, trailing_shape)) = gpu_y_layout(handle, Some(x.len()))?
    else {
        return Ok(None);
    };
    Ok(Some(GpuInterp1Series {
        x,
        y: handle,
        sample_len,
        series_count,
        trailing_shape,
    }))
}

fn gpu_y_layout(
    handle: &GpuTensorHandle,
    explicit_sample_len: Option<usize>,
) -> crate::BuiltinResult<Option<(usize, usize, Vec<usize>)>> {
    let len = handle
        .shape()
        .iter()
        .try_fold(1usize, |acc, dim| acc.checked_mul(*dim))
        .ok_or_else(|| {
            interp1_error_with_message("interp1: Y size overflow", &INTERP1_ERROR_INVALID_INPUT)
        })?;
    let shape = tensor::default_shape_for(handle.shape(), len);
    let sample_len = explicit_sample_len
        .unwrap_or_else(|| shape.iter().copied().find(|dim| *dim > 1).unwrap_or(len));
    if sample_len < 2 {
        return Ok(None);
    }
    if len != sample_len && !len.is_multiple_of(sample_len) {
        return Ok(None);
    }
    let (series_count, trailing_shape) = if len == sample_len && is_vector_shape(&shape) {
        (1, Vec::new())
    } else if shape.first().copied() == Some(sample_len) {
        let series = len / sample_len;
        let trailing = if shape.len() > 1 {
            shape[1..].to_vec()
        } else {
            vec![series]
        };
        (series, trailing)
    } else if len == sample_len {
        (1, Vec::new())
    } else {
        return Ok(None);
    };
    Ok(Some((sample_len, series_count, trailing_shape)))
}

async fn gpu_query_points(
    value: &Value,
    provider: &'static dyn runmat_accelerate_api::AccelProvider,
) -> crate::BuiltinResult<Option<GpuInterp1Query>> {
    match value {
        Value::GpuTensor(handle) => {
            if runmat_accelerate_api::handle_storage(handle) != GpuTensorStorage::Real
                || runmat_accelerate_api::handle_integer_type(handle).is_some()
                || runmat_accelerate_api::handle_is_logical(handle)
            {
                return Ok(None);
            }
            let len = handle
                .shape()
                .iter()
                .try_fold(1usize, |acc, dim| acc.checked_mul(*dim))
                .ok_or_else(|| {
                    interp1_error_with_message(
                        "interp1: Xq size overflow",
                        &INTERP1_ERROR_INVALID_INPUT,
                    )
                })?;
            if !gpu_helpers::exact_provider_for_handle(handle)
                .is_some_and(|owner| runmat_accelerate_api::same_provider_instance(owner, provider))
            {
                return Err(interp1_error_with_message(
                    "interp1: resident Xq is not owned by the Y provider",
                    &INTERP1_ERROR_INTERNAL,
                ));
            }
            Ok(Some(GpuInterp1Query {
                handle: handle.clone(),
                shape: tensor::default_shape_for(handle.shape(), len),
                len,
                owned: false,
            }))
        }
        other => {
            let query = query_points(other.clone(), NAME).await?;
            let uploaded = provider
                .upload(&HostTensorView {
                    data: &query.values,
                    shape: &query.shape,
                })
                .map_err(|err| {
                    let mut failure = interp1_error_with_message(
                        format!("interp1: Xq upload failed: {err}"),
                        &INTERP1_ERROR_INTERNAL,
                    );
                    failure =
                        crate::runtime_error::with_provider_execution_source(failure, err.into());
                    failure
                })?;
            Ok(Some(GpuInterp1Query {
                handle: uploaded,
                shape: query.shape,
                len: query.values.len(),
                owned: true,
            }))
        }
    }
}

fn interp1_gpu_output_shape(
    query_shape: &[usize],
    series_count: usize,
    trailing_shape: &[usize],
) -> Vec<usize> {
    if series_count == 1 {
        return query_shape.to_vec();
    }
    let mut shape = query_shape.to_vec();
    if trailing_shape.is_empty() {
        shape.push(series_count);
    } else {
        shape.extend(trailing_shape.iter().copied());
    }
    shape
}

fn provider_interp1_method(method: InterpMethod) -> ProviderInterp1Method {
    match method {
        InterpMethod::Linear => ProviderInterp1Method::Linear,
        InterpMethod::Nearest => ProviderInterp1Method::Nearest,
        _ => unreachable!("provider fast path is limited to direct methods"),
    }
}

fn provider_interp1_extrapolation(extrap: &Extrapolation) -> ProviderInterp1Extrapolation {
    match extrap {
        Extrapolation::Nan => ProviderInterp1Extrapolation::Nan,
        Extrapolation::Extrapolate => ProviderInterp1Extrapolation::Extrapolate,
        Extrapolation::Value(_) => ProviderInterp1Extrapolation::Value,
    }
}

struct ParsedInterp1 {
    series: super::pp::NumericSeries,
    query: super::pp::QueryPoints,
    method: InterpMethod,
    extrap: Extrapolation,
}

impl ParsedInterp1 {
    async fn parse(
        mut args: crate::call::BuiltinArguments,
        explicit_plan: Option<Interp1SamplePlan>,
    ) -> crate::BuiltinResult<Self> {
        if args.len() < 2 {
            return Err(interp1_invalid_argument(
                "expected at least Y and Xq arguments",
            ));
        }

        let mut method = InterpMethod::Linear;
        let mut extrap = Extrapolation::Nan;
        let mut explicit_extrapolation = false;
        let (series, query) = if args.len() == 2 || third_arg_is_option(args.view())? {
            let y = args.pop_front().expect("Y argument");
            let xq = args.pop_front().expect("Xq argument");
            let series = implicit_series_from_values(y, NAME).await?;
            let query = query_points(xq, NAME).await?;
            (series, query)
        } else {
            let _x = args.pop_front().expect("X argument");
            let y = args.pop_front().expect("Y argument");
            let xq = args.pop_front().expect("Xq argument");
            let series =
                interp1_series_from_plan(explicit_plan.expect("explicit X plan"), y, NAME).await?;
            let query = query_points(xq, NAME).await?;
            (series, query)
        };

        for option in &args {
            if let Some(parsed) = parse_extrapolation(option, NAME).await? {
                extrap = parsed;
                explicit_extrapolation = true;
                continue;
            }
            if let Some(parsed) = parse_method(option, NAME)? {
                method = parsed;
                continue;
            }
            return Err(interp1_error_with_message(
                "interp1: unsupported interpolation option",
                &INTERP1_ERROR_INVALID_ARGUMENT,
            ));
        }

        if !explicit_extrapolation
            && matches!(
                method,
                InterpMethod::Spline | InterpMethod::Pchip | InterpMethod::Makima
            )
        {
            extrap = Extrapolation::Extrapolate;
        }

        Ok(Self {
            series,
            query,
            method,
            extrap,
        })
    }

    fn extrap_for_cubic(&self) -> Extrapolation {
        self.extrap.clone()
    }
}

fn third_arg_is_option(args: crate::call::FunctionArgumentView<'_>) -> crate::BuiltinResult<bool> {
    Ok(args
        .get(2)
        .map(crate::builtins::common::random_args::keyword_of)
        .transpose()?
        .flatten()
        .is_some())
}

#[cfg(test)]
mod tests;
