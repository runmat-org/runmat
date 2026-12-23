//! MATLAB-compatible `cheb2ord` Chebyshev Type II order selection.

use runmat_builtins::{
    BuiltinErrorDescriptor, CHEB2ORD_ERROR_ARG_COUNT, CHEB2ORD_ERROR_INTERNAL,
    CHEB2ORD_ERROR_INVALID_ATTENUATION, CHEB2ORD_ERROR_INVALID_FREQUENCY,
    CHEB2ORD_ERROR_INVALID_OPTION, CHEB2ORD_ERROR_TOO_MANY_OUTPUTS,
    CHEB2ORD_INTEGER_ATTENUATION_EXTENSION, CHEB2ORD_INTEGER_FREQUENCY_EXTENSION,
    CHEB2ORD_LOGICAL_INPUT_EXTENSION, CHEB2ORD_RESIDENT_INPUT_EXTENSION,
};
use runmat_macros::runtime_builtin;
use runmat_value::Value;

use crate::builtins::common::spec::{
    BroadcastSemantics, BuiltinFusionSpec, BuiltinGpuSpec, ConstantStrategy, GpuOpKind,
    ReductionNaN, ResidencyPolicy, ShapeRequirements,
};
use crate::builtins::math::signal::common::{real_vector_to_row_value, SignalCooperation};
use crate::builtins::math::signal::order_selection::{
    chebyshev_v_pass_stop, checked_order, classify_kind, db_excess_log_ratio,
    find_natural_frequency, option_text, parse_positive_db, real_edges, transform_edges,
    unwarp_frequency, validate_critical_frequencies, FilterKind, OrderEdgeError, OrderFamily,
};
use crate::{
    build_runtime_error, gather_if_needed_async, BuiltinResult, GpuGatherRetry, RuntimeError,
};

const BUILTIN_NAME: &str = "cheb2ord";

#[runmat_macros::register_gpu_spec(builtin_path = "crate::builtins::math::signal::cheb2ord")]
pub const GPU_SPEC: BuiltinGpuSpec = BuiltinGpuSpec {
    name: "cheb2ord",
    op_kind: GpuOpKind::Custom("chebyshev2-order-selection"),
    supported_precisions: &[],
    broadcast: BroadcastSemantics::None,
    provider_hooks: &[],
    constant_strategy: ConstantStrategy::InlineLiteral,
    residency: ResidencyPolicy::GatherImmediately,
    nan_mode: ReductionNaN::Include,
    two_pass_threshold: None,
    workgroup_size: None,
    accepts_nan_mode: false,
    notes: "Chebyshev Type II order selection is host-side analysis. Interactive resident input is an explicit RunMat-only gather extension; outputs remain host values.",
};

#[runmat_macros::register_fusion_spec(builtin_path = "crate::builtins::math::signal::cheb2ord")]
pub const FUSION_SPEC: BuiltinFusionSpec = BuiltinFusionSpec {
    name: "cheb2ord",
    shape: ShapeRequirements::Any,
    constant_strategy: ConstantStrategy::InlineLiteral,
    elementwise: None,
    reduction: None,
    emits_nan: false,
    notes: "cheb2ord materialises scalar/vector design parameters and is not fused.",
};

#[derive(Clone, Debug)]
struct Cheb2ordResult {
    order: usize,
    wn: Vec<f64>,
}

fn cheb2ord_error(error: &'static BuiltinErrorDescriptor) -> RuntimeError {
    cheb2ord_error_with_message(error.message, error)
}

fn cheb2ord_error_with_detail(
    error: &'static BuiltinErrorDescriptor,
    detail: impl AsRef<str>,
) -> RuntimeError {
    cheb2ord_error_with_message(format!("{}: {}", error.message, detail.as_ref()), error)
}

fn cheb2ord_error_with_message(
    message: impl Into<String>,
    error: &'static BuiltinErrorDescriptor,
) -> RuntimeError {
    let mut builder = build_runtime_error(message).with_builtin(BUILTIN_NAME);
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

fn cheb2ord_error_with_source(
    error: &'static BuiltinErrorDescriptor,
    source: RuntimeError,
) -> RuntimeError {
    let mut owner = build_runtime_error(format!("{}: {}", error.message, source.message()))
        .with_builtin(BUILTIN_NAME)
        .with_source(source)
        .with_gpu_gather_retry(GpuGatherRetry::Never);
    if let Some(identifier) = error.identifier {
        owner = owner.with_identifier(identifier);
    }
    owner.build()
}

fn frequency_error(error: OrderEdgeError) -> RuntimeError {
    match error {
        OrderEdgeError::Invalid(detail) => {
            cheb2ord_error_with_detail(&CHEB2ORD_ERROR_INVALID_FREQUENCY, detail)
        }
        OrderEdgeError::Operational(source) => {
            cheb2ord_error_with_source(&CHEB2ORD_ERROR_INVALID_FREQUENCY, *source)
        }
    }
}

#[runtime_builtin(
    name = "cheb2ord",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::math::signal::cheb2ord"
)]
async fn cheb2ord_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    wp: Value,
    ws: Value,
    rp: Value,
    rs: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    evaluate_in_context(wp, ws, rp, rs, rest.view(), runtime.as_ref()).await
}

pub async fn evaluate(
    wp: Value,
    ws: Value,
    rp: Value,
    rs: Value,
    rest: &[Value],
) -> BuiltinResult<Value> {
    evaluate_in_context(
        wp,
        ws,
        rp,
        rs,
        crate::call::FunctionArgumentView::from_slice(rest),
        None,
    )
    .await
}

async fn evaluate_in_context(
    wp: Value,
    ws: Value,
    rp: Value,
    rs: Value,
    rest: crate::call::FunctionArgumentView<'_>,
    runtime: Option<&crate::context::RuntimeContext>,
) -> BuiltinResult<Value> {
    let mut cooperation = SignalCooperation::new(runtime, BUILTIN_NAME);
    cooperation.completed(0).await?;
    if rest.len() > 1 {
        return Err(cheb2ord_error(&CHEB2ORD_ERROR_ARG_COUNT));
    }
    if crate::output_count::current_output_count().is_some_and(|count| count > 2) {
        return Err(cheb2ord_error(&CHEB2ORD_ERROR_TOO_MANY_OUTPUTS));
    }
    let analog = if let Some(option) = rest.first() {
        match option_text(option)
            .map_err(|source| {
                let mut error = cheb2ord_error(&CHEB2ORD_ERROR_INVALID_OPTION);
                error.source = Some(Box::new(source));
                error
            })?
            .as_deref()
        {
            Some("s") => true,
            Some(_) => return Err(cheb2ord_error(&CHEB2ORD_ERROR_INVALID_OPTION)),
            None => return Err(cheb2ord_error(&CHEB2ORD_ERROR_INVALID_OPTION)),
        }
    } else {
        false
    };
    ensure_compatibility(&wp, &ws, &rp, &rs)?;
    let wp = prepare_numeric_value(wp, OrderInputRole::Wp, &mut cooperation).await?;
    cooperation.completed(1).await?;
    let ws = prepare_numeric_value(ws, OrderInputRole::Ws, &mut cooperation).await?;
    cooperation.completed(1).await?;
    let rp = prepare_numeric_value(rp, OrderInputRole::Rp, &mut cooperation).await?;
    cooperation.completed(1).await?;
    let rs = prepare_numeric_value(rs, OrderInputRole::Rs, &mut cooperation).await?;
    cooperation.completed(1).await?;
    let wp = real_edges(BUILTIN_NAME, "Wp", wp)
        .await
        .map_err(frequency_error)?;
    let ws = real_edges(BUILTIN_NAME, "Ws", ws)
        .await
        .map_err(frequency_error)?;
    let rp = parse_positive_db(BUILTIN_NAME, "Rp", &rp).map_err(|detail| {
        cheb2ord_error_with_detail(&CHEB2ORD_ERROR_INVALID_ATTENUATION, detail)
    })?;
    let rs = parse_positive_db(BUILTIN_NAME, "Rs", &rs).map_err(|detail| {
        cheb2ord_error_with_detail(&CHEB2ORD_ERROR_INVALID_ATTENUATION, detail)
    })?;
    if rs <= rp {
        return Err(cheb2ord_error(&CHEB2ORD_ERROR_INVALID_ATTENUATION));
    }

    let result = compute_cheb2ord(&wp, &ws, rp, rs, analog)?;
    cooperation.completed(1).await?;
    output_result(result)
}

fn output_result(result: Cheb2ordResult) -> BuiltinResult<Value> {
    let order = Value::Num(result.order as f64);
    let wn = if result.wn.len() == 1 {
        Value::Num(result.wn[0])
    } else {
        real_vector_to_row_value(result.wn)
            .map_err(|err| cheb2ord_error_with_detail(&CHEB2ORD_ERROR_INTERNAL, err.message()))?
    };
    if let Some(out_count) = crate::output_count::current_output_count() {
        if out_count == 0 {
            return Ok(Value::output_list(Vec::new()));
        }
        if out_count == 1 {
            return Ok(Value::output_list(vec![order]));
        }
        if out_count == 2 {
            return Ok(Value::output_list(vec![order, wn]));
        }
        return Err(cheb2ord_error(&CHEB2ORD_ERROR_TOO_MANY_OUTPUTS));
    }
    Ok(order)
}

fn ensure_compatibility(wp: &Value, ws: &Value, rp: &Value, rs: &Value) -> BuiltinResult<()> {
    if is_typed_integer(wp) || is_typed_integer(ws) {
        crate::compatibility::ensure_builtin_extension_enabled(
            &CHEB2ORD_INTEGER_FREQUENCY_EXTENSION,
            BUILTIN_NAME,
        )?;
    }
    if is_typed_integer(rp) || is_typed_integer(rs) {
        crate::compatibility::ensure_builtin_extension_enabled(
            &CHEB2ORD_INTEGER_ATTENUATION_EXTENSION,
            BUILTIN_NAME,
        )?;
    }
    if [wp, ws, rp, rs].into_iter().any(|value| is_logical(value)) {
        crate::compatibility::ensure_builtin_extension_enabled(
            &CHEB2ORD_LOGICAL_INPUT_EXTENSION,
            BUILTIN_NAME,
        )?;
    }
    if [wp, ws, rp, rs]
        .into_iter()
        .any(|value| matches!(value, Value::GpuTensor(_)))
    {
        crate::compatibility::ensure_builtin_extension_enabled(
            &CHEB2ORD_RESIDENT_INPUT_EXTENSION,
            BUILTIN_NAME,
        )?;
    }
    Ok(())
}

fn is_typed_integer(value: &Value) -> bool {
    matches!(value, Value::Int(_))
        || matches!(value, Value::Tensor(tensor) if tensor.integer_storage().is_some())
        || matches!(value, Value::GpuTensor(handle) if runmat_accelerate_api::handle_integer_type(handle).is_some())
}

fn is_logical(value: &Value) -> bool {
    matches!(value, Value::Bool(_) | Value::LogicalArray(_))
        || matches!(value, Value::GpuTensor(handle) if runmat_accelerate_api::handle_is_logical(handle))
}

#[derive(Clone, Copy)]
enum OrderInputRole {
    Wp,
    Ws,
    Rp,
    Rs,
}

impl OrderInputRole {
    fn label(self) -> &'static str {
        match self {
            Self::Wp => "Wp",
            Self::Ws => "Ws",
            Self::Rp => "Rp",
            Self::Rs => "Rs",
        }
    }

    fn extension(self) -> &'static runmat_builtins::BuiltinExtensionDescriptor {
        match self {
            Self::Wp | Self::Ws => &CHEB2ORD_INTEGER_FREQUENCY_EXTENSION,
            Self::Rp | Self::Rs => &CHEB2ORD_INTEGER_ATTENUATION_EXTENSION,
        }
    }

    fn error(self) -> &'static BuiltinErrorDescriptor {
        match self {
            Self::Wp | Self::Ws => &CHEB2ORD_ERROR_INVALID_FREQUENCY,
            Self::Rp | Self::Rs => &CHEB2ORD_ERROR_INVALID_ATTENUATION,
        }
    }
}

async fn prepare_numeric_value(
    value: Value,
    role: OrderInputRole,
    cooperation: &mut SignalCooperation,
) -> BuiltinResult<Value> {
    let value = if is_typed_integer(&value) {
        let prepared = cooperation
            .prepare_integer_receipt(&value, role.extension())
            .await?;
        let descriptor = role.error();
        if !prepared.is_exact() {
            return Err(cheb2ord_error_with_detail(
                descriptor,
                format!(
                    "integer {} values must be exactly representable as double",
                    role.label()
                ),
            ));
        }
        if let Some(payload) = prepared.into_resident_payload() {
            payload
                .into_value()
                .map_err(|detail| cheb2ord_error_with_detail(descriptor, detail))?
        } else {
            value
        }
    } else {
        value
    };
    let host = gather_if_needed_async(&value)
        .await
        .map_err(|source| cheb2ord_error_with_source(&CHEB2ORD_ERROR_INTERNAL, source))?;
    Ok(host)
}

fn compute_cheb2ord(
    wp: &[f64],
    ws: &[f64],
    rp: f64,
    rs: f64,
    analog: bool,
) -> BuiltinResult<Cheb2ordResult> {
    if wp.len() != ws.len() {
        return Err(cheb2ord_error_with_detail(
            &CHEB2ORD_ERROR_INVALID_FREQUENCY,
            "Wp and Ws must have the same length",
        ));
    }
    let kind = classify_kind(wp, ws)
        .map_err(|detail| cheb2ord_error_with_detail(&CHEB2ORD_ERROR_INVALID_FREQUENCY, detail))?;
    crate::builtins::math::signal::order_selection::validate_domain(wp, analog, "Wp")
        .map_err(|detail| cheb2ord_error_with_detail(&CHEB2ORD_ERROR_INVALID_FREQUENCY, detail))?;
    crate::builtins::math::signal::order_selection::validate_domain(ws, analog, "Ws")
        .map_err(|detail| cheb2ord_error_with_detail(&CHEB2ORD_ERROR_INVALID_FREQUENCY, detail))?;

    let wp_work = transform_edges(wp, analog);
    let ws_work = transform_edges(ws, analog);
    let (nat, passband) =
        find_natural_frequency(kind, &wp_work, &ws_work, rp, rs, OrderFamily::Chebyshev).map_err(
            |detail| cheb2ord_error_with_detail(&CHEB2ORD_ERROR_INVALID_FREQUENCY, detail),
        )?;

    let log_ratio = db_excess_log_ratio(rp, rs).map_err(|detail| {
        cheb2ord_error_with_detail(&CHEB2ORD_ERROR_INVALID_ATTENUATION, detail)
    })?;
    let v_pass_stop = chebyshev_v_pass_stop(log_ratio).map_err(|detail| {
        cheb2ord_error_with_detail(&CHEB2ORD_ERROR_INVALID_ATTENUATION, detail)
    })?;
    let order = checked_order(v_pass_stop / nat.acosh())
        .map_err(|detail| cheb2ord_error_with_detail(&CHEB2ORD_ERROR_INVALID_FREQUENCY, detail))?;

    let prototype_edge = 1.0 / (v_pass_stop / order as f64).cosh();
    if !prototype_edge.is_finite() || prototype_edge <= 0.0 {
        return Err(cheb2ord_error_with_detail(
            &CHEB2ORD_ERROR_INVALID_FREQUENCY,
            "computed prototype edge is not finite and positive",
        ));
    }
    let natural = natural_frequency(kind, &passband, prototype_edge)?;
    let wn: Vec<f64> = if analog {
        natural
    } else {
        natural.into_iter().map(unwarp_frequency).collect()
    };
    validate_critical_frequencies(&wn, analog)
        .map_err(|detail| cheb2ord_error_with_detail(&CHEB2ORD_ERROR_INVALID_FREQUENCY, detail))?;
    Ok(Cheb2ordResult { order, wn })
}

fn natural_frequency(
    kind: FilterKind,
    passband: &[f64],
    prototype_edge: f64,
) -> BuiltinResult<Vec<f64>> {
    match kind {
        FilterKind::Lowpass => Ok(vec![passband[0] / prototype_edge]),
        FilterKind::Highpass => Ok(vec![passband[0] * prototype_edge]),
        FilterKind::Bandpass => {
            let bandwidth = passband[1] - passband[0];
            let center_sq = passband[0] * passband[1];
            let disc = bandwidth * bandwidth / (4.0 * prototype_edge * prototype_edge) + center_sq;
            let root = disc.sqrt();
            let first = (passband[0] - passband[1]) / (2.0 * prototype_edge) + root;
            let second = center_sq / first;
            let mut edges = vec![first, second];
            edges.sort_by(|a, b| a.total_cmp(b));
            Ok(edges)
        }
        FilterKind::Bandstop => {
            let center_sq = passband[0] * passband[1];
            let disc = prototype_edge * prototype_edge * (passband[1] - passband[0]).powi(2) / 4.0
                + center_sq;
            let root = disc.sqrt();
            let first = prototype_edge * (passband[0] - passband[1]) / 2.0 + root;
            let second = center_sq / first;
            let mut edges = vec![first, second];
            edges.sort_by(|a, b| a.total_cmp(b));
            Ok(edges)
        }
    }
}

#[cfg(test)]
mod tests;
