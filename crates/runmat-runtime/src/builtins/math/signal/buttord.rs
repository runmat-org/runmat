//! MATLAB-compatible `buttord` Butterworth order selection.

use runmat_builtins::{
    BuiltinErrorDescriptor, BUTTORD_COMPLEX_FREQUENCY_EXTENSION, BUTTORD_ERROR_ARG_COUNT,
    BUTTORD_ERROR_INTERNAL, BUTTORD_ERROR_INVALID_ATTENUATION, BUTTORD_ERROR_INVALID_FREQUENCY,
    BUTTORD_ERROR_INVALID_OPTION, BUTTORD_ERROR_TOO_MANY_OUTPUTS, BUTTORD_GPU_INPUT_EXTENSION,
    BUTTORD_INTEGER_ATTENUATION_EXTENSION, BUTTORD_INTEGER_FREQUENCY_EXTENSION,
    BUTTORD_LOGICAL_ATTENUATION_EXTENSION, BUTTORD_LOGICAL_FREQUENCY_EXTENSION,
};
use runmat_macros::runtime_builtin;
use runmat_value::Value;

use crate::builtins::common::spec::{
    BroadcastSemantics, BuiltinFusionSpec, BuiltinGpuSpec, ConstantStrategy, GpuOpKind,
    ReductionNaN, ResidencyPolicy, ShapeRequirements,
};
use crate::builtins::math::signal::common::{real_vector_to_row_value, SignalCooperation};
use crate::builtins::math::signal::order_selection::{
    checked_order, classify_kind, db_excess, db_excess_log_ratio, find_natural_frequency,
    option_text, parse_positive_db, real_edges, transform_edges, unwarp_frequency,
    validate_critical_frequencies, FilterKind, OrderEdgeError, OrderFamily,
};
use crate::{build_runtime_error, BuiltinResult, GpuGatherRetry, RuntimeError};

const BUILTIN_NAME: &str = "buttord";

#[runmat_macros::register_gpu_spec(builtin_path = "crate::builtins::math::signal::buttord")]
pub const GPU_SPEC: BuiltinGpuSpec = BuiltinGpuSpec {
    name: "buttord",
    op_kind: GpuOpKind::Custom("butterworth-order-selection"),
    supported_precisions: &[],
    broadcast: BroadcastSemantics::None,
    provider_hooks: &[],
    constant_strategy: ConstantStrategy::InlineLiteral,
    residency: ResidencyPolicy::GatherImmediately,
    nan_mode: ReductionNaN::Include,
    two_pass_threshold: None,
    workgroup_size: None,
    accepts_nan_mode: false,
    notes: "Butterworth order selection is host-side analysis; resident arguments require RunMat extension mode and are then gathered through their owner.",
};

#[runmat_macros::register_fusion_spec(builtin_path = "crate::builtins::math::signal::buttord")]
pub const FUSION_SPEC: BuiltinFusionSpec = BuiltinFusionSpec {
    name: "buttord",
    shape: ShapeRequirements::Any,
    constant_strategy: ConstantStrategy::InlineLiteral,
    elementwise: None,
    reduction: None,
    emits_nan: false,
    notes: "buttord materialises scalar/vector design parameters and is not fused.",
};

#[derive(Clone, Debug)]
struct ButtordResult {
    order: usize,
    wn: Vec<f64>,
}

fn buttord_error(error: &'static BuiltinErrorDescriptor) -> RuntimeError {
    buttord_error_with_message(error.message, error)
}

fn buttord_error_with_detail(
    error: &'static BuiltinErrorDescriptor,
    detail: impl AsRef<str>,
) -> RuntimeError {
    buttord_error_with_message(format!("{}: {}", error.message, detail.as_ref()), error)
}

fn buttord_error_with_message(
    message: impl Into<String>,
    error: &'static BuiltinErrorDescriptor,
) -> RuntimeError {
    let mut builder = build_runtime_error(message).with_builtin(BUILTIN_NAME);
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

fn buttord_error_with_source(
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
            buttord_error_with_detail(&BUTTORD_ERROR_INVALID_FREQUENCY, detail)
        }
        OrderEdgeError::Operational(source) => {
            buttord_error_with_source(&BUTTORD_ERROR_INVALID_FREQUENCY, *source)
        }
    }
}

#[runtime_builtin(
    name = "buttord",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::math::signal::buttord"
)]
async fn buttord_builtin(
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
        return Err(buttord_error(&BUTTORD_ERROR_ARG_COUNT));
    }
    if crate::output_count::current_output_count().is_some_and(|count| count > 2) {
        return Err(buttord_error(&BUTTORD_ERROR_TOO_MANY_OUTPUTS));
    }
    ensure_input_extensions(&wp, &ws, &rp, &rs)?;
    let analog = if let Some(option) = rest.first() {
        match option_text(option)
            .map_err(|source| {
                let mut error = buttord_error(&BUTTORD_ERROR_INVALID_OPTION);
                error.source = Some(Box::new(source));
                error
            })?
            .as_deref()
        {
            Some("s") => true,
            Some(_) => return Err(buttord_error(&BUTTORD_ERROR_INVALID_OPTION)),
            None => return Err(buttord_error(&BUTTORD_ERROR_INVALID_OPTION)),
        }
    } else {
        false
    };
    let wp = prepare_integer_role(wp, OrderInputRole::Wp, &mut cooperation).await?;
    let ws = prepare_integer_role(ws, OrderInputRole::Ws, &mut cooperation).await?;
    let rp = prepare_integer_role(rp, OrderInputRole::Rp, &mut cooperation).await?;
    let rs = prepare_integer_role(rs, OrderInputRole::Rs, &mut cooperation).await?;
    let wp = real_edges(BUILTIN_NAME, "Wp", wp)
        .await
        .map_err(frequency_error)?;
    cooperation.completed(1).await?;
    let ws = real_edges(BUILTIN_NAME, "Ws", ws)
        .await
        .map_err(frequency_error)?;
    cooperation.completed(1).await?;
    let rp = gather_value(&rp).await?;
    cooperation.completed(1).await?;
    let rs = gather_value(&rs).await?;
    cooperation.completed(1).await?;
    let rp = parse_positive_db(BUILTIN_NAME, "Rp", &rp)
        .map_err(|detail| buttord_error_with_detail(&BUTTORD_ERROR_INVALID_ATTENUATION, detail))?;
    let rs = parse_positive_db(BUILTIN_NAME, "Rs", &rs)
        .map_err(|detail| buttord_error_with_detail(&BUTTORD_ERROR_INVALID_ATTENUATION, detail))?;
    if rs <= rp {
        return Err(buttord_error(&BUTTORD_ERROR_INVALID_ATTENUATION));
    }

    let result = compute_buttord(&wp, &ws, rp, rs, analog)?;
    cooperation.completed(1).await?;
    output_result(result)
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
            Self::Wp | Self::Ws => &BUTTORD_INTEGER_FREQUENCY_EXTENSION,
            Self::Rp | Self::Rs => &BUTTORD_INTEGER_ATTENUATION_EXTENSION,
        }
    }

    fn error(self) -> &'static BuiltinErrorDescriptor {
        match self {
            Self::Wp | Self::Ws => &BUTTORD_ERROR_INVALID_FREQUENCY,
            Self::Rp | Self::Rs => &BUTTORD_ERROR_INVALID_ATTENUATION,
        }
    }
}

async fn prepare_integer_role(
    value: Value,
    role: OrderInputRole,
    cooperation: &mut SignalCooperation,
) -> BuiltinResult<Value> {
    if !is_typed_integer_value(&value) {
        return Ok(value);
    }
    let prepared = cooperation
        .prepare_integer_receipt(&value, role.extension())
        .await?;
    let descriptor = role.error();
    if !prepared.is_exact() {
        return Err(buttord_error_with_detail(
            descriptor,
            format!(
                "integer {} values must be exactly representable as double",
                role.label()
            ),
        ));
    }
    let Some(payload) = prepared.into_resident_payload() else {
        return Ok(value);
    };
    payload
        .into_value()
        .map_err(|detail| buttord_error_with_detail(descriptor, detail))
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

fn is_complex_value(value: &Value) -> bool {
    matches!(value, Value::Complex(_, _) | Value::ComplexTensor(_))
        || matches!(value, Value::GpuTensor(handle)
            if runmat_accelerate_api::handle_storage(handle)
                == runmat_accelerate_api::GpuTensorStorage::ComplexInterleaved)
}

fn ensure_input_extensions(wp: &Value, ws: &Value, rp: &Value, rs: &Value) -> BuiltinResult<()> {
    for value in [wp, ws] {
        if is_typed_integer_value(value) {
            crate::compatibility::ensure_builtin_extension_enabled(
                &BUTTORD_INTEGER_FREQUENCY_EXTENSION,
                BUILTIN_NAME,
            )?;
        }
        if is_logical_value(value) {
            crate::compatibility::ensure_builtin_extension_enabled(
                &BUTTORD_LOGICAL_FREQUENCY_EXTENSION,
                BUILTIN_NAME,
            )?;
        }
        if is_complex_value(value) {
            crate::compatibility::ensure_builtin_extension_enabled(
                &BUTTORD_COMPLEX_FREQUENCY_EXTENSION,
                BUILTIN_NAME,
            )?;
        }
    }
    for value in [rp, rs] {
        if is_typed_integer_value(value) {
            crate::compatibility::ensure_builtin_extension_enabled(
                &BUTTORD_INTEGER_ATTENUATION_EXTENSION,
                BUILTIN_NAME,
            )?;
        }
        if is_logical_value(value) {
            crate::compatibility::ensure_builtin_extension_enabled(
                &BUTTORD_LOGICAL_ATTENUATION_EXTENSION,
                BUILTIN_NAME,
            )?;
        }
    }
    if [wp, ws, rp, rs]
        .into_iter()
        .any(|value| matches!(value, Value::GpuTensor(_)))
    {
        crate::compatibility::ensure_builtin_extension_enabled(
            &BUTTORD_GPU_INPUT_EXTENSION,
            BUILTIN_NAME,
        )?;
    }
    Ok(())
}

async fn gather_value(value: &Value) -> BuiltinResult<Value> {
    match value {
        Value::GpuTensor(handle) => {
            let tensor = crate::builtins::common::gpu_helpers::gather_tensor_async(handle)
                .await
                .map_err(|flow| {
                    crate::builtins::common::map_control_flow_with_builtin(flow, BUILTIN_NAME)
                })?;
            Ok(crate::builtins::common::tensor::tensor_into_value(tensor))
        }
        other => Ok(other.clone()),
    }
}

fn output_result(result: ButtordResult) -> BuiltinResult<Value> {
    let order = Value::Num(result.order as f64);
    let wn = if result.wn.len() == 1 {
        Value::Num(result.wn[0])
    } else {
        real_vector_to_row_value(result.wn)
            .map_err(|err| buttord_error_with_detail(&BUTTORD_ERROR_INTERNAL, err.message()))?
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
        return Err(buttord_error(&BUTTORD_ERROR_TOO_MANY_OUTPUTS));
    }
    Ok(order)
}

fn compute_buttord(
    wp: &[f64],
    ws: &[f64],
    rp: f64,
    rs: f64,
    analog: bool,
) -> BuiltinResult<ButtordResult> {
    if wp.len() != ws.len() {
        return Err(buttord_error_with_detail(
            &BUTTORD_ERROR_INVALID_FREQUENCY,
            "Wp and Ws must have the same length",
        ));
    }
    let kind = classify_kind(wp, ws)
        .map_err(|detail| buttord_error_with_detail(&BUTTORD_ERROR_INVALID_FREQUENCY, detail))?;
    crate::builtins::math::signal::order_selection::validate_domain(wp, analog, "Wp")
        .map_err(|detail| buttord_error_with_detail(&BUTTORD_ERROR_INVALID_FREQUENCY, detail))?;
    crate::builtins::math::signal::order_selection::validate_domain(ws, analog, "Ws")
        .map_err(|detail| buttord_error_with_detail(&BUTTORD_ERROR_INVALID_FREQUENCY, detail))?;

    let wp_work = transform_edges(wp, analog);
    let ws_work = transform_edges(ws, analog);
    let epsilon = db_excess(rp)
        .map_err(|detail| buttord_error_with_detail(&BUTTORD_ERROR_INVALID_ATTENUATION, detail))?
        .sqrt();
    let log_ratio = db_excess_log_ratio(rp, rs)
        .map_err(|detail| buttord_error_with_detail(&BUTTORD_ERROR_INVALID_ATTENUATION, detail))?;
    let (nat, passband) =
        find_natural_frequency(kind, &wp_work, &ws_work, rp, rs, OrderFamily::Butterworth)
            .map_err(|detail| {
                buttord_error_with_detail(&BUTTORD_ERROR_INVALID_FREQUENCY, detail)
            })?;
    let order = checked_order(log_ratio / (2.0 * nat.ln()))
        .map_err(|detail| buttord_error_with_detail(&BUTTORD_ERROR_INVALID_FREQUENCY, detail))?;
    let natural = natural_frequency(kind, &passband, epsilon, order)?;
    let wn: Vec<f64> = if analog {
        natural
    } else {
        natural.into_iter().map(unwarp_frequency).collect()
    };
    validate_critical_frequencies(&wn, analog)
        .map_err(|detail| buttord_error_with_detail(&BUTTORD_ERROR_INVALID_FREQUENCY, detail))?;
    Ok(ButtordResult { order, wn })
}

fn natural_frequency(
    kind: FilterKind,
    passband: &[f64],
    epsilon: f64,
    order: usize,
) -> BuiltinResult<Vec<f64>> {
    let cutoff_scale = epsilon.powf(-1.0 / order as f64);
    if !cutoff_scale.is_finite() || cutoff_scale <= 0.0 {
        return Err(buttord_error_with_detail(
            &BUTTORD_ERROR_INVALID_FREQUENCY,
            "computed cutoff scale is not finite and positive",
        ));
    }
    match kind {
        FilterKind::Lowpass => Ok(vec![passband[0] * cutoff_scale]),
        FilterKind::Highpass => Ok(vec![passband[0] / cutoff_scale]),
        FilterKind::Bandpass => {
            let bandwidth = passband[1] - passband[0];
            let center_sq = passband[0] * passband[1];
            let disc = (cutoff_scale * bandwidth).powi(2) + 4.0 * center_sq;
            let root = disc.sqrt();
            Ok(vec![
                (-cutoff_scale * bandwidth + root) / 2.0,
                (cutoff_scale * bandwidth + root) / 2.0,
            ])
        }
        FilterKind::Bandstop => {
            let bandwidth = passband[1] - passband[0];
            let center_sq = passband[0] * passband[1];
            let disc = bandwidth * bandwidth + 4.0 * cutoff_scale * cutoff_scale * center_sq;
            let root = disc.sqrt();
            Ok(vec![
                (-bandwidth + root) / (2.0 * cutoff_scale),
                (bandwidth + root) / (2.0 * cutoff_scale),
            ])
        }
    }
}

#[cfg(test)]
mod tests;
