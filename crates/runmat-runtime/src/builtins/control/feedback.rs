//! MATLAB-compatible SISO `feedback` interconnection for transfer functions.

use runmat_builtins::{
    BuiltinErrorDescriptor, BuiltinExtensionDescriptor, FEEDBACK_ERRORS, INTEGER_GAIN_EXTENSION,
    INTEGER_SIGN_EXTENSION, LOGICAL_NUMERIC_EXTENSION, RESIDENT_NUMERIC_EXTENSION,
    SCALAR_FORWARD_EXTENSION, SCALAR_SYSTEMS_EXTENSION, SINGLE_NUMERIC_EXTENSION,
    SINGLE_SYSTEM_EXTENSION,
};
use runmat_macros::runtime_builtin;
use runmat_value::Value;

use crate::builtins::common::spec::{
    BroadcastSemantics, BuiltinFusionSpec, BuiltinGpuSpec, ConstantStrategy, GpuOpKind,
    ReductionNaN, ResidencyPolicy, ShapeRequirements,
};
use crate::builtins::control::tf_model::{
    preflight_model_operand, scalar_f64, two_models_ordered, TF_CLASS,
};
use crate::{BuiltinResult, RuntimeError};

const BUILTIN_NAME: &str = "feedback";

#[runmat_macros::register_gpu_spec(builtin_path = "crate::builtins::control::feedback")]
pub const GPU_SPEC: BuiltinGpuSpec = BuiltinGpuSpec {
    name: "feedback",
    op_kind: GpuOpKind::Custom("control-feedback-interconnection"),
    supported_precisions: &[],
    broadcast: BroadcastSemantics::None,
    provider_hooks: &[],
    constant_strategy: ConstantStrategy::InlineLiteral,
    residency: ResidencyPolicy::GatherImmediately,
    nan_mode: ReductionNaN::Include,
    two_pass_threshold: None,
    workgroup_size: None,
    accepts_nan_mode: false,
    notes: "SISO transfer-function interconnection runs on host-side metadata.",
};

#[runmat_macros::register_fusion_spec(builtin_path = "crate::builtins::control::feedback")]
pub const FUSION_SPEC: BuiltinFusionSpec = BuiltinFusionSpec {
    name: "feedback",
    shape: ShapeRequirements::Any,
    constant_strategy: ConstantStrategy::InlineLiteral,
    elementwise: None,
    reduction: None,
    emits_nan: false,
    notes: "feedback creates a transfer-function object and terminates numeric fusion chains.",
};

fn feedback_error(
    message: impl Into<String>,
    error: &'static BuiltinErrorDescriptor,
) -> RuntimeError {
    let mut builder = crate::build_runtime_error(message).with_builtin(BUILTIN_NAME);
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

#[runtime_builtin(
    name = "feedback",
    binding_variant = "default",
    builtin_path = "crate::builtins::control::feedback"
)]
async fn feedback_builtin(
    sys1: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    if rest.len() > 2 {
        return Err(feedback_error(
            "feedback: expected feedback(sys1), feedback(sys1, sys2), or feedback(sys1, sys2, sign)",
            &FEEDBACK_ERRORS[0],
        ));
    }
    ensure_extensions_enabled(&sys1, rest.view())?;
    let sys2 = rest.first().cloned().unwrap_or(Value::Num(1.0));
    preflight_model_operand(&sys1, BUILTIN_NAME)?;
    preflight_model_operand(&sys2, BUILTIN_NAME)?;
    let sign = match rest.get(1) {
        Some(value) => {
            let gathered = crate::dispatcher::gather_if_needed_async(value).await?;
            scalar_f64(&gathered, "sign", BUILTIN_NAME)?
        }
        None => -1.0,
    };
    if sign != -1.0 && sign != 1.0 {
        return Err(feedback_error(
            "feedback: sign must be -1 or +1",
            &FEEDBACK_ERRORS[2],
        ));
    }

    let (forward, feedback_path) = two_models_ordered(sys1, sys2, BUILTIN_NAME).await?;
    forward
        .feedback(&feedback_path, sign)?
        .to_value(BUILTIN_NAME)
}

fn ensure_extensions_enabled(
    sys1: &Value,
    rest: crate::call::FunctionArgumentView<'_>,
) -> BuiltinResult<()> {
    if rest.is_empty() {
        ensure_extension(&SINGLE_SYSTEM_EXTENSION)?;
    }

    let sys2 = rest.first();
    let sys1_is_scalar = is_scalar_system_value(sys1);
    if sys1_is_scalar && sys2.is_some_and(is_scalar_system_value) {
        ensure_extension(&SCALAR_SYSTEMS_EXTENSION)?;
    }
    if sys1_is_scalar {
        ensure_extension(&SCALAR_FORWARD_EXTENSION)?;
    }

    if is_typed_integer_value(sys1) || sys2.is_some_and(is_typed_integer_value) {
        ensure_extension(&INTEGER_GAIN_EXTENSION)?;
    }
    if rest.get(1).is_some_and(is_typed_integer_value) {
        ensure_extension(&INTEGER_SIGN_EXTENSION)?;
    }
    if is_logical_value(sys1) || rest.iter().any(is_logical_value) {
        ensure_extension(&LOGICAL_NUMERIC_EXTENSION)?;
    }
    if is_resident_value(sys1)
        || rest.iter().any(is_resident_value)
        || std::iter::once(sys1)
            .chain(rest.iter())
            .any(has_consumed_resident_model_property)
    {
        ensure_extension(&RESIDENT_NUMERIC_EXTENSION)?;
    }
    if is_single_numeric_value(sys1) || rest.iter().any(is_single_numeric_value) {
        ensure_extension(&SINGLE_NUMERIC_EXTENSION)?;
    }
    Ok(())
}

fn has_consumed_resident_model_property(value: &Value) -> bool {
    let Value::Object(object) = value else {
        return false;
    };
    object.is_class(TF_CLASS)
        && [
            "Numerator",
            "Denominator",
            "Ts",
            "InputDelay",
            "OutputDelay",
            "Variable",
        ]
        .into_iter()
        .filter_map(|name| object.properties().get(name))
        .any(is_resident_value)
}

fn ensure_extension(extension: &'static BuiltinExtensionDescriptor) -> BuiltinResult<()> {
    crate::compatibility::ensure_builtin_extension_enabled(extension, BUILTIN_NAME)
}

fn is_scalar_system_value(value: &Value) -> bool {
    match value {
        Value::Num(_) | Value::Int(_) | Value::Bool(_) | Value::Complex(_, _) => true,
        Value::Tensor(tensor) => tensor.len() == 1,
        Value::ComplexTensor(tensor) => tensor.len() == 1,
        Value::LogicalArray(logical) => logical.data.len() == 1,
        Value::GpuTensor(handle) => handle.shape().iter().all(|&dimension| dimension == 1),
        _ => false,
    }
}

fn is_typed_integer_value(value: &Value) -> bool {
    matches!(value, Value::Int(_))
        || matches!(value, Value::Tensor(tensor) if tensor.integer_storage().is_some())
        || matches!(value, Value::ComplexTensor(tensor) if tensor.integer_storage().is_some())
        || matches!(value, Value::GpuTensor(handle) if runmat_accelerate_api::handle_integer_type(handle).is_some())
}

fn is_single_numeric_value(value: &Value) -> bool {
    matches!(value, Value::Tensor(tensor) if tensor.numeric_dtype() == runmat_value::NumericDType::F32)
        || matches!(value, Value::ComplexTensor(tensor) if tensor.numeric_dtype() == runmat_value::NumericDType::F32)
}

fn is_logical_value(value: &Value) -> bool {
    matches!(value, Value::Bool(_) | Value::LogicalArray(_))
        || matches!(value, Value::GpuTensor(handle) if runmat_accelerate_api::handle_is_logical(handle))
}

fn is_resident_value(value: &Value) -> bool {
    matches!(value, Value::GpuTensor(_))
}

#[cfg(test)]
mod tests;
