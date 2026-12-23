//! MATLAB-compatible `ismethod` builtin backed by RunMat class metadata.
pub use runmat_builtins::{
    ISMETHOD_DESCRIPTOR, ISMETHOD_ERROR_NAME_INVALID, ISMETHOD_ERROR_TOO_MANY_OUTPUTS,
};
use runmat_types::MemberAccess;

use crate::builtins::common::spec::{
    BroadcastSemantics, BuiltinFusionSpec, BuiltinGpuSpec, ConstantStrategy, GpuOpKind,
    ReductionNaN, ResidencyPolicy, ShapeRequirements,
};
use crate::{build_runtime_error, BuiltinResult, RuntimeError};
use runmat_builtins::BuiltinErrorDescriptor;
use runmat_macros::runtime_builtin;
use runmat_value::{Listener, Value};

#[runmat_macros::register_gpu_spec(builtin_path = "crate::builtins::introspection::ismethod")]
pub const GPU_SPEC: BuiltinGpuSpec = BuiltinGpuSpec {
    name: "ismethod",
    op_kind: GpuOpKind::Custom("metadata"),
    supported_precisions: &[],
    broadcast: BroadcastSemantics::None,
    provider_hooks: &[],
    constant_strategy: ConstantStrategy::InlineLiteral,
    residency: ResidencyPolicy::InheritInputs,
    nan_mode: ReductionNaN::Include,
    two_pass_threshold: None,
    workgroup_size: None,
    accepts_nan_mode: false,
    notes: "Metadata predicate that inspects host class registry entries and returns a host logical scalar; no GPU kernels or gathers are required.",
};

#[runmat_macros::register_fusion_spec(builtin_path = "crate::builtins::introspection::ismethod")]
pub const FUSION_SPEC: BuiltinFusionSpec = BuiltinFusionSpec {
    name: "ismethod",
    shape: ShapeRequirements::Any,
    constant_strategy: ConstantStrategy::InlineLiteral,
    elementwise: None,
    reduction: None,
    emits_nan: false,
    notes: "Not eligible for fusion planning; ismethod executes on the host and produces a logical scalar.",
};

const BUILTIN_NAME: &str = "ismethod";

#[runtime_builtin(
    name = "ismethod",
    binding_variant = "default",
    builtin_path = "crate::builtins::introspection::ismethod"
)]
fn ismethod_builtin(receiver: Value, method_designator: Value) -> crate::BuiltinResult<Value> {
    crate::output_count::validate_bounded_outputs(
        &ISMETHOD_DESCRIPTOR,
        &ISMETHOD_ERROR_TOO_MANY_OUTPUTS,
        "ismethod",
    )?;
    let method_name = parse_method_name(&method_designator)?;
    Ok(Value::Bool(value_has_public_method(
        &receiver,
        &method_name,
    )))
}

fn parse_method_name(value: &Value) -> BuiltinResult<String> {
    match value {
        Value::String(runmat_value::StringElement::Text(s)) => Ok(s.as_str().to_owned()),
        Value::StringArray(sa) if sa.data().len() == 1 && !sa.data()[0].is_missing() => Ok(sa
            .data()[0]
            .as_str()
            .expect("nonmissing scalar text")
            .to_owned()),
        Value::CharArray(ca) if ca.rows <= 1 && ca.shape().iter().skip(2).all(|n| *n == 1) => {
            super::text::decode_utf16_with_error(ca.data(), || {
                ismethod_error(&ISMETHOD_ERROR_NAME_INVALID)
            })
        }
        _ => Err(ismethod_error(&ISMETHOD_ERROR_NAME_INVALID)),
    }
}

fn ismethod_error(error: &'static BuiltinErrorDescriptor) -> RuntimeError {
    let mut builder = build_runtime_error(error.message).with_builtin(BUILTIN_NAME);
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

fn value_has_public_method(receiver: &Value, method_name: &str) -> bool {
    if method_name.is_empty() {
        return false;
    }
    if matches!(receiver, Value::MException(_)) {
        return crate::object::protocol::resolve_declared_object_method(
            receiver,
            &runmat_types::MethodName::from(method_name),
            &Default::default(),
        )
        .is_ok_and(|method| method.is_some());
    }

    let Some(class_name) = receiver_class_name(receiver) else {
        return false;
    };

    crate::class_registry::lookup_method(&class_name, &runmat_types::MethodName::from(method_name))
        .is_some_and(|(method, _owner)| matches!(method.access, MemberAccess::Public))
}

fn receiver_class_name(receiver: &Value) -> Option<runmat_types::ClassIdentity> {
    match receiver {
        Value::ObjectArray(array) => Some(array.class_name().clone()),
        Value::Object(object) => Some(object.class_name().clone()),
        Value::HandleObject(handle) => Some(handle.class_name.as_identity().clone()),
        Value::GpuTensor(handle) if runmat_accelerate_api::handle_is_explicit(handle) => {
            Some(runmat_types::standard::GPU_ARRAY.into())
        }
        Value::GpuTensor(_) => None,
        Value::Listener(Listener { .. }) => Some(runmat_types::standard::EVENT_LISTENER.into()),
        Value::ClassRef(_) => None,
        Value::String(_) | Value::StringArray(_) | Value::CharArray(_) => None,
        _ => None,
    }
}

#[cfg(test)]
mod tests;
