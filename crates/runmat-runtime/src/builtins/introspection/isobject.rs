//! Runtime binding for canonical object predicate.
use runmat_macros::runtime_builtin;
use runmat_value::Value;

#[runtime_builtin(
    name = "isobject",
    binding_variant = "default",
    builtin_path = "crate::builtins::introspection::isobject"
)]
fn isobject_builtin(value: Value) -> crate::BuiltinResult<Value> {
    Ok(Value::Bool(isobject_value(&value)))
}

pub(crate) fn isobject_value(value: &Value) -> bool {
    matches!(
        value,
        Value::ObjectArray(_)
            | Value::Object(_)
            | Value::HandleObject(_)
            | Value::Listener(_)
            | Value::ClassRef(_)
            | Value::MException(_)
            | Value::Future(_)
            | Value::Task(_)
            | Value::Pool(_)
            | Value::Job(_)
    ) || matches!(value, Value::GpuTensor(handle) if runmat_accelerate_api::handle_is_explicit(handle))
}

#[cfg(test)]
mod tests;
