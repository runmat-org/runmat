use super::*;
use runmat_macros::runtime_builtin;

#[runtime_builtin(
    name = "istabular",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::table::builtins"
)]
pub(crate) async fn istabular_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    value: Value,
) -> BuiltinResult<Value> {
    crate::output_count::validate_fixed_outputs(
        &runmat_builtins::ISTABULAR_DESCRIPTOR,
        &runmat_builtins::ISTABULAR_TOO_MANY_OUTPUTS,
        "istabular",
    )?;
    if let Value::Object(object) = &value {
        if object.is_class(runmat_types::standard::TALL) {
            return super::tall::istabular_tall(runtime.as_ref(), object);
        }
    }
    Ok(Value::Bool(is_table_value(&value)))
}

fn ensure_resident_predicate(value: &Value, caller: &'static str) -> BuiltinResult<()> {
    if matches!(value, Value::Object(object) if object.is_class(runmat_types::standard::TALL)) {
        return Err(crate::build_runtime_error(format!(
            "{caller}: tall predicates are not available; gather the value first"
        ))
        .with_builtin(caller)
        .with_identifier("RunMat:tall:PredicateUnsupported")
        .build()
        .into());
    }
    Ok(())
}

#[runtime_builtin(
    name = "istable",
    binding_variant = "default",
    builtin_path = "crate::builtins::table::builtins"
)]
pub(crate) async fn istable_builtin(value: Value) -> BuiltinResult<Value> {
    ensure_resident_predicate(&value, "istable")?;
    Ok(Value::Bool(matches!(
        value,
        Value::Object(ref object) if object.is_class(TABLE_CLASS)
    )))
}

#[runtime_builtin(
    name = "istimetable",
    binding_variant = "default",
    builtin_path = "crate::builtins::table::builtins"
)]
pub(crate) async fn istimetable_builtin(value: Value) -> BuiltinResult<Value> {
    ensure_resident_predicate(&value, "istimetable")?;
    Ok(Value::Bool(matches!(
        value,
        Value::Object(ref object) if object.is_class(TIMETABLE_CLASS)
    )))
}

#[runtime_builtin(
    name = "iscategorical",
    binding_variant = "default",
    builtin_path = "crate::builtins::table::builtins"
)]
pub(crate) async fn iscategorical_builtin(value: Value) -> BuiltinResult<Value> {
    Ok(Value::Bool(matches!(
        value,
        Value::Object(ref object) if object.is_class(CATEGORICAL_CLASS)
    )))
}

#[runtime_builtin(
    name = "isordinal",
    binding_variant = "default",
    builtin_path = "crate::builtins::table::builtins"
)]
pub(crate) async fn isordinal_builtin(value: Value) -> BuiltinResult<Value> {
    Ok(Value::Bool(matches!(
        value,
        Value::Object(ref object)
            if object.is_class(CATEGORICAL_CLASS)
                && matches!(object.properties().get("Ordinal"), Some(Value::Bool(true)))
    )))
}

#[cfg(test)]
mod tests;
