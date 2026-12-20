use super::*;
use crate::context::RuntimeContext;
use runmat_macros::runtime_builtin;

#[runtime_builtin(
    name = "rmprop",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::table::builtins"
)]
pub(crate) async fn rmprop_builtin(
    runtime: Option<RuntimeContext>,
    table: Value,
    names: Value,
) -> BuiltinResult<Value> {
    edit_custom_properties(runtime.as_ref(), table, names, None)
}

pub(crate) fn edit_custom_properties(
    runtime: Option<&RuntimeContext>,
    value: Value,
    names: Value,
    types: Option<&Value>,
) -> BuiltinResult<Value> {
    let op = if types.is_some() { "addprop" } else { "rmprop" };
    if crate::output_count::current_output_count_in(runtime).unwrap_or(1) > 1 {
        return Err(invalid_argument("expected at most one table result"));
    }
    crate::context::host_allocation::require_unbounded_workspace(
        runtime,
        op,
        "custom property editing requires an unrestricted workspace",
    )?;
    let mut table = into_table_object(value, op)?;
    let names = string_list(&names)?;
    validate_unique_names(&names)?;
    let types = types.map(string_list).transpose()?;
    if types
        .as_ref()
        .is_some_and(|scopes| scopes.len() != names.len())
    {
        return Err(invalid_argument("provide one property type per name"));
    }
    crate::builtins::table::object::custom::edit(runtime, &mut table, &names, types.as_deref())?;
    Ok(Value::Object(table))
}
