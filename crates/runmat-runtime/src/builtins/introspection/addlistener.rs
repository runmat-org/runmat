use runmat_macros::runtime_builtin;
use runmat_value::Value;

/// Registration is effectful even when its result is discarded.
#[runtime_builtin(
    name = "addlistener",
    binding_variant = "default",
    builtin_path = "crate::builtins::introspection::addlistener"
)]
pub async fn addlistener_builtin(
    target: Value,
    event_name: runmat_value::Utf8Text,
    rest: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    crate::output_count::validate_fixed_outputs(
        &runmat_builtins::ADDLISTENER_DESCRIPTOR,
        &runmat_builtins::ADDLISTENER_ERROR_OUTPUTS,
        "addlistener",
    )?;
    let name = event_name.as_str().to_owned();
    match rest.len() {
        1 => crate::addlistener_builtin(target, name, rest[0].clone()).await,
        2 => {
            let phase = match &rest[0] {
                Value::CharArray(chars) if chars.rows == 1 => chars.row_string(),
                Value::StringArray(array) if array.data().len() == 1 => {
                    array.data()[0].as_str().map(str::to_owned)
                }
                value => value.string_text().map(str::to_owned),
            }
            .ok_or_else(|| {
                crate::build_runtime_error("addlistener: expected a property event name").build()
            })?;
            crate::event_runtime::register_listener(target, name, Some(&phase), rest[1].clone())
        }
        _ => Err(crate::build_runtime_error("addlistener: expected three or four inputs").build()),
    }
}

#[runtime_builtin(
    name = "listener",
    binding_variant = "default",
    builtin_path = "crate::builtins::introspection::addlistener"
)]
pub async fn listener_builtin(
    target: Value,
    event_name: runmat_value::Utf8Text,
    rest: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<crate::execution::RootedValue> {
    let registration = addlistener_builtin(target, event_name, rest).await?;
    crate::event_runtime::standalone_listener(registration)
}
