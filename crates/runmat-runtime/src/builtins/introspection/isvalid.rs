//! Runtime binding for canonical handle/listener validity query.
use crate::context::RuntimeContext;
use runmat_builtins::ISVALID_ERROR_INVALID_INPUT;
use runmat_macros::runtime_builtin;
use runmat_types::standard::HTML_VIEWER;
use runmat_value::Value;

#[runtime_builtin(
    name = "isvalid",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::introspection::isvalid"
)]
pub async fn isvalid_builtin(
    runtime: Option<RuntimeContext>,
    v: Value,
) -> crate::BuiltinResult<Value> {
    if !matches!(v, Value::HandleObject(_) | Value::Listener(_)) {
        return Err(
            crate::build_runtime_error(ISVALID_ERROR_INVALID_INPUT.message)
                .with_builtin("isvalid")
                .with_identifier(
                    ISVALID_ERROR_INVALID_INPUT
                        .identifier
                        .expect("isvalid error identifier"),
                )
                .build()
                .into(),
        );
    }
    match &v {
        #[cfg(not(target_arch = "wasm32"))]
        Value::HandleObject(handle)
            if handle.class_name == runmat_types::standard::MATLAB_PROJECT =>
        {
            Ok(Value::Bool(runtime.as_ref().is_some_and(|runtime| {
                runtime.matlab_project_inspection_is_live(handle)
            })))
        }
        Value::HandleObject(handle) if handle.class_name == HTML_VIEWER => {
            Ok(Value::Bool(runtime.as_ref().is_some_and(|runtime| {
                runtime.web_viewer_receiver_is_live(handle)
            })))
        }
        _ => crate::isvalid_builtin(v).await,
    }
}

#[cfg(test)]
mod tests;
