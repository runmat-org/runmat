//! MATLAB-compatible `clear` builtin for workspace variables.

use runmat_macros::runtime_builtin;
use runmat_value::{Tensor, Value};

use crate::{build_runtime_error, workspace, BuiltinResult};

#[runtime_builtin(
    name = "clear",
    binding_variant = "default",
    builtin_path = "crate::builtins::introspection::clear"
)]
async fn clear_builtin(args: crate::call::BuiltinArguments) -> BuiltinResult<Value> {
    if args.is_empty() {
        let detached = workspace::try_detach_selected(&workspace::WorkspaceDetachSelection::All)
            .map_err(clear_flow)?;
        cleanup_workspace_values(&detached).await?;
        return Ok(empty_return_value());
    }

    let mut names = Vec::new();
    for arg in &args {
        collect_clear_targets(arg, &mut names)?;
    }

    for name in names {
        if name.is_empty() {
            continue;
        }
        if let Some(value) = workspace::try_lookup(&name).map_err(clear_flow)? {
            drop(value);
            let detached =
                workspace::try_detach_selected(&workspace::WorkspaceDetachSelection::Names(vec![
                    name.clone(),
                ]))
                .map_err(clear_flow)?;
            cleanup_workspace_values(&detached).await?;
            continue;
        }
        match ClearDirective::decode(name) {
            ClearDirective::All => {
                let detached =
                    workspace::try_detach_selected(&workspace::WorkspaceDetachSelection::All)
                        .map_err(clear_flow)?;
                cleanup_workspace_values(&detached).await?;
                clear_dynamic_functions(crate::user_functions::DynamicFunctionClearRequest::All)
                    .await?;
            }
            ClearDirective::Variables => {
                let detached =
                    workspace::try_detach_selected(&workspace::WorkspaceDetachSelection::All)
                        .map_err(clear_flow)?;
                cleanup_workspace_values(&detached).await?;
            }
            ClearDirective::Functions => {
                clear_dynamic_functions(crate::user_functions::DynamicFunctionClearRequest::All)
                    .await?
            }
            ClearDirective::NativeExtensions => {
                clear_dynamic_functions(
                    crate::user_functions::DynamicFunctionClearRequest::NativeExtensions,
                )
                .await?
            }
            ClearDirective::Named(name) => {
                clear_dynamic_functions(crate::user_functions::DynamicFunctionClearRequest::Named(
                    name,
                ))
                .await?
            }
        }
    }

    Ok(empty_return_value())
}

enum ClearDirective {
    All,
    Variables,
    Functions,
    NativeExtensions,
    Named(String),
}

impl ClearDirective {
    fn decode(name: String) -> Self {
        match name.to_ascii_lowercase().as_str() {
            "all" => Self::All,
            "variables" => Self::Variables,
            "functions" => Self::Functions,
            "mex" => Self::NativeExtensions,
            _ => Self::Named(name),
        }
    }
}

async fn clear_dynamic_functions(
    request: crate::user_functions::DynamicFunctionClearRequest,
) -> BuiltinResult<()> {
    match crate::user_functions::try_clear_dynamic_functions(request).await {
        Some(result) => result,
        None => Ok(()),
    }
}

async fn cleanup_workspace_values(
    detached: &workspace::DetachedWorkspaceValues,
) -> BuiltinResult<()> {
    crate::builtins::introspection::on_cleanup::run_cleanup_after_detach(detached).await
}

fn clear_error(message: impl Into<String>) -> crate::RuntimeError {
    build_runtime_error(message).with_builtin("clear").build()
}

fn clear_flow(mut error: crate::RuntimeError) -> crate::RuntimeError {
    error.context = error.context.with_builtin("clear");
    error
}

fn collect_clear_targets(arg: &Value, out: &mut Vec<String>) -> BuiltinResult<()> {
    match arg {
        Value::String(runmat_value::StringElement::Text(text)) => {
            out.push(text.trim().to_string());
            Ok(())
        }
        Value::CharArray(chars) => {
            if chars.rows > 1 {
                return Err(clear_error(
                    "clear: character array inputs must be a row vector or scalar text value",
                ));
            }
            out.push(
                super::text::decode_utf16_with_error(chars.data(), || {
                    clear_error("clear: character input is not valid UTF-16 text")
                })?
                .trim()
                .to_string(),
            );
            Ok(())
        }
        Value::StringArray(array) if array.data().iter().all(|text| !text.is_missing()) => {
            for text in array.data() {
                out.push(
                    text.as_str()
                        .expect("checked nonmissing string")
                        .trim()
                        .to_string(),
                );
            }
            Ok(())
        }
        _ => Err(clear_error(
            "clear: expected variable names as character vectors or string scalars",
        )),
    }
}

fn empty_return_value() -> Value {
    Value::Tensor(Tensor::zeros(vec![0, 0]))
}

#[cfg(test)]
mod tests;
