//! MATLAB-compatible `clearvars` builtin for workspace variables.

use std::collections::HashSet;

use runmat_macros::runtime_builtin;
use runmat_value::{Tensor, Value};

use crate::{build_runtime_error, workspace, BuiltinResult};

#[runtime_builtin(
    name = "clearvars",
    binding_variant = "default",
    builtin_path = "crate::builtins::introspection::clearvars"
)]
async fn clearvars_builtin(args: crate::call::BuiltinArguments) -> BuiltinResult<Value> {
    if args.is_empty() {
        let detached = workspace::try_detach_selected(&workspace::WorkspaceDetachSelection::All)
            .map_err(clearvars_flow)?;
        cleanup_workspace_values(&detached).await?;
        return Ok(empty_return_value());
    }

    let mut words = Vec::new();
    for arg in &args {
        collect_clearvars_words(arg, &mut words)?;
    }

    let mut targets = Vec::new();
    let mut exclusions = Vec::new();
    let mut saw_except = false;
    for word in words {
        match ClearvarsWord::decode(word)? {
            ClearvarsWord::Empty => {}
            ClearvarsWord::Except => {
                if saw_except {
                    return Err(clearvars_error("clearvars: duplicate -except option"));
                }
                saw_except = true;
            }
            ClearvarsWord::Name(name) if saw_except => exclusions.push(name),
            ClearvarsWord::Name(name) => targets.push(name),
        }
    }

    if saw_except {
        if exclusions.is_empty() {
            return Err(clearvars_error(
                "clearvars: -except requires at least one variable name",
            ));
        }
        clear_except(&targets, &exclusions).await?;
    } else {
        let detached =
            workspace::try_detach_selected(&workspace::WorkspaceDetachSelection::Names(targets))
                .map_err(clearvars_flow)?;
        cleanup_workspace_values(&detached).await?;
    }

    Ok(empty_return_value())
}

enum ClearvarsWord {
    Empty,
    Except,
    Name(String),
}

impl ClearvarsWord {
    fn decode(word: String) -> BuiltinResult<Self> {
        let name = word.trim();
        if name.is_empty() {
            return Ok(Self::Empty);
        }
        if name.eq_ignore_ascii_case("-except") {
            return Ok(Self::Except);
        }
        if name.starts_with('-') {
            return Err(clearvars_error(format!(
                "clearvars: unsupported option '{name}'"
            )));
        }
        Ok(Self::Name(name.to_string()))
    }
}

async fn clear_except(targets: &[String], exclusions: &[String]) -> BuiltinResult<()> {
    let keep: HashSet<&str> = exclusions.iter().map(String::as_str).collect();
    if targets.is_empty() {
        let detached = workspace::try_detach_selected(
            &workspace::WorkspaceDetachSelection::Except(exclusions.to_vec()),
        )
        .map_err(clearvars_flow)?;
        cleanup_workspace_values(&detached).await?;
    } else {
        let names = targets
            .iter()
            .filter(|name| !keep.contains(name.as_str()))
            .cloned()
            .collect();
        let detached =
            workspace::try_detach_selected(&workspace::WorkspaceDetachSelection::Names(names))
                .map_err(clearvars_flow)?;
        cleanup_workspace_values(&detached).await?;
    }
    Ok(())
}

async fn cleanup_workspace_values(
    detached: &workspace::DetachedWorkspaceValues,
) -> BuiltinResult<()> {
    crate::builtins::introspection::on_cleanup::run_cleanup_after_detach(detached).await
}

fn clearvars_error(message: impl Into<String>) -> crate::RuntimeError {
    build_runtime_error(message)
        .with_builtin("clearvars")
        .build()
}

fn clearvars_flow(mut error: crate::RuntimeError) -> crate::RuntimeError {
    error.context = error.context.with_builtin("clearvars");
    error
}

fn collect_clearvars_words(arg: &Value, out: &mut Vec<String>) -> BuiltinResult<()> {
    match arg {
        Value::String(runmat_value::StringElement::Text(text)) => {
            out.push(text.trim().to_string());
            Ok(())
        }
        Value::CharArray(chars) => {
            if chars.rows > 1 {
                return Err(clearvars_error(
                    "clearvars: character array inputs must be a row vector or scalar text value",
                ));
            }
            out.push(
                super::text::decode_utf16_with_error(chars.data(), || {
                    clearvars_error("clearvars: character input is not valid UTF-16 text")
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
        _ => Err(clearvars_error(
            "clearvars: expected variable names as character vectors or string scalars",
        )),
    }
}

fn empty_return_value() -> Value {
    Value::Tensor(Tensor::zeros(vec![0, 0]))
}

#[cfg(test)]
mod tests;
