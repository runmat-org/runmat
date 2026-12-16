use runmat_builtins::LOCALFUNCTIONS_ERROR_TOO_MANY_INPUTS;
use runmat_value::{CellArray, Value};

#[cfg(test)]
pub(crate) fn dispatch_localfunctions(args: Vec<Value>) -> crate::BuiltinResult<Value> {
    dispatch_localfunctions_arguments(crate::call::FunctionArgumentView::from_slice(&args))
}

fn dispatch_localfunctions_arguments(
    args: crate::call::FunctionArgumentView<'_>,
) -> crate::BuiltinResult<Value> {
    if !args.is_empty() {
        return Err(crate::runtime_descriptor_error(
            "localfunctions",
            &LOCALFUNCTIONS_ERROR_TOO_MANY_INPUTS,
        ));
    }
    let source_id = match crate::user_functions::current_active_semantic_function() {
        Some(function) => {
            crate::user_functions::source_function_for(function).map(|info| info.source_id)
        }
        None => crate::source_context::current_source_info().and_then(|info| info.source_id),
    };
    let Some(source_id) = source_id else {
        return Ok(Value::Cell(CellArray::new(Vec::new(), 1, 0).map_err(
            |err| {
                crate::build_runtime_error(format!("localfunctions: {err}"))
                    .with_builtin("localfunctions")
                    .build()
            },
        )?));
    };
    let handles = local_functions_of(source_id)
        .into_iter()
        .map(crate::user_functions::bound_function_handle_from_source_info)
        .collect::<Vec<_>>();
    let len = handles.len();
    Ok(Value::Cell(CellArray::new(handles, 1, len).map_err(
        |err| {
            crate::build_runtime_error(format!("localfunctions: {err}"))
                .with_builtin("localfunctions")
                .build()
        },
    )?))
}

/// The local functions of one source file, as MATLAB's `localfunctions`
/// lists them: every top-level function of a script, and every top-level
/// function except the primary of a function file. A file's roles say this
/// directly. Functions submitted as text are all session-callable (role
/// `Primary`), so there the text's shape decides whether its first function
/// is the primary.
fn local_functions_of(
    source_id: runmat_types::SourceId,
) -> Vec<crate::user_functions::SourceFunctionInfo> {
    use runmat_types::FunctionSourceRole as Role;
    let mut functions = crate::user_functions::source_functions_for(source_id)
        .into_iter()
        .filter(|info| matches!(info.role, Role::Local | Role::Primary))
        .collect::<Vec<_>>();
    functions.sort_by_key(|info| info.function);
    if functions.iter().any(|info| info.role == Role::Local) {
        functions.retain(|info| info.role == Role::Local);
        return functions;
    }
    let function_file = crate::source_context::source_info(source_id)
        .is_some_and(|source| starts_with_function_definition(&source.text));
    if function_file && !functions.is_empty() {
        functions.remove(0);
    }
    for info in &mut functions {
        info.role = Role::Local;
    }
    functions
}

/// MATLAB treats a file as a function file when its first code (after blank
/// lines and comments) is a `function` definition; otherwise it is a script.
fn starts_with_function_definition(text: &str) -> bool {
    let mut block_comment_depth = 0usize;
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed == "%{" {
            block_comment_depth += 1;
            continue;
        }
        if block_comment_depth > 0 {
            if trimmed == "%}" {
                block_comment_depth -= 1;
            }
            continue;
        }
        if trimmed.is_empty() || trimmed.starts_with('%') {
            continue;
        }
        return trimmed.strip_prefix("function").is_some_and(|rest| {
            rest.is_empty() || !rest.starts_with(|c: char| c.is_alphanumeric() || c == '_')
        });
    }
    false
}

#[runmat_macros::runtime_builtin(
    name = "localfunctions",
    binding_variant = "default",
    builtin_path = "crate::builtins::introspection::localfunctions"
)]
pub fn localfunctions_builtin_registered(
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    dispatch_localfunctions_arguments(args.view())
}

#[cfg(test)]
mod tests;
