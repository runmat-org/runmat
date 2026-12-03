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
mod tests {
    use super::*;
    use runmat_types::SourceId;
    use std::sync::Arc;

    #[test]
    fn localfunctions_without_source_is_exact_empty_cell_row() {
        let _current_guard = crate::source_context::replace_current_source_id(None);
        let value = dispatch_localfunctions(Vec::new()).expect("empty source result");
        let Value::Cell(cell) = value else {
            panic!("expected cell array");
        };
        assert_eq!(cell.rows, 1);
        assert_eq!(cell.cols, 0);
        assert!(cell.data().is_empty());
    }

    #[test]
    fn localfunctions_returns_current_source_bound_handles() {
        let _source_guard = crate::source_context::replace_source_catalog(vec![(
            SourceId(3),
            "/tmp/localfunctions.m".to_string(),
            "handles = localfunctions();".to_string(),
        )])
        .expect("localfunctions source catalog admission");
        let _current_guard = crate::source_context::replace_current_source_id(Some(SourceId(99)));
        let _active =
            crate::user_functions::push_active_semantic_function(10).expect("call-port scope");
        let _catalog_guard =
            crate::user_functions::install_source_function_catalog(Some(Arc::new(vec![
                crate::user_functions::SourceFunctionInfo {
                    source_text: None,
                    source_id: SourceId(3),
                    name: "main".into(),
                    function: 9,
                    role: runmat_types::FunctionSourceRole::Primary,
                    binding_origin: None,
                    source_file: None,
                    definition_owners: None,
                },
                crate::user_functions::SourceFunctionInfo {
                    source_text: None,
                    source_id: SourceId(3),
                    name: "first".into(),
                    function: 10,
                    role: runmat_types::FunctionSourceRole::Local,
                    binding_origin: None,
                    source_file: None,
                    definition_owners: None,
                },
                crate::user_functions::SourceFunctionInfo {
                    source_text: None,
                    source_id: SourceId(3),
                    name: "@anon0".into(),
                    function: 11,
                    role: runmat_types::FunctionSourceRole::Anonymous,
                    binding_origin: None,
                    source_file: None,
                    definition_owners: None,
                },
                crate::user_functions::SourceFunctionInfo {
                    source_text: None,
                    source_id: SourceId(4),
                    name: "other".into(),
                    function: 12,
                    role: runmat_types::FunctionSourceRole::Local,
                    binding_origin: None,
                    source_file: None,
                    definition_owners: None,
                },
            ])))
            .expect("call-port scope");

        let value = dispatch_localfunctions(Vec::new()).expect("localfunctions succeeds");
        let Value::Cell(cell) = value else {
            panic!("expected cell array");
        };
        assert_eq!(cell.data().len(), 1);
        assert!(matches!(
            &cell.data()[0],
            Value::BoundFunctionHandle(handle)
                if handle.name == "first"
                    && handle.function == 10
                    && handle.source_role == runmat_types::FunctionSourceRole::Local
        ));
    }

    #[test]
    fn retained_execution_group_excludes_primary_and_new_published_replacement() {
        let runtime = crate::context::RuntimeContext::new(std::rc::Rc::new(
            crate::execution::RuntimeExecutionService::new(),
        ));
        let _entry = runtime.enter();
        let _source_guard = crate::source_context::replace_source_catalog(vec![(
            SourceId(3),
            "/old/file.m".to_string(),
            "handles = localfunctions();".to_string(),
        )])
        .expect("retained localfunctions source admission");
        let _current_guard = crate::source_context::replace_current_source_id(Some(SourceId(3)));
        let owner = Arc::new(runmat_value::FunctionDefinitionOwner::default());
        let owners = Arc::new(vec![(10, Arc::clone(&owner))]);
        let local = crate::user_functions::SourceFunctionInfo {
            source_text: None,
            source_id: SourceId(3),
            name: "old_local".into(),
            function: 10,
            role: runmat_types::FunctionSourceRole::Local,
            binding_origin: None,
            source_file: Some("/old/file.m".into()),
            definition_owners: Some(owners),
        };
        let primary = crate::user_functions::SourceFunctionInfo {
            source_text: None,
            source_id: SourceId(3),
            name: "old_primary".into(),
            function: 9,
            role: runmat_types::FunctionSourceRole::Primary,
            binding_origin: None,
            source_file: Some("/old/file.m".into()),
            definition_owners: None,
        };
        let _published =
            crate::user_functions::install_source_function_catalog(Some(Arc::new(vec![
                crate::user_functions::SourceFunctionInfo {
                    source_text: None,
                    source_id: SourceId(3),
                    name: "replacement".into(),
                    function: 10,
                    role: runmat_types::FunctionSourceRole::Local,
                    binding_origin: None,
                    source_file: Some("/new/file.m".into()),
                    definition_owners: None,
                },
            ])))
            .expect("call-port scope");
        let selected_local = local.clone();
        let selected_group = vec![primary, local];
        let _selected = crate::user_functions::install_execution_source_resolver(Some(
            std::rc::Rc::new(crate::user_functions::ExecutionSourceFacts::new(
                std::rc::Rc::new(move |function| (function == 10).then(|| selected_local.clone())),
                std::rc::Rc::new(move |source| {
                    if source == SourceId(3) {
                        selected_group.clone()
                    } else {
                        Vec::new()
                    }
                }),
                std::rc::Rc::new(|_| None),
                std::rc::Rc::new(|_| None),
            )),
        ))
        .expect("call-port scope");
        let Value::Cell(cell) = dispatch_localfunctions(Vec::new()).expect("retained locals")
        else {
            panic!("cell result");
        };
        assert_eq!(cell.data().len(), 1);
        let Value::BoundFunctionHandle(handle) = &cell.data()[0] else {
            panic!("bound local");
        };
        assert_eq!(handle.name, "old_local");
        assert_eq!(handle.function, 10);
        assert_eq!(handle.source_file.as_deref(), Some("/old/file.m"));
        assert!(handle.authority.admits_local(&runtime.session_lease()));
    }

    #[test]
    fn file_shape_follows_the_first_code_line() {
        assert!(starts_with_function_definition(
            "% header\n%{\nblock\n%}\n\nfunction y = f(x)\ny = x;\nend"
        ));
        assert!(starts_with_function_definition("function f\nend"));
        assert!(!starts_with_function_definition(
            "y = f(1);\nfunction y = f(x)\ny = x;\nend"
        ));
        assert!(!starts_with_function_definition("functions = 1;"));
        assert!(!starts_with_function_definition("% only a comment"));
    }
}
