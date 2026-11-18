//! Language admission is separate from bounded graph field validation.
use runmat_execution::value::{PayloadGraph, ValueLimits};
use runmat_execution::LanguageCompatibilityMode;

pub fn validate_script_workspace_names(
    runtime: &runmat_runtime::context::RuntimeContext,
    graph: &PayloadGraph,
    mode: LanguageCompatibilityMode,
    limits: ValueLimits,
) -> Result<(), runmat_runtime::RuntimeError> {
    runmat_runtime::context::host_allocation::require_unbounded_workspace(
        Some(runtime),
        "batch",
        "script workspace language validation requires admitted parser control storage",
    )?;
    let invalid = |message: String| {
        runmat_runtime::build_runtime_error(message)
            .with_identifier("RunMat:batch:InvalidWorkspaceName")
            .build()
    };
    let fields = graph
        .named_workspace_fields(limits)
        .map_err(|error| invalid(error.to_string()))?;
    let options = runmat_parser::ParserOptions::new(match mode {
        LanguageCompatibilityMode::RunMat => runmat_parser::CompatMode::RunMat,
        LanguageCompatibilityMode::Matlab => runmat_parser::CompatMode::Matlab,
        LanguageCompatibilityMode::Strict => runmat_parser::CompatMode::Strict,
    });
    for field in fields {
        if !runmat_parser::is_binding_identifier(&field.name, options)
            || (mode != LanguageCompatibilityMode::RunMat
                && !runmat_runtime::builtins::common::identifiers::is_valid_varname(&field.name))
        {
            return Err(invalid(
                "script workspace contains a name rejected by its selected source language".into(),
            ));
        }
    }
    Ok(())
}
