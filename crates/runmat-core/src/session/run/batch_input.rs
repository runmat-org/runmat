//! Resolve the bare-name form of a CLI startup statement.
use super::*;
use crate::abi::{CapturedPathSource, ExecutionOutcome, SourceInput};
use runmat_parser::{is_binding_identifier, parse_with_options, CompatMode, ParserOptions, Stmt};
use runmat_runtime::{
    builtins::io::repl_fs::run::try_resolve_run_source, context::RuntimeContext, BuiltinResult,
};

pub(super) struct NamedSource {
    pub input: SourceInput,
    pub function: Option<String>,
}

pub(super) async fn resolve(
    runtime: &RuntimeContext,
    input: &SourceInput,
    compatibility: CompatMode,
) -> BuiltinResult<Option<NamedSource>> {
    let SourceInput::Text { text, .. } = input else {
        return Ok(None);
    };
    let stem = text.trim();
    let options = ParserOptions::new(compatibility);
    if !is_binding_identifier(stem, options) {
        return Ok(None);
    }
    let Some(source) = runtime
        .cpu_cooperation()
        .await_cancellable(runtime.scope(try_resolve_run_source(stem)))
        .await
        .map_err(|source| source.into_runtime_error())??
    else {
        // A builtin can also be called without parentheses. If the filesystem
        // has no candidate, keep the original statement and its diagnostics.
        return Ok(None);
    };
    let function = primary_function(&source.text, options);
    Ok(Some(NamedSource {
        input: SourceInput::CapturedPath(CapturedPathSource::new(
            source.display_name,
            source.path.to_string_lossy().into_owned(),
            source.text,
        )),
        function,
    }))
}

pub(super) fn primary_function(text: &str, options: ParserOptions) -> Option<String> {
    if !text.contains("function") {
        return None;
    }
    match parse_with_options(text, options)
        .ok()
        .and_then(|program| program.body.into_iter().next())
    {
        Some(Stmt::Function { name, .. }) => Some(name),
        _ => None,
    }
}

impl RunMatSession {
    pub(super) async fn run_batch_function(
        &mut self,
        source: &str,
        function: String,
        arguments: Vec<String>,
    ) -> Result<runmat_runtime::execution::RootedResult<ExecutionOutcome>, RunError> {
        self.runtime_context = self.runtime_context.clone().with_fresh_plot_receipts();
        self.configure_runtime_context();
        let runtime = self.runtime_context.clone();
        runtime
            .scope(async {
                let source = self.canonical_interactive_source(source)?;
                let source = match (
                    self.project_handoff.is_none(),
                    self.current_source_fullpath_name(),
                ) {
                    (true, Some(path)) => crate::ExecutableSource::frozen(
                        source.owner_identity,
                        source.relative_path,
                        path,
                        source.text,
                    ),
                    _ => source,
                };
                let unit = runtime
                    .cpu_cooperation()
                    .await_cancellable(self.compile_executable_unit(source, None))
                    .await
                    .map_err(|source| RunError::Runtime(source.into_runtime_error()))??;
                runmat_runtime::console::reset_thread_buffer();
                runmat_runtime::warning_store::reset();
                runmat_runtime::plotting_hooks::reset_recent_figures();
                let start = Instant::now();
                let control =
                    crate::InvocationControl::default().with_cancellation(runtime.cancellation());
                let error = match self
                    .invoke_executable(
                        &unit,
                        crate::ProcedureInvocation::function(
                            function,
                            arguments
                                .iter()
                                .map(|arg| {
                                    runmat_value::Value::CharArray(
                                        runmat_value::CharArray::new_row(arg),
                                    )
                                })
                                .collect(),
                        ),
                        &control,
                    )
                    .await
                {
                    Ok(_) => None,
                    Err(RunError::Runtime(error)) => Some(error),
                    Err(error) => return Err(error),
                };
                let diagnostics = self.command_diagnostics(&runtime, error, false)?;
                runmat_runtime::execution::RootedResult::new(ExecutionOutcome {
                    streams: runmat_runtime::console::take_thread_buffer(),
                    diagnostics,
                    execution_time_ms: start.elapsed().as_millis() as u64,
                    figures_touched: runmat_runtime::plotting_hooks::take_recent_figures(),
                    ..ExecutionOutcome::default()
                })
                .map_err(|error| RunError::Runtime(error.into_runtime_error()))
            })
            .await
    }
}
