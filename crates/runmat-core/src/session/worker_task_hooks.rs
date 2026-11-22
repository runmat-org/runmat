//! Compile and explicitly invoke one admitted retained task hook. The worker
//! lifecycle separately decides whether and when a hook should run.

use std::{
    future::{poll_fn, Future},
    rc::Rc,
    task::Poll,
};

use runmat_execution::{ExecutableEntrypointKind, FunctionBindingOrigin};
use runmat_runtime::context::{
    RuntimeContext, RuntimeLanguagePolicy, SelectedAttachedTaskHook, WorkerTaskHook,
};
use runmat_types::{FunctionId, OperationParameterArity};

use crate::{ExecutableSource, ExecutableUnit, RunError, RunMatSession};

/// Single-use callback ticket with its exact source product and original
/// worker context. No file or function name is selected during invocation.
pub struct PreparedWorkerTaskHook {
    owner: SelectedAttachedTaskHook,
    runtime: RuntimeContext,
    unit: ExecutableUnit,
    function: FunctionId,
}

impl RunMatSession {
    /// Compile only the captured AttachedFiles source and its in-file
    /// definitions. No worker search path or installation default is probed.
    pub async fn prepare_attached_worker_task_hook(
        &mut self,
        runtime: &RuntimeContext,
        kind: WorkerTaskHook,
    ) -> Result<PreparedWorkerTaskHook, RunError> {
        let owner = runtime.select_attached_task_hook(kind).map_err(hook_error)?;
        self.prepare_selected_attached_worker_task_hook(runtime, owner).await
    }

    /// Compile the receipt already selected by the worker's precedence
    /// decision. No second path or name selection can replace that winner.
    #[doc(hidden)]
    pub async fn prepare_selected_attached_worker_task_hook(
        &mut self,
        runtime: &RuntimeContext,
        owner: SelectedAttachedTaskHook,
    ) -> Result<PreparedWorkerTaskHook, RunError> {
        if runtime.local_identity() != self.runtime_context.local_identity()
            || runtime.language_mode() != super::runtime_language_mode(self.compat_mode)
            || runtime.runmat_extensions_enabled() != self.compat_mode.allows_runmat_extensions()
            || runtime.top_level_await_enabled() != self.top_level_await_enabled
        {
            return Err(hook_error(
                "retained hook compiler does not match the selected worker session",
            ));
        }
        check_invocation(&owner, runtime, runtime)?;
        let source = owner.source(runtime).map_err(hook_error)?;
        let kind = source.kind;
        if source.logical_name != kind.file_name() {
            return Err(hook_error(
                "retained hook is not an exact explicit attachment",
            ));
        }
        let source = ExecutableSource::new(
            "worker-task-hook",
            &source.logical_name,
            source.text.as_ref(),
        );
        let result = self.compile_retained_worker_primary(source).await;
        check_invocation(&owner, runtime, runtime)?;
        let unit = result?;
        let name = kind.file_name().trim_end_matches(".m");
        let interface = unit.primary_function_interface(name).map_err(hook_error)?;
        if !matches!(interface.inputs.as_slice(), [input] if input.arity != OperationParameterArity::Variadic)
        {
            return Err(hook_error(
                "retained hook must admit the single task argument",
            ));
        }
        let identity = unit.entrypoint_identity(Some(name)).map_err(hook_error)?;
        if identity != unit.entrypoint_identity(None).map_err(hook_error)? {
            return Err(hook_error(
                "the hook must be the selected file's primary function",
            ));
        }
        let (ExecutableEntrypointKind::Function, Some(function)) = identity else {
            return Err(hook_error("retained hook is not a compiled function"));
        };
        let origin =
            FunctionBindingOrigin::from_revision(&unit.revision().program_revision, function)
                .map_err(|error| hook_error(error.to_string()))?;
        let function = unit
            .local_function_for_origin(origin)
            .map_err(hook_error)?
            .ok_or_else(|| hook_error("the compiled hook does not own its entrypoint"))?;
        Ok(PreparedWorkerTaskHook {
            owner,
            runtime: runtime.clone(),
            unit,
            function,
        })
    }
}

impl PreparedWorkerTaskHook {
    /// Invoke this exact compiler body once, on the original worker owner,
    /// passing the same typed task projection as getCurrentTask().
    pub async fn invoke(self, selected: &RuntimeContext) -> Result<(), RunError> {
        let Self {
            owner,
            runtime,
            unit,
            function,
        } = self;
        let check = || check_invocation(&owner, &runtime, selected);
        check()?;
        let task = runmat_runtime::parallel::current::task(&runtime);
        let ports = runtime
            .service_ports()
            .clone()
            .without_workspace()
            .without_base_workspace()
            .without_callable_artifacts()
            .without_foreign();
        let callable_runtime = unit
            .bind_runtime_sources(
                runtime
                    .clone()
                    .without_selected_graph_program()
                    .with_selected_native_route(None)
                    .with_service_ports(ports)
                    .with_child_program_revision(unit.revision().program_revision.clone())
                    .with_language_policy(RuntimeLanguagePolicy {
                        language_mode: runtime.language_mode(),
                        extensions_enabled: runtime.runmat_extensions_enabled(),
                        top_level_await_enabled: runtime.top_level_await_enabled(),
                        dynamic_eval_enabled: false,
                    }),
            )
            .map_err(hook_error)?;
        let bytecode = unit
            .runtime_bytecode(&callable_runtime)
            .map_err(hook_error)?;
        let diagnostic_runtime = callable_runtime.clone();
        let arguments = [task];
        let invoke = runmat_vm::invoke_semantic_function_value_in_context(
            function.0,
            &arguments,
            0,
            &bytecode.function_registry,
            callable_runtime,
        );
        let mut invoke = std::pin::pin!(invoke);
        poll_fn(|cx| {
            check()?;
            match invoke.as_mut().poll(cx) {
                Poll::Pending => Poll::Pending,
                Poll::Ready(result) => {
                    check()?;
                    Poll::Ready(result.map(|_| ()).map_err(|mut error| {
                        // Hook source ordinals are independent from the Graph
                        // caller's table. Preserve their presentation while
                        // this invocation still owns its source leases.
                        runmat_runtime::execution::preserve_source_call_stack_in_context(
                            &mut error,
                            &diagnostic_runtime,
                        );
                        for frame in &mut error.context.call_frames {
                            frame.source_id = None;
                            frame.source_owner = None;
                        }
                        RunError::Runtime(error)
                    }))
                }
            }
        })
        .await
    }
}

fn check_invocation(
    owner: &SelectedAttachedTaskHook,
    original: &RuntimeContext,
    selected: &RuntimeContext,
) -> Result<(), RunError> {
    if original.is_cancelled() || selected.is_cancelled() {
        return Err(runmat_runtime::execution::ExecutionServiceError::Cancelled
            .into_runtime_error_in_context(Some(original))
            .into());
    }
    owner.source(original).map_err(hook_error)?;
    owner.source(selected).map_err(hook_error)?;
    if !Rc::ptr_eq(original.execution(), selected.execution())
        || original.program_revision() != selected.program_revision()
    {
        return Err(hook_error(
            "retained hook cannot move to another worker invocation",
        ));
    }
    runmat_runtime::context::host_allocation::require_unbounded_workspace(
        Some(original),
        "task hook",
        "retained source compilation and execution do not yet have a finite allocation plan",
    )?;
    if let Some(host) = original.service_ports().host() {
        host.check_execution()?;
    }
    Ok(())
}

fn hook_error(message: impl Into<String>) -> RunError {
    runmat_runtime::build_runtime_error(message)
        .with_identifier("RunMat:WorkerTaskHook:SelectedCallable")
        .build()
        .into()
}
