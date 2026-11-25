//! Explicit host preparation shares the session's source and workspace owners.
use super::*;
use crate::RunMatSession;
use runmat_runtime::execution::RootedNamedWorkspace;
use runmat_value::Value;

impl RunMatSession {
    /// Return the original session context for an explicitly selected host.
    /// This grants no worker capability and invents no program revision.
    pub fn selected_script_host_context(&self) -> Result<RuntimeContext, RuntimeError> {
        runmat_runtime::context::host_allocation::require_unbounded_workspace(
            Some(&self.runtime_context),
            "selected Script host",
            "source preparation and native job transport require unrestricted workspace",
        )?;
        self.configure_runtime_context();
        Ok(self.runtime_context.clone())
    }

    /// Freeze one actual selected file and the caller's immutable base view.
    /// The capture does not publish definitions or enable language submission.
    pub async fn capture_script_for_selected_host(
        &self,
        script: &Value,
    ) -> Result<runmat_vm::SelectedScriptWorkspaceCapture, RuntimeError> {
        let runtime = self.selected_script_host_context()?;
        runmat_vm::check_dynamic_workspace_source_policy(&runtime, "batch")?;
        self.configure_dynamic_function_services();
        self.source_evaluator
            .capture_script_for_runtime(
                &runtime,
                script,
                None,
                self.source_evaluator.current_generation(),
                self.source_evaluator.dynamic_admission_port(),
            )
            .await
    }

    /// Merge original-caller named data through a fresh completion target.
    /// Compiler ingress already reconciles the canonical base before the next
    /// statement; loading does not maintain a second binding or value store.
    pub fn load_selected_script_workspace(
        &mut self,
        values: &RootedNamedWorkspace,
    ) -> Result<(), RuntimeError> {
        let runtime = self.selected_script_host_context()?;
        let target = runtime
            .service_ports()
            .require_workspace("selected Script caller load")
            .map_err(runmat_runtime::context::RuntimeCapabilityError::into_runtime_error)?
            .clone()
            .capture_dynamic_workspace_target_with_context(&runtime)?
            .ok_or_else(|| {
                build_runtime_error("selected Script host has no base workspace").build()
            })?;
        values.apply_to_target_in_context(&runtime, &target)?;
        self.workspace_preview_tokens.clear();
        Ok(())
    }
}

impl SessionSourceEvaluator {
    pub(super) fn capture_batch_for_service<'a>(
        self: Rc<Self>,
        runtime: &'a RuntimeContext,
        script: &'a Value,
        explicit_workspace: Option<&'a Value>,
        generation: Rc<FunctionRegistryGeneration>,
        admission: runmat_vm::DynamicEvalAdmissionPort,
    ) -> Result<
        runmat_runtime::execution::RuntimeContinuationFuture<
            'a,
            Box<dyn runmat_runtime::execution::SelectedScriptSubmission>,
        >,
        RuntimeError,
    > {
        self.ensure_runtime_owner(runtime)?;
        runmat_vm::check_dynamic_workspace_source_policy(runtime, "batch")?;
        runmat_runtime::context::host_allocation::require_unbounded_workspace(
            Some(runtime),
            "batch",
            "Script source and graph capture require unrestricted workspace",
        )?;
        let explicit_root = explicit_workspace
            .map(|value| {
                runmat_runtime::execution::RootedValueLease::for_values_iterator_in_context(
                    std::iter::once(value),
                    runtime,
                )
            })
            .transpose()?;
        runmat_runtime::execution::admit_native_hostcall_with_contextual_error(
            runtime,
            move || async move {
                let _explicit_root = explicit_root;
                let capture = self
                    .capture_script_for_runtime(
                        runtime,
                        script,
                        explicit_workspace,
                        generation,
                        admission,
                    )
                    .await?;
                runmat_runtime::context::host_allocation::require_unbounded_workspace(
                    Some(runtime),
                    "batch",
                    "Script capture transfer requires unrestricted workspace",
                )?;
                Ok(Box::new(capture)
                    as Box<
                        dyn runmat_runtime::execution::SelectedScriptSubmission,
                    >)
            },
        )
    }

    pub(super) async fn capture_script_for_runtime(
        &self,
        runtime: &RuntimeContext,
        script: &Value,
        explicit_workspace: Option<&Value>,
        generation: Rc<FunctionRegistryGeneration>,
        admission: runmat_vm::DynamicEvalAdmissionPort,
    ) -> Result<runmat_vm::SelectedScriptWorkspaceCapture, RuntimeError> {
        self.ensure_runtime_owner(runtime)?;
        runmat_vm::check_dynamic_workspace_source_policy(runtime, "batch")?;
        runmat_runtime::context::host_allocation::require_unbounded_workspace(
            Some(runtime),
            "batch",
            "Script source and graph capture require unrestricted workspace",
        )?;
        if !Rc::ptr_eq(&generation, &self.current_generation()) {
            return Err(build_runtime_error(
                "selected Script caller generation is no longer current",
            )
            .with_identifier("RunMat:batch:ScriptCaptureUnavailable")
            .build());
        }
        let epoch = generation.epoch();
        let workspace = runtime
            .service_ports()
            .require_workspace("selected Script caller snapshot")
            .map_err(runmat_runtime::context::RuntimeCapabilityError::into_runtime_error)?
            .clone();
        workspace.ensure_effect_authority_with_context(runtime)?;
        let view = if explicit_workspace.is_none() {
            Some(
                workspace
                    .clone()
                    .capture_named_workspace_read_view_with_context(runtime)?
                    .ok_or_else(|| {
                        build_runtime_error(
                            "current caller has no retained named workspace capture",
                        )
                        .with_identifier("RunMat:batch:ScriptCaptureUnavailable")
                        .build()
                    })?,
            )
        } else {
            None
        };
        let issuer =
            runmat_runtime::execution::value_codec::GraphSourceIssuer::capture_session(runtime);
        let limits = runmat_execution::value::ValueLimits::default();
        let inputs = match explicit_workspace {
            Some(value) => {
                runmat_runtime::execution::value_codec::prepare_explicit_batch_script_inputs(
                    value, runtime, &issuer, limits,
                )
            }
            None => runmat_runtime::execution::value_codec::prepare_batch_script_inputs(
                view.as_ref().expect("caller view"),
                runtime,
                &issuer,
                limits,
            ),
        }
        .map_err(|error| super::dynamic_admission::script_snapshot_error(runtime, error))?;
        let selected =
            runmat_runtime::builtins::io::repl_fs::run::resolve_selected_batch_source_in_context(
                runtime, script,
            )
            .await?;
        runmat_vm::check_dynamic_workspace_source_policy(runtime, "batch")?;
        workspace.ensure_effect_authority_with_context(runtime)?;
        if !Rc::ptr_eq(&generation, &self.current_generation()) || !generation.matches_epoch(&epoch)
        {
            return Err(build_runtime_error(
                "selected Script caller generation changed during source selection",
            )
            .with_identifier("RunMat:batch:ScriptCaptureUnavailable")
            .build());
        }
        // The Script's user functions travel with it, as a Function job's
        // callable does: each unresolved call is observed on this runtime's
        // path (the job path) and selected by the shared no-invoke loader. Loading may
        // publish those definitions; the caller's own state is checked above.
        // The Script compiles without the session's functions, so no
        // definition the client has loaded binds a call before the job path
        // is searched.
        let job_registry = runmat_vm::FunctionRegistry::default();
        let bindings = inputs
            .binding_names()
            .map(|(name, slot)| (name.to_owned(), slot))
            .collect();
        let sources = runmat_vm::select_script_sources(
            "run",
            &selected.source().text,
            &bindings,
            &job_registry,
            Some(selected.lease().source_ref()),
            runtime,
            &admission,
        )
        .await?;
        runmat_vm::check_dynamic_workspace_source_policy(runtime, "batch")?;
        admission.freeze_prepared_script_workspace(
            runtime,
            &selected,
            selected.revision(),
            inputs,
            &job_registry,
            sources,
            runmat_execution::value::ValueLimits::default(),
        )
    }
}
