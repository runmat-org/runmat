//! One selected Script uses the existing Runtime fork, Base projection,
//! interpreter completion ticket and lifecycle host. No caller workspace or
//! source service is retained by this worker scope.
use super::super::worker_admission::ScriptWorkerPorts;
use super::*;
use runmat_runtime::context::{
    RuntimeLifecycleHost, RuntimeWorkspaceService, WorkerAttachmentsGuard,
};
use runmat_runtime::workspace::{
    BaseWorkspaceOwner, BaseWorkspaceProjectionService, BaseWorkspaceService,
    WorkspaceProjectionPublication,
};
use std::rc::Rc;

#[cfg(target_arch = "wasm32")]
use runmat_runtime::context::BrowserLocalTaskSupervisor as Supervisor;
#[cfg(not(target_arch = "wasm32"))]
use runmat_runtime::context::RuntimeLocalTaskSupervisor as Supervisor;

pub(super) struct ScriptWorkerHost {
    // Pending projection effects retire before the lifecycle and Base owner.
    publication: WorkspaceProjectionPublication,
    lifecycle: RuntimeLifecycleHost,
    // Native workers join the foreground driver. On Wasm the lifecycle
    // already owns the supervisor; the execution is polled directly.
    #[cfg(not(target_arch = "wasm32"))]
    supervisor: Rc<Supervisor>,
    projection: Rc<BaseWorkspaceProjectionService>,
    pub(super) runtime: RuntimeContext,
    _base: BaseRetirement,
    _attachments: Option<WorkerAttachmentsGuard>,
}

struct BaseRetirement {
    runtime: RuntimeContext,
    owner: BaseWorkspaceOwner,
}

impl Drop for BaseRetirement {
    fn drop(&mut self) {
        let _scope = self.runtime.enter();
        if let Err(error) = self.owner.close() {
            tracing::warn!(%error, "isolated Script Base close refused");
        }
    }
}

impl ScriptWorkerHost {
    pub(super) fn prepare(
        parent: &RuntimeContext,
        ports: ScriptWorkerPorts,
        local_job: Option<(runmat_execution::JobId, &str)>,
    ) -> Result<Self, runmat_runtime::RuntimeError> {
        let ScriptWorkerPorts {
            console,
            attachments,
        } = ports;
        let runtime = parent.fork_selected_script_worker()?;
        // Staged files get the Script's read-only filesystem grant. The empty
        // inventory has no files; it only certifies that no hook was attached.
        let attachments = attachments
            .map(|receipt| {
                if receipt.has_staged_root() {
                    runtime.enter_selected_script_attachments(receipt)
                } else {
                    Ok(runtime.enter_worker_attachments(Some(receipt)))
                }
            })
            .transpose()?;
        let runtime = match local_job {
            #[cfg(not(target_arch = "wasm32"))]
            Some((job, folder)) => {
                let services =
                    runmat_runtime::context::RuntimeSelectedLocalServices::for_local_job(
                        job,
                        std::path::PathBuf::from(folder),
                    )?;
                let ports = runtime
                    .service_ports()
                    .clone()
                    .with_selected_local_services(services);
                runtime.with_service_ports(ports)
            }
            #[cfg(target_arch = "wasm32")]
            Some(_) => {
                return Err(graph_error(
                    "a local batch job folder is not available in the browser",
                ))
            }
            None => runtime,
        };
        let owner = BaseWorkspaceOwner::new();
        let projection = Rc::new(BaseWorkspaceProjectionService::new_for_context(
            owner
                .begin_projection()
                .map_err(runmat_runtime::workspace::base_workspace_error_to_runtime)?,
            &runtime,
        ));
        let base = Rc::new(
            BaseWorkspaceService::new(owner.clone())
                .with_invocation_projection(Rc::clone(&projection))?,
        );
        #[cfg(not(target_arch = "wasm32"))]
        let supervisor = match parent.service_ports().local_tasks() {
            Some(port) => Rc::new(
                port.canonical_admission()
                    .ok_or_else(|| {
                        graph_error(
                            "Script worker requires the selected host's canonical local task owner",
                        )
                    })?
                    .child_scope_for(parent.local_identity())?,
            ),
            None => Rc::new(Supervisor::new()),
        };
        #[cfg(target_arch = "wasm32")]
        let supervisor = Rc::new(Supervisor::new());
        let ports = runtime
            .service_ports()
            .clone()
            .with_workspace(projection.clone())
            .with_base_workspace(base)
            .with_local_tasks(supervisor.submission_port(runtime.local_identity()));
        let ports = match console {
            Some(console) => ports.with_host(console),
            None => ports,
        };
        // The worker session's own spmd, distributed and collective owners
        // run the job's spmd blocks: on the job's pool, or on this worker
        // alone when the job has none. No caller state reaches them.
        let parent_ports = parent.service_ports();
        let ports = match parent_ports.spmd() {
            Some(spmd) => ports.with_spmd(Rc::clone(spmd)),
            None => ports,
        };
        let ports = match parent_ports.distributed() {
            Some(distributed) => ports.with_distributed(Rc::clone(distributed)),
            None => ports,
        };
        let ports = match parent_ports.collective() {
            Some(collective) => ports.with_collective(Rc::clone(collective)),
            None => ports,
        };
        let runtime = runtime.with_service_ports(ports);
        let publication = projection.terminal_publication(&runtime)?;
        let lifecycle = RuntimeLifecycleHost::new(&runtime, Rc::clone(&supervisor))?;
        Ok(Self {
            publication,
            lifecycle,
            #[cfg(not(target_arch = "wasm32"))]
            supervisor,
            projection,
            _base: BaseRetirement {
                runtime: runtime.clone(),
                owner,
            },
            _attachments: attachments,
            runtime,
        })
    }

    /// Run the Script, then `finish` (the job's taskFinish hook) after a
    /// successful Script and before this worker retires its workspace. The
    /// Script worker Runtime still holds the job's attached hook inventory
    /// then; it is released with this host.
    pub(super) async fn execute<F, Fut>(
        mut self: Box<Self>,
        admitted: &ArchiveAdmittedGraphExecutionRequest,
        selected: &SelectedWorkerGraph,
        runtime: &RuntimeContext,
        values: RootedValues,
        finish: F,
    ) -> ProgramExecutionResponse
    where
        F: FnOnce() -> Fut,
        Fut: Future<Output = Result<(), runmat_runtime::RuntimeError>>,
    {
        #[cfg(not(target_arch = "wasm32"))]
        let supervisor = Rc::clone(&self.supervisor);
        let execution = async {
            let result = self.execute_body(admitted, selected, runtime, values).await;
            let result = if matches!(result, ProgramExecutionResponse::GraphSuccess { .. }) {
                match finish().await {
                    Ok(()) => result,
                    Err(error) => graph_runtime_failure_response(error, runtime, selected),
                }
            } else {
                result
            };
            match self.lifecycle.retire_workspace_and_drain(runtime).await {
                Ok(()) => result,
                Err(error)
                    if matches!(
                        &result,
                        ProgramExecutionResponse::Failure { .. }
                            | ProgramExecutionResponse::RuntimeFailure { .. }
                    ) =>
                {
                    tracing::warn!(%error, "Script cleanup failed after original worker failure");
                    result
                }
                Err(error) => graph_runtime_failure_response(error, runtime, selected),
            }
        };
        #[cfg(not(target_arch = "wasm32"))]
        let response = match supervisor.participate_foreground(execution).await {
            Ok(response) => response,
            Err(error) => graph_runtime_failure_response(error, runtime, selected),
        };
        #[cfg(target_arch = "wasm32")]
        let response = execution.await;
        self.lifecycle.force_close();
        response
    }

    async fn execute_body(
        &mut self,
        admitted: &ArchiveAdmittedGraphExecutionRequest,
        selected: &SelectedWorkerGraph,
        runtime: &RuntimeContext,
        values: RootedValues,
    ) -> ProgramExecutionResponse {
        let request = admitted.request();
        let result = async {
            let input =
                runmat_runtime::execution::RootedNamedWorkspace::from_rooted_struct_in_context(
                    values, runtime,
                )
                .map_err(|error| error.into_runtime_error_in_context(Some(runtime)))?;
            let target = self
                .projection
                .clone()
                .capture_dynamic_workspace_target_with_context(runtime)?
                .ok_or_else(|| graph_error("Script worker Base did not issue input completion"))?;
            input.apply_to_target_in_context(runtime, &target)?;
            drop(target);
            drop(input);
            let primary = selected
                .units
                .first()
                .ok_or_else(|| graph_error("Script worker has no selected primary"))?;
            let bytecode = primary.bytecode();
            let layout = &bytecode
                .layout
                .as_ref()
                .ok_or_else(|| graph_error("Script worker bytecode has no admitted layout"))?
                .entrypoints;
            if layout.len() != 1 {
                return Err(graph_error(
                    "Script worker requires one admitted entrypoint layout",
                ));
            }
            let entry = layout
                .values()
                .next()
                .ok_or_else(|| graph_error("Script worker layout is absent"))?;
            let mut names = std::collections::HashMap::new();
            for export in &entry.exports {
                if export.slot.0 >= bytecode.var_count
                    || names.insert(export.name.clone(), export.slot.0).is_some()
                {
                    return Err(graph_error(
                        "Script workspace export layout is inconsistent",
                    ));
                }
            }
            for slot in &bytecode.initially_unassigned_slots {
                if let Some(name) = bytecode.var_names.get(slot) {
                    if names.get(name).is_some_and(|prior| prior != slot) {
                        return Err(graph_error(
                            "Script dynamic workspace slot conflicts with its export",
                        ));
                    }
                    names.insert(name.clone(), *slot);
                }
            }
            let generation = self
                .projection
                .capture_workspace_generation_with_context(runtime)?
                .ok_or_else(|| graph_error("Script worker input generation is absent"))?;
            let assigned = names
                .keys()
                .filter(|name| generation.read_lease(name.as_str()).is_some())
                .cloned()
                .collect();
            let initial = crate::interpreter::vars::InterpreterVars::from_workspace_generation(
                runtime,
                &generation,
                names.iter().map(|(name, slot)| (name.as_str(), *slot)),
                bytecode.var_count,
            )?;
            let admission = crate::runtime::workspace::workspace_admission(names, assigned);
            let completion = crate::interpret_workspace(
                bytecode,
                initial,
                Some("<batch-script>"),
                runtime.clone(),
                Some(admission),
                None,
            )
            .await;
            let run_result = completion.outcome;
            // The selected child frame and its exact completion retire before
            // the existing projection's terminal publication. Never replay
            // register values or replace the namespace from a slot snapshot.
            drop(completion.workspace);
            drop(generation);
            let publication = self.publication.publish_pending();
            match run_result {
                Err(error) => {
                    let _ = publication;
                    return Err(error);
                }
                Ok(outcome) => {
                    drop(outcome);
                    publication?;
                }
            }
            let view = self
                .projection
                .clone()
                .capture_dynamic_workspace_target_with_context(runtime)?
                .ok_or_else(|| graph_error("Script worker result generation is absent"))?
                .into_read_view();
            let (prepared, _) =
                runmat_runtime::execution::value_codec::prepare_named_workspace_graph(
                    &view,
                    runtime,
                    &selected.issuer,
                    ValueLimits::default(),
                )
                .map_err(|error| transfer_runtime_error(runtime, error))?;
            let graph = finish_result_graph(prepared, selected).map_err(|error| match error {
                TransferFailure::Codec(error) => transfer_runtime_error(runtime, error),
                TransferFailure::Selection(message) => graph_error(message),
            })?;
            crate::validate_script_workspace_names(
                runtime,
                &graph,
                request
                    .recipe
                    .program_revision
                    .environment()
                    .compatibility_mode,
                ValueLimits::default(),
            )?;
            let response = ProgramExecutionResponse::GraphSuccess { graph };
            admitted.validate_response(&response).map_err(|error| {
                graph_error(format!(
                    "Script result violates its named output contract: {error}"
                ))
            })?;
            Ok(response)
        }
        .await;
        match result {
            Ok(response) => response,
            Err(error) => graph_runtime_failure_response(error, runtime, selected),
        }
    }
}

pub(super) fn transfer_runtime_error(
    runtime: &RuntimeContext,
    error: runmat_runtime::execution::value_codec::ValueCodecError,
) -> runmat_runtime::RuntimeError {
    match error {
        runmat_runtime::execution::value_codec::ValueCodecError::Allocation { source, .. } => {
            runmat_runtime::execution::ExecutionServiceError::HostAllocation(source)
                .into_runtime_error_in_context(Some(runtime))
        }
        error => runmat_runtime::build_runtime_error(error.to_string())
            .with_source(error)
            .build(),
    }
}
