//! One selected Graph admission shared by host install, dispatch, and cleanup.

use super::*;
use runmat_execution::value::ValueLimits;
use runmat_execution::{JobId, ProgramExecutionAssignment};
use runmat_execution_artifact::{AdmittedGraphUnitBundle, ArchiveAdmittedGraphExecutionRequest};
use runmat_runtime::context::{
    ProgramExecutionJobGuard, RuntimeContext, SelectedAttachedTaskHook, WorkerTaskHook,
};
use std::future::Future;
use std::pin::Pin;
#[path = "prepared/script.rs"]
mod script;
use script::ScriptWorkerHost;

/// A single-use selected graph. Its V3/source/class admission is never repeated
/// after the foreign host has begun installing unit-local adapters.
pub struct PreparedSelectedGraph {
    admitted: ArchiveAdmittedGraphExecutionRequest,
    selected: SelectedWorkerGraph,
    runtime: RuntimeContext,
    script_host: Option<Box<ScriptWorkerHost>>,
}

/// Short-lived exact contexts for unit-owned foreign install and retirement.
/// The host may enter one unit's assignment/job scope around a callback, but
/// no scope guard remains active between preparation and execution.
pub struct SelectedGraphCleanupContexts {
    units: Vec<RuntimeContext>,
    assignment: Option<ProgramExecutionAssignment>,
    job_id: Option<JobId>,
}

impl SelectedGraphCleanupContexts {
    pub fn len(&self) -> usize {
        self.units.len()
    }

    pub fn is_empty(&self) -> bool {
        self.units.is_empty()
    }

    pub async fn with_unit_context<F, Fut, T>(
        &self,
        index: usize,
        operation: F,
    ) -> Result<T, String>
    where
        F: FnOnce(RuntimeContext) -> Fut,
        Fut: Future<Output = T>,
    {
        let context = self
            .units
            .get(index)
            .ok_or("selected graph cleanup context is absent")?
            .clone();
        let _assignment = context.enter_execution_assignment(self.assignment.clone());
        let _job = context.enter_execution_job(self.job_id);
        let callback = {
            let _active = context.enter();
            operation(context.clone())
        };
        Ok(context.scope(callback).await)
    }
}

pub fn prepare_graph_request_with_selected_foreign_ports_recording(
    admitted: ArchiveAdmittedGraphExecutionRequest,
    bundles: Vec<AdmittedGraphUnitBundle>,
    runtime: RuntimeContext,
    selected_foreign_ports: SelectedGraphForeignPorts,
    failure_sources: &GraphFailureSourceRecorder,
) -> Result<(PreparedSelectedGraph, SelectedGraphCleanupContexts), ProgramExecutionResponse> {
    prepare(
        admitted,
        bundles,
        runtime,
        Some(selected_foreign_ports),
        None,
        failure_sources,
    )
}

/// Opt-in host boundary. Existing preparation entrypoints supply no Script
/// admission and preserve their default refusal before selected host effects.
pub fn prepare_graph_request_with_worker_admission_recording(
    admitted: ArchiveAdmittedGraphExecutionRequest,
    bundles: Vec<AdmittedGraphUnitBundle>,
    runtime: RuntimeContext,
    selected_foreign_ports: Option<SelectedGraphForeignPorts>,
    worker_admission: SelectedScriptWorkerAdmission,
    failure_sources: &GraphFailureSourceRecorder,
) -> Result<(PreparedSelectedGraph, SelectedGraphCleanupContexts), ProgramExecutionResponse> {
    prepare(
        admitted,
        bundles,
        runtime,
        selected_foreign_ports,
        Some(worker_admission),
        failure_sources,
    )
}

pub(super) fn prepare(
    admitted: ArchiveAdmittedGraphExecutionRequest,
    bundles: Vec<AdmittedGraphUnitBundle>,
    runtime: RuntimeContext,
    selected_foreign_ports: Option<SelectedGraphForeignPorts>,
    worker_admission: Option<SelectedScriptWorkerAdmission>,
    failure_sources: &GraphFailureSourceRecorder,
) -> Result<(PreparedSelectedGraph, SelectedGraphCleanupContexts), ProgramExecutionResponse> {
    let is_script = matches!(
        &admitted.request().roots,
        runmat_execution_artifact::GraphInvocationRoots::ScriptWorkspace { .. }
    );
    let script_ports = if is_script {
        let admission = worker_admission.ok_or_else(|| {
            failure(
                "script workspace execution requires explicit selected worker capability admission",
            )
        })?;
        let ports = admission.check(&runtime, &admitted)?;
        runmat_runtime::context::host_allocation::require_unbounded_workspace(
            Some(&runtime),
            "batch",
            "script worker preparation requires admitted control storage",
        )
        .map_err(|error| runtime_failure_response(error, &runtime))?;
        crate::validate_script_workspace_names(
            &runtime,
            &admitted.request().graph,
            admitted
                .request()
                .recipe
                .program_revision
                .environment()
                .compatibility_mode,
            ValueLimits::default(),
        )
        .map_err(|error| runtime_failure_response(error, &runtime))?;
        Some(ports)
    } else {
        if worker_admission.is_some() {
            return Err(failure(
                "script worker admission cannot authorize a callable request",
            ));
        }
        None
    };
    if is_script
        && admitted
            .request()
            .selected_unit_host_requirements()
            .map_err(|error| failure(error.to_string()))?
            .iter()
            .any(|unit| {
                !unit.interop.foreign_types.is_empty()
                    || !unit.interop.adapters.is_empty()
                    || !unit.interop.adapter_contracts.is_empty()
            })
    {
        return Err(failure(
            "Script workspace selected foreign lifecycle is not admitted by this host",
        ));
    }
    let script_host = script_ports
        .map(|ports| {
            ScriptWorkerHost::prepare(&runtime, ports, script_local_job(admitted.request()))
                .map(Box::new)
        })
        .transpose()
        .map_err(|error| runtime_failure_response(error, &runtime))?;
    let local_job = script_local_job(admitted.request());
    let runtime = match (&script_host, local_job) {
        (Some(host), _) => host.runtime.clone(),
        (None, Some((job, folder))) => callable_local_job(&runtime, job, folder)
            .map_err(|error| runtime_failure_response(error, &runtime))?,
        (None, None) => runtime,
    };
    if !failure_sources.claim() {
        return Err(failure(
            "graph failure-source recorder is already assigned to a request",
        ));
    }
    let request = admitted.request();
    if let Err(error) = request.recipe.program_revision.validate_current_compiler() {
        return Err(failure(format!(
            "worker rejected compiler-incompatible graph: {error}"
        )));
    }
    let empty_environment = runmat_execution::EnvironmentSnapshot::default();
    let environment = request
        .invocation_controls
        .as_ref()
        .map_or(&empty_environment, |controls| &controls.environment);
    let runtime = runtime
        .with_invocation_environment(environment)
        .map_err(|error| {
            failure(format!(
                "worker rejected captured Graph environment: {error}"
            ))
        })?;
    let runtime = if is_script || local_job.is_some() {
        let path = environment
            .entries()
            .iter()
            .find_map(|(name, value)| (name == "RUNMAT_PATH").then(|| value.clone()))
            .unwrap_or_default();
        runtime.with_search_path(std::sync::Arc::new(
            runmat_runtime::builtins::common::path_state::SearchPath::new(path),
        ))
    } else {
        runtime
    };
    runtime
        .validate_invocation_console(
            request
                .invocation_controls
                .as_ref()
                .and_then(|controls| controls.console),
        )
        .map_err(|error| failure(format!("worker rejected captured Graph console: {error}")))?;
    // A cluster job starts with the cluster's `NumThreads`.
    if let Some(limit) = request
        .invocation_controls
        .as_ref()
        .and_then(|controls| controls.num_threads)
        .and_then(runmat_runtime::context::NumericalThreadLimit::new)
    {
        runtime.start_with_computational_threads(limit);
    }
    let _assignment = runtime.enter_execution_assignment(request.assignment.clone());
    let _job = runtime.enter_execution_job(request.job_id);
    let selected = SelectedWorkerGraph::admit(
        &admitted,
        bundles,
        &runtime,
        selected_foreign_ports
            .as_ref()
            .map(SelectedGraphForeignPorts::as_slice),
    )
    .map_err(|error| failure(format!("worker rejected selected graph units: {error}")))?;
    if !failure_sources.record(&selected) {
        return Err(failure(
            "graph failure-source recorder already has a selected admission",
        ));
    }
    let contexts = SelectedGraphCleanupContexts {
        units: selected.unit_runtimes.to_vec(),
        assignment: request.assignment.clone(),
        job_id: request.job_id,
    };
    Ok((
        PreparedSelectedGraph {
            admitted,
            selected,
            runtime,
            script_host,
        },
        contexts,
    ))
}

impl PreparedSelectedGraph {
    /// The admitted code of this request, without consuming it. A job worker
    /// imports it into its session to issue the job's own selected program.
    pub fn selected_code(&self) -> RestoredSelectedGraph {
        RestoredSelectedGraph::from_code(self.selected.code())
    }

    /// Run every unit with `program` as its selected graph authority, so the
    /// job's parfor, spmd and parfeval submit regions from this exact code.
    /// The units keep the static sites sealed from the same admission.
    pub fn install_selected_graph_program(
        &mut self,
        program: runmat_runtime::execution::DeferredGraphProgram,
    ) {
        // Each unit also runs as its own admitted program revision, which
        // the job's spmd blocks name when they encode their region.
        let revisions = self
            .selected
            .units
            .iter()
            .map(|unit| unit.revision().clone())
            .collect::<Vec<_>>();
        for (runtime, revision) in self.selected.unit_runtimes.iter_mut().zip(revisions) {
            *runtime = runtime
                .clone()
                .with_admitted_graph_program(program.clone())
                .with_program_revision(Some(revision));
        }
        self.runtime = self.runtime.clone().with_admitted_graph_program(program);
    }
}

pub async fn execute_prepared_graph_request(
    prepared: PreparedSelectedGraph,
) -> ProgramExecutionResponse {
    execute_prepared_graph_request_with_task_hooks(prepared, None).await
}

/// Retained native host callback. The Graph executor owns phase ordering and
/// hands the callback the same selected task context used by the body.
pub trait SelectedGraphTaskHooks {
    fn invoke<'a>(
        &'a mut self,
        hook: WorkerTaskHook,
        selected: SelectedAttachedTaskHook,
        runtime: &'a RuntimeContext,
    ) -> Pin<Box<dyn Future<Output = Result<(), runmat_runtime::RuntimeError>> + 'a>>;

    /// Report whether this exact invocation retained a hook resolution tier
    /// below AttachedFiles. Ordinary Graph hooks need no additional lookup.
    fn has_selected_shared_roots(&self) -> bool;

    fn invoke_shared_after_attached_miss<'a>(
        &'a mut self,
        hook: WorkerTaskHook,
        runtime: &'a RuntimeContext,
        job: &'a ProgramExecutionJobGuard,
    ) -> Pin<Box<dyn Future<Output = Result<(), runmat_runtime::RuntimeError>> + 'a>>;
}

pub async fn execute_prepared_graph_request_with_task_hooks(
    prepared: PreparedSelectedGraph,
    mut task_hooks: Option<&mut dyn SelectedGraphTaskHooks>,
) -> ProgramExecutionResponse {
    let PreparedSelectedGraph {
        admitted,
        selected,
        runtime,
        script_host,
    } = prepared;
    let selected = std::rc::Rc::new(selected);
    let request = admitted.request();
    if task_hooks.is_some()
        && (request.job_id.is_none()
            || !request.assignment.as_ref().is_some_and(|assignment| {
                assignment.backend == runmat_execution::PoolBackend::LocalProcesses
            }))
    {
        return failure("task hooks require an admitted retained native Graph invocation");
    }
    let _assignment = runtime.enter_execution_assignment(request.assignment.clone());
    let job = runtime.enter_execution_job(request.job_id);
    if selected.units.is_empty() {
        return failure("worker graph has no admitted primary unit");
    }
    let selected_runtime =
        match selected.runtime_for_unit(runmat_execution::value::GraphProgramUnitId(0)) {
            Ok(runtime) => runtime,
            Err(message) => return failure(message),
        };
    let values = match runmat_runtime::execution::value_codec::decode_payload_graph_with_selected_classes_in_context(
        &request.graph,
        &selected_runtime,
        &selected.source_map,
        &selected.issuer,
        &selected.layouts,
        &selected.proofs,
        &selected.bindings,
        &selected.object_classes,
        ValueLimits::default(),
    ) {
        Ok(values) => values,
        Err(error) if script_host.is_some() => return graph_runtime_failure_response(
            script::transfer_runtime_error(&selected_runtime, error), &selected_runtime, &selected,
        ),
        Err(error) => return failure(format!("worker rejected graph input: {error}")),
    };
    // A Script job's attached hook inventory belongs to its isolated Script
    // worker Runtime; a Function job's belongs to the selected Runtime.
    let hook_runtime = script_host
        .as_ref()
        .map_or_else(|| selected_runtime.clone(), |host| host.runtime.clone());
    if let Err(error) = invoke_task_hook(
        &mut task_hooks,
        WorkerTaskHook::Startup,
        &hook_runtime,
        &job,
    )
    .await
    {
        return graph_runtime_failure_response(error, &selected_runtime, &selected);
    }
    let nested_selected = std::rc::Rc::clone(&selected);
    let active_runtime = selected_runtime.enter();
    let selected_bound_invoker =
        runmat_runtime::user_functions::install_local_bound_function_invoker(std::rc::Rc::new(
            move |caller_runtime, binding, arguments, outputs, environment| {
                let selected = std::rc::Rc::clone(&nested_selected);
                runmat_runtime::execution::admit_executable_sequence_with(
                    &caller_runtime.clone(),
                    move || async move {
                        super::invoke_selected_nested_bound(
                            &selected,
                            caller_runtime,
                            binding,
                            arguments,
                            outputs,
                            environment,
                        )
                        .await
                    },
                )
            },
        ));
    let _selected_bound_invoker = match selected_bound_invoker {
        Ok(guard) => guard,
        Err(error) => return graph_runtime_failure_response(error, &selected_runtime, &selected),
    };
    drop(active_runtime);
    if let Some(host) = script_host {
        // Finish runs only after the Script succeeds, as for a Function job,
        // and inside the Script host: its Runtime holds the attached hook
        // inventory until the host retires.
        let task_hooks = &mut task_hooks;
        let job = &job;
        let finish_runtime = hook_runtime.clone();
        return host
            .execute(&admitted, &selected, &selected_runtime, values, move || {
                drop(_selected_bound_invoker);
                async move {
                    invoke_task_hook(task_hooks, WorkerTaskHook::Finish, &finish_runtime, job).await
                }
            })
            .await;
    }
    let prepared_scope = match selected_runtime.prepare_poll_scope() {
        Ok(scope) => scope,
        Err(error) => return graph_runtime_failure_response(error, &selected_runtime, &selected),
    };
    let prepared_future = match prepared_scope.prepare_future() {
        Ok(prepared) => prepared,
        Err(error) => return graph_runtime_failure_response(error, &selected_runtime, &selected),
    };
    let selected_root = match prepared_future
        .try_scope_with(|| invoke_selected_root(request, &selected, &selected_runtime, values))
    {
        Ok(future) => future,
        Err(error) => return graph_runtime_failure_response(error, &selected_runtime, &selected),
    };
    let result = match selected_root.await {
        Ok(values) => values,
        Err(response) => return response,
    };
    let response = result.with_owned_sequence(|sequence| {
        let preliminary = &selected.issuer;
        let prepared = runmat_runtime::execution::value_codec::prepare_payload_graph(
            sequence.as_slice(),
            preliminary,
            ValueLimits::default(),
            Some(
                &runmat_runtime::execution::value_codec::ValidationWorkspaceOwner::capture(
                    &selected_runtime,
                ),
            ),
        )
        .map_err(TransferFailure::Codec)?;
        let graph = finish_result_graph(prepared, &selected)?;
        Ok::<_, TransferFailure>(ProgramExecutionResponse::GraphSuccess { graph })
    });
    let response = match response {
        Ok(response) => response,
        Err(TransferFailure::Codec(
            runmat_runtime::execution::value_codec::ValueCodecError::Allocation { source, .. },
        )) => {
            let mut error = runmat_runtime::context::host_allocation::host_allocation_runtime_error(
                Some(&selected_runtime),
                "RunMat:Execution:GraphTransfer",
                "worker graph validation allocation failed",
                source,
            );
            error.gpu_gather_retry = runmat_runtime::GpuGatherRetry::Never;
            return graph_runtime_failure_response(error, &selected_runtime, &selected);
        }
        Err(TransferFailure::Codec(error)) => {
            return failure(format!("worker could not transfer graph result: {error}"))
        }
        Err(TransferFailure::Selection(error)) => {
            return failure(format!("worker could not transfer graph result: {error}"))
        }
    };
    if let Err(error) = admitted.validate_response(&response) {
        return failure(format!(
            "worker graph result violates its output contract: {error}"
        ));
    }
    // The pinned reference specifies the normal evaluation order. Until
    // hook exception/cancellation behavior is independently known, preserve
    // the original body failure and run finish only after a validated success.
    drop(_selected_bound_invoker);
    if let Err(error) = invoke_task_hook(
        &mut task_hooks,
        WorkerTaskHook::Finish,
        &selected_runtime,
        &job,
    )
    .await
    {
        return graph_runtime_failure_response(error, &selected_runtime, &selected);
    }
    response
}

async fn invoke_task_hook(
    hooks: &mut Option<&mut dyn SelectedGraphTaskHooks>,
    hook: WorkerTaskHook,
    runtime: &RuntimeContext,
    job: &ProgramExecutionJobGuard,
) -> Result<(), runmat_runtime::RuntimeError> {
    let Some(hooks) = hooks.as_deref_mut() else {
        return Ok(());
    };
    let ensure_live = || {
        if runtime.is_cancelled() {
            Err(runmat_runtime::execution::ExecutionServiceError::Cancelled
                .into_runtime_error_in_context(Some(runtime)))
        } else {
            Ok(())
        }
    };
    ensure_live()?;
    let candidate = runtime.resolve_certified_attached_task_hook(hook);
    ensure_live()?;
    let candidate = candidate.map_err(graph_error)?;
    if candidate.is_none() && !hooks.has_selected_shared_roots() {
        return Ok(());
    }
    runmat_runtime::context::host_allocation::require_unbounded_workspace(
        Some(runtime),
        "task hook",
        "retained worker hooks require admitted control storage",
    )?;
    // Scope only polls. No selected Runtime guard remains installed while
    // a host callback is suspended.
    let result = runtime
        .scope(async {
            match candidate {
                Some(candidate) => hooks.invoke(hook, candidate, runtime).await,
                None => {
                    hooks
                        .invoke_shared_after_attached_miss(hook, runtime, job)
                        .await
                }
            }
        })
        .await;
    result?;
    ensure_live()
}

enum TransferFailure {
    Codec(runmat_runtime::execution::value_codec::ValueCodecError),
    Selection(String),
}

fn finish_result_graph(
    prepared: runmat_runtime::execution::value_codec::PreparedPayloadGraph<'_>,
    selected: &SelectedWorkerGraph,
) -> Result<runmat_execution::value::PayloadGraph, TransferFailure> {
    let mut node_units = std::collections::HashMap::new();
    for (node, origin, authority) in prepared.bound_authorities() {
        let selected_owner = selected
            .owner_for_authority(*origin, authority)
            .map_err(TransferFailure::Selection)?;
        if node_units.insert(*node, selected_owner.unit).is_some() {
            return Err(TransferFailure::Selection(
                "one result node repeats its selected authority".to_string(),
            ));
        }
    }
    let graph = prepared
        .finish(
            &selected.issuer,
            &selected.source_map,
            &selected.layouts,
            &selected.proofs,
            &node_units,
        )
        .map_err(TransferFailure::Codec)?;
    Ok(graph)
}

#[cfg(test)]
#[path = "prepared/tests.rs"]
mod tests;

/// A local Function job starts in its captured `CurrentFolder` with the same
/// local services a Script job's worker has: workspace, environment,
/// filesystem and randomness on the client's machine.
fn callable_local_job(
    runtime: &RuntimeContext,
    job: runmat_execution::JobId,
    folder: &str,
) -> Result<RuntimeContext, runmat_runtime::RuntimeError> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let services = runmat_runtime::context::RuntimeSelectedLocalServices::for_local_job(
            job,
            std::path::PathBuf::from(folder),
        )?;
        let ports = runtime
            .service_ports()
            .clone()
            .with_selected_local_services(services);
        Ok(runtime.clone().with_service_ports(ports))
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = (runtime, job, folder);
        Err(runmat_runtime::build_runtime_error(
            "a local batch job folder is not available in the browser",
        )
        .build())
    }
}

/// A durable local batch job starts in its captured `CurrentFolder` with
/// the local services of a worker on the client's machine.
fn script_local_job(
    request: &runmat_execution_artifact::GraphExecutionRequest,
) -> Option<(runmat_execution::JobId, &str)> {
    let folder = request
        .invocation_controls
        .as_ref()
        .and_then(|controls| controls.current_folder.as_deref())?;
    Some((request.job_id?, folder))
}
