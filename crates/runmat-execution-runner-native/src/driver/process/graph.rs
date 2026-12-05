//! Durable Graph attempts use the same staged launch and process-tree owner as local tasks.
use std::sync::{atomic::Ordering, Mutex};

use super::owned::{OwnedProcessControl, ProcessOwner};
use super::*;
use crate::driver::GraphAttemptAuthority;
use crate::process_provider::ProcessControl;

struct GraphControl<'a> {
    original: &'a dyn ProcessControl,
    authority: &'a GraphAttemptAuthority,
    #[cfg(target_os = "linux")]
    shared_roots: Option<&'a crate::shared_root_transfer::AuthorizedSharedRootTransfer<'a>>,
}
impl crate::process_output::OutputDrainControl for GraphControl<'_> {
    fn raw_output_changed(&self) {
        self.original.raw_output_changed();
    }

    fn stop_for_raw_output(&self, error: std::sync::Arc<crate::RawOutputError>) {
        self.original.stop_for_raw_output(error);
    }

    fn raw_output_failure(&self) -> Option<std::sync::Arc<crate::RawOutputError>> {
        self.original.raw_output_failure()
    }
}
impl OwnedProcessControl for GraphControl<'_> {
    #[cfg(target_os = "linux")]
    fn shared_root_transfer(
        &self,
    ) -> Option<&crate::shared_root_transfer::AuthorizedSharedRootTransfer<'_>> {
        self.shared_roots
    }
    fn control_allocation_owner(
        &self,
    ) -> Option<runmat_runtime::context::host_allocation::HostControlAllocationOwner> {
        // This durable Graph caller has an original physical task reservation,
        // but no Runtime-managed allocation owner. Do not fabricate one from
        // that reservation or claim that bootstrap storage is Runtime-managed.
        None
    }

    fn begin_raw_output(
        &self,
        attempt: &AttemptRequest,
        materialized: u64,
    ) -> Result<
        std::sync::Mutex<crate::process_output::RawOutputJournal>,
        std::sync::Arc<crate::RawOutputError>,
    > {
        self.original.begin_raw_output(attempt, materialized)
    }
    fn is_cancelled(&self) -> bool {
        self.original.cancellation().load(Ordering::Acquire)
            || self.original.raw_output_failure().is_some()
    }
    fn cancellation_reason(&self) -> Option<runmat_execution::CancellationReason> {
        self.original.cancellation_reason()
    }
    fn record_progress(&self, progress: crate::protocol::ProgramProgress) {
        self.original.record_progress(progress)
    }
    fn graph_authority(&self) -> Option<&GraphAttemptAuthority> {
        Some(self.authority)
    }
    fn record_console(
        &self,
        record: &runmat_execution::console::ConsoleRecord,
    ) -> Result<(), String> {
        self.original.record_console(record)
    }
    fn finish_console(
        &self,
        receipt: &runmat_execution::console::ConsoleReceipt,
    ) -> Result<(), String> {
        self.original.finish_console(receipt)
    }
}

#[derive(Default)]
struct Quarantine(Mutex<Vec<GraphProcessQuarantine>>);
impl Drop for Quarantine {
    fn drop(&mut self) {
        let entries = self.0.get_mut().expect("Graph quarantine poisoned");
        retry_unverified_quarantine(entries);
        persist_unverified_quarantine(entries);
    }
}

/// What a durable Graph attempt holds besides its request: the task hooks attached to it, the
/// physical lease grant of a retained Script workspace and, on Linux, the authorized shared
/// directory transfer.
#[derive(Default)]
pub(crate) struct GraphAttemptGrants<'a> {
    pub(crate) attached_task_hooks: Option<crate::supervisor::ExplicitGraphTaskHooks>,
    pub(crate) script_grant: Option<&'a crate::supervisor::DurableScriptWorkerGrant<'a>>,
    #[cfg(target_os = "linux")]
    pub(crate) shared_roots:
        Option<&'a crate::shared_root_transfer::AuthorizedSharedRootTransfer<'a>>,
}

pub(crate) async fn execute_attempt(
    provider: &crate::process_provider::NativeProcessProvider<'_>,
    request: &AttemptRequest,
    original: &runmat_execution_runner::TaskSubmission,
    graph: runmat_execution_artifact::GraphExecutionRequest,
    job_id: runmat_execution::JobId,
    control: &dyn ProcessControl,
    grants: GraphAttemptGrants<'_>,
) -> LocalAttemptObservation {
    #[cfg(target_os = "linux")]
    let shared_roots = grants.shared_roots;
    let mut evidence = ProcessAttemptEvidence::new();
    let quarantine = Quarantine::default();
    let result = if control.cancellation().load(Ordering::Acquire) {
        // No staging or child ownership exists for this attempt yet.
        Err(TransferFailure::Cancelled)
    } else {
        match prepare_graph(provider, request, original, graph, job_id, grants) {
            Ok((launch, authority)) => {
                let owner = ProcessOwner {
                    attempt: request,
                    config: provider.config,
                    artifacts: provider.artifacts,
                    objects: provider.objects,
                    graph_quarantine: &quarantine.0,
                };
                let scoped = GraphControl {
                    original: control,
                    authority: &authority,
                    #[cfg(target_os = "linux")]
                    shared_roots,
                };
                owned::run_process(&owner, launch, &scoped, &mut evidence).await
            }
            Err(error) => Err(error),
        }
    };
    // Keep the existing retirement result authoritative even if the control
    // channel also failed; transport failure is never proof of cancellation.
    let result = if let Some(message) = control.failure() {
        match result {
            Err(TransferFailure::RetirementUnverified(message)) => {
                Err(TransferFailure::RetirementUnverified(message))
            }
            _ => Err(TransferFailure::Infrastructure(message)),
        }
    } else {
        result
    };
    drop(quarantine);
    evidence.finish(request, result)
}

#[cfg(all(test, unix))]
pub(crate) fn prepare(
    provider: &crate::process_provider::NativeProcessProvider<'_>,
    request: &AttemptRequest,
    original: &runmat_execution_runner::TaskSubmission,
    graph: runmat_execution_artifact::GraphExecutionRequest,
    job_id: runmat_execution::JobId,
    attached_task_hooks: Option<crate::supervisor::ExplicitGraphTaskHooks>,
    script_grant: Option<&crate::supervisor::DurableScriptWorkerGrant<'_>>,
) -> Result<(WorkerLaunchRequest, GraphAttemptAuthority), TransferFailure> {
    prepare_graph(
        provider,
        request,
        original,
        graph,
        job_id,
        GraphAttemptGrants {
            attached_task_hooks,
            script_grant,
            #[cfg(target_os = "linux")]
            shared_roots: None,
        },
    )
}

pub(crate) fn prepare_graph(
    provider: &crate::process_provider::NativeProcessProvider<'_>,
    request: &AttemptRequest,
    original: &runmat_execution_runner::TaskSubmission,
    mut graph: runmat_execution_artifact::GraphExecutionRequest,
    job_id: runmat_execution::JobId,
    grants: GraphAttemptGrants<'_>,
) -> Result<(WorkerLaunchRequest, GraphAttemptAuthority), TransferFailure> {
    let GraphAttemptGrants {
        attached_task_hooks,
        script_grant,
        #[cfg(target_os = "linux")]
        shared_roots,
    } = grants;
    let invalid = |error: String| TransferFailure::Infrastructure(error);
    request
        .validate()
        .map_err(|error| invalid(error.to_string()))?;
    if request.task != original.request {
        return Err(invalid(
            "durable Graph assignment differs from its original task".into(),
        ));
    }
    let callable = if matches!(
        &graph.roots,
        runmat_execution_artifact::GraphInvocationRoots::ScriptWorkspace { .. }
    ) {
        script_grant
            .ok_or_else(|| {
                invalid("retained Script staging lacks its physical lease grant".into())
            })?
            .validate_staging(
                provider.config,
                request,
                &graph,
                job_id,
                attached_task_hooks.as_ref(),
            )
            .map_err(|error| invalid(error.to_string()))?;
        crate::graph_submission::validate_script_original(&graph, original)
            .map_err(|error| invalid(error.to_string()))?;
        graph
            .validate_v15_script_target()
            .map_err(|error| invalid(error.to_string()))?
            .scheduler_label()
    } else {
        if script_grant.is_some() {
            return Err(invalid("Script lease grant cannot stage a callable".into()));
        }
        crate::graph_submission::validate_original(&graph, original)
            .map_err(|error| invalid(error.to_string()))?;
        graph
            .scheduler_callable()
            .map_err(|error| invalid(error.to_string()))?
    };
    if graph.assignment.is_some() || graph.job_id.is_some() {
        return Err(invalid(
            "durable Graph input claims worker or job placement".into(),
        ));
    }
    // The durable owner received this identity from its verified persisted job
    // request and holds the exact attempt lease. Include it in the existing
    // Graph artifact before hashing; it is never a child-supplied job hint.
    graph.job_id = Some(job_id);
    #[cfg(target_os = "linux")]
    let shared_root_transfer = shared_roots
        .map(|grant| {
            if script_grant.is_some() {
                return Err(invalid(
                    "shared directory transfer is not a Script workspace grant".into(),
                ));
            }
            grant
                .ticket
                .check_attempt(job_id, &native_graph_assignment(request))
                .and_then(|()| grant.ticket.fingerprint())
                .map_err(|error| invalid(error.to_string()))
        })
        .transpose()?;
    let admitted = graph
        .into_validated()
        .map_err(|error| invalid(error.to_string()))?;
    let graph = admitted.request();
    let attached_bytes = attached_task_hooks
        .as_ref()
        .map(crate::supervisor::ExplicitGraphTaskHooks::validate)
        .transpose()
        .map_err(invalid)?
        .unwrap_or_default();
    let stored = provider
        .artifacts
        .put_streamed_graph(
            &crate::protocol::BorrowedStoredGraph {
                request: graph,
                attached_task_hooks: attached_task_hooks.as_ref(),
                #[cfg(target_os = "linux")]
                shared_root_transfer,
            },
            runmat_execution::resource::MAX_GRAPH_PROGRAM_WIRE_BYTES,
        )
        .map_err(|error| invalid(error.to_string()))?;
    crate::graph_submission::validate_floor_with_attachments(
        graph,
        original,
        stored.length,
        attached_bytes,
    )
    .map_err(|error| invalid(error.to_string()))?;
    let materialized_scratch_bytes = crate::graph_submission::materialization_with_attachments(
        admitted.selected_bundles(),
        original,
        attached_bytes,
    )
    .map_err(|error| invalid(error.to_string()))?;
    let authority = GraphAttemptAuthority {
        request_artifact_id: crate::graph_submission::primary_artifact(graph),
        artifact_id: stored.id,
        stored_digest: stored.digest,
        stored_length: stored.length,
        context: graph.context.clone(),
        requested_outputs: graph.requested_outputs,
        invocation_controls: graph.invocation_controls.clone().unwrap_or_default(),
        materialized_scratch_bytes,
        callable,
        response: admitted
            .response_authority()
            .map_err(|error| invalid(error.to_string()))?,
    };
    let launch = staged_graph_launch(
        request,
        &authority,
        native_graph_assignment(request),
        request
            .task
            .console
            .map(|controls| crate::console_source_subgrant(&request.task.resources, controls))
            .transpose()
            .map_err(|error| invalid(error.to_string()))?,
    )?;
    #[cfg(target_os = "linux")]
    let launch = match (launch, shared_roots) {
        (WorkerLaunchRequest::StagedGraph(mut launch), Some(grant)) => {
            launch.staged_graph_v10.shared_root_ticket = Some(Box::new(grant.ticket.clone()));
            WorkerLaunchRequest::StagedGraph(launch)
        }
        (other, None) => other,
        (_, Some(_)) => {
            return Err(invalid(
                "shared directories require a staged Graph launch".into(),
            ))
        }
    };
    Ok((launch, authority))
}

pub(crate) fn native_graph_assignment(
    request: &AttemptRequest,
) -> runmat_execution::ProgramExecutionAssignment {
    runmat_execution::ProgramExecutionAssignment {
        scope_id: request.scope_id,
        pool_id: request.task.pool_id,
        task_id: request.task_id,
        attempt_id: request.id,
        worker_id: request.worker_id,
        backend: runmat_execution::PoolBackend::LocalProcesses,
        resources: request.resource_assignment.clone(),
    }
}
