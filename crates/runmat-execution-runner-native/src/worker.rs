use runmat_process_host::ipc::FrameLimits;
use runmat_runtime::context::{
    CapturedWorkerAttachments, ProgramExecutionJobGuard, RuntimeContext, SelectedWorkerSharedRoots,
    WorkerSharedReadGrant,
};
use std::rc::Rc;

use crate::protocol::{
    StagedGraphWorkerReference, StoredGraphProgram, WorkerDriverMessage, WorkerLaunchRequest,
    WorkerRequest, WorkerResponse,
};
use crate::{NativeExecutionError, NativeExecutionResult};

mod collective;
mod console;
mod parquet;
mod script;
pub(crate) mod secret;
pub(crate) use script::VerifiedStagedScriptGrant;
pub(crate) mod bootstrap;

/// One bounded private control frame between a native worker and its parent.
pub(crate) const WORKER_MAX_MESSAGE_BYTES: u32 = 64 * 1024 * 1024;

enum WorkerExecutionOutcome {
    Completed {
        // Transport metadata only; Value backing keeps its own owners.
        response: Box<WorkerResponse>,
        console: Option<runmat_execution::console::ConsoleReceipt>,
        captured: Option<crate::console_bridge::NativeCapturedConsole>,
    },
    RetirementUnverified {
        message: String,
        owner: Box<crate::test_workload::RetainedGraphHost>,
    },
}

pub async fn run_worker_stdio() -> NativeExecutionResult<()> {
    let bootstrap = bootstrap::PrivateWorkerBootstrap::connect(
        FrameLimits {
            max_message_bytes: WORKER_MAX_MESSAGE_BYTES,
        },
        bootstrap::WorkerRole::Program,
    )?;
    let payload = match run_program_worker(&bootstrap).await {
        Ok(payload) => payload,
        Err(error) => bootstrap.failure_payload(error)?,
    };
    bootstrap.publish(payload).await
}

pub async fn run_parquet_worker_stdio() -> NativeExecutionResult<()> {
    let bootstrap = bootstrap::PrivateWorkerBootstrap::connect(
        FrameLimits {
            max_message_bytes: crate::parquet_range::MAX_REPLY_FRAME as u32,
        },
        bootstrap::WorkerRole::Parquet,
    )?;
    let payload = match run_parquet_worker(&bootstrap).await {
        Ok(payload) => payload,
        Err(error) => bootstrap.failure_payload(error)?,
    };
    bootstrap.publish(payload).await
}

async fn run_parquet_worker(
    bootstrap: &bootstrap::PrivateWorkerBootstrap,
) -> NativeExecutionResult<Vec<u8>> {
    let bootstrap::AdmittedWorkerLaunch {
        request,
        scope,
        host,
        pool_attachments,
        shared_hook_graph: _,
    } = bootstrap.take_launch()?;
    let WorkerLaunchRequest::SelectedParquet {
        selected_parquet_v1,
    } = request
    else {
        return Err(NativeExecutionError::Protocol(
            "selected Parquet worker requires a Parquet launch".into(),
        ));
    };
    if scope.is_some() || host.is_some() {
        return Err(NativeExecutionError::Protocol(
            "Parquet selected process must not install a program host".into(),
        ));
    }
    if pool_attachments.is_some() {
        return Err(NativeExecutionError::Protocol(
            "Parquet selected process cannot receive program pool attachments".into(),
        ));
    }
    parquet::run(*selected_parquet_v1, &bootstrap.channel).await
}

async fn run_program_worker(
    bootstrap: &bootstrap::PrivateWorkerBootstrap,
) -> NativeExecutionResult<Vec<u8>> {
    let bootstrap::AdmittedWorkerLaunch {
        request,
        scope: fea_scope,
        host: independent_fea_host,
        pool_attachments,
        shared_hook_graph,
    } = bootstrap.take_launch()?;
    // No provider is initialized before the private parent supplied and
    // validated its launch. Meshing uses the same bootstrap without GPU setup.
    runmat_accelerate::initialize_acceleration_provider();
    let channel = bootstrap.channel.clone();
    secret::install(channel.clone());
    crate::analysis_progress::attach_worker_writer(
        channel.writer().clone(),
        WORKER_MAX_MESSAGE_BYTES,
    );
    let spmd_task = match &request {
        WorkerLaunchRequest::Direct(direct) => match direct.as_ref() {
            WorkerRequest::Direct(request) => match &request.context {
                runmat_execution::ProgramInvocationContext::SpmdTask { task } => Some(task.clone()),
                _ => None,
            },
            WorkerRequest::Graph(_) => None,
        },
        WorkerLaunchRequest::Reserved(reserved)
        | WorkerLaunchRequest::ReservedConsole {
            request: reserved, ..
        } => match &reserved.request().context {
            runmat_execution::ProgramInvocationContext::SpmdTask { task } => Some(task.clone()),
            _ => None,
        },
        WorkerLaunchRequest::StagedGraph(_) => None,
        WorkerLaunchRequest::SelectedParquet { .. } => {
            return Err(NativeExecutionError::Protocol(
                "Parquet partition entered ordinary worker startup".into(),
            ))
        }
        WorkerLaunchRequest::ReservedFea(_) => {
            return Err(NativeExecutionError::Protocol(
                "uninstalled FEA private grant".into(),
            ))
        }
        WorkerLaunchRequest::ReservedFeaProxy { .. } => {
            return Err(NativeExecutionError::Protocol(
                "uninstalled FEA admission proxy".into(),
            ))
        }
    };
    let collective = if let Some(task) = spmd_task {
        let service = collective::WorkerCollectiveService::new(task, channel.clone());
        Some(std::rc::Rc::new(service)
            as std::rc::Rc<
                dyn runmat_runtime::context::RuntimeCollectiveService,
            >)
    } else {
        None
    };

    let execute = execute_launch(
        request,
        channel.clone(),
        collective,
        pool_attachments,
        shared_hook_graph,
    );
    let response = match &fea_scope {
        Some(scope) => scope
            .run_checked_future(execute)
            .await
            .map_err(|error| NativeExecutionError::Protocol(error.to_string()))?,
        None => match independent_fea_host {
            Some(host) => host.run_future(execute).await,
            None => execute.await,
        },
    };
    let fea_outcome = match &response {
        Ok(WorkerExecutionOutcome::Completed { response, .. })
            if !matches!(
                response.as_ref(),
                WorkerResponse::Failure { .. } | WorkerResponse::RuntimeFailure { .. }
            ) =>
        {
            runmat_runtime::analysis::fea_run_admission::FeaRunOutcome::Completed
        }
        _ => runmat_runtime::analysis::fea_run_admission::FeaRunOutcome::Failed,
    };
    let payload = match response {
        Ok(WorkerExecutionOutcome::Completed {
            response,
            console,
            captured,
        }) => crate::console_bridge::encode_worker_terminal(
            &response,
            console.as_ref(),
            captured.as_ref(),
        ),
        Ok(WorkerExecutionOutcome::RetirementUnverified { message, owner }) => {
            let _owner = owner;
            bootstrap.disarm();
            let payload = serde_json::to_vec(
                &crate::protocol::WorkerProcessMessage::RetirementUnverified { message },
            );
            // Even serialization or wire failure cannot release a host whose
            // lifecycle callback refused retirement. The parent will observe
            // the missing/fatal frame and kill and reap this child.
            if let Ok(payload) = payload {
                let _ = channel.write_payload(payload).await;
            }
            return std::future::pending().await;
        }
        Err(error) => serde_json::to_vec(
            &crate::protocol::WorkerProcessMessage::InfrastructureFailure {
                message: error.to_string(),
            },
        )
        .map_err(|error| error.to_string()),
    }
    .map_err(|error| NativeExecutionError::Protocol(error.to_string()))?;
    // The parent may close the request pipe as soon as it reads the terminal frame.
    if let Some(scope) = fea_scope {
        scope
            .settle(fea_outcome)
            .map_err(|error| NativeExecutionError::Protocol(error.to_string()))?;
    }
    Ok(payload)
}

/// The function may be waiting for a program that never answers. When the run that started this
/// worker is gone, the worker ends, and its programs end with it. Work that is done by then keeps
/// its result.
async fn while_run_lasts<T>(
    work: impl std::future::Future<Output = NativeExecutionResult<T>>,
    run_ended: impl std::future::Future<Output = NativeExecutionError>,
) -> NativeExecutionResult<T> {
    tokio::select! {
        biased;
        done = work => done,
        ended = run_ended => Err(ended),
    }
}

async fn execute_launch(
    request: WorkerLaunchRequest,
    channel: collective::WorkerControlChannel,
    collective: Option<std::rc::Rc<dyn runmat_runtime::context::RuntimeCollectiveService>>,
    pool_attachments: Option<Box<crate::pool_attachments::PoolAttachmentSnapshot>>,
    shared_hook_graph: Option<SharedHookGraph>,
) -> NativeExecutionResult<WorkerExecutionOutcome> {
    if shared_hook_graph.is_some()
        && (!matches!(&request, WorkerLaunchRequest::StagedGraph(_)) || pool_attachments.is_some())
    {
        return Err(NativeExecutionError::Protocol(
            "shared hook directories require their original durable Graph".into(),
        ));
    }
    match request {
        WorkerLaunchRequest::ReservedFeaProxy { .. } => Err(NativeExecutionError::Protocol(
            "uninstalled FEA admission proxy".into(),
        )),
        WorkerLaunchRequest::ReservedFea(_) => Err(NativeExecutionError::Protocol(
            "FEA grant must be installed at the private worker boundary".into(),
        )),
        WorkerLaunchRequest::Direct(direct) => match *direct {
            WorkerRequest::Direct(request) => Ok(WorkerExecutionOutcome::Completed {
                response: Box::new(match collective {
                    Some(collective) => {
                        crate::test_workload::execute_host_program_request_with_collective(
                            *request, collective,
                        )
                        .await
                    }
                    None => execute(WorkerRequest::Direct(request)).await,
                }),
                console: None,
                captured: None,
            }),
            WorkerRequest::Graph(_) => Err(NativeExecutionError::Protocol(
                "Graph worker requests require a verified staged artifact reference".into(),
            )),
        },
        WorkerLaunchRequest::Reserved(reserved) => {
            let runs_programs = reserved.outside_code().is_some();
            let execute = console::execute_reserved(
                *reserved,
                None,
                channel.writer().clone(),
                collective,
                pool_attachments,
            );
            let (response, captured) = if runs_programs {
                while_run_lasts(execute, async {
                    match channel.read_payload().await {
                        Err(error) => error.into(),
                        Ok(_) => NativeExecutionError::Protocol(
                            "a calculation takes no message while it runs".into(),
                        ),
                    }
                })
                .await?
            } else {
                execute.await?
            };
            let console = captured
                .as_ref()
                .map(|capture| capture.transcript.receipt())
                .transpose()
                .map_err(|error| NativeExecutionError::Protocol(error.to_string()))?;
            Ok(WorkerExecutionOutcome::Completed {
                response: Box::new(response),
                console,
                captured,
            })
        }
        WorkerLaunchRequest::ReservedConsole {
            request,
            console_budget,
        } => {
            let (response, captured) = console::execute_reserved(
                *request,
                Some(console_budget),
                channel.writer().clone(),
                collective,
                pool_attachments,
            )
            .await?;
            let console = captured
                .as_ref()
                .map(|capture| capture.transcript.receipt())
                .transpose()
                .map_err(|error| NativeExecutionError::Protocol(error.to_string()))?;
            Ok(WorkerExecutionOutcome::Completed {
                response: Box::new(response),
                console,
                captured,
            })
        }
        WorkerLaunchRequest::StagedGraph(staged) => {
            execute_staged_graph(
                staged.staged_graph_v10,
                channel,
                pool_attachments,
                shared_hook_graph,
            )
            .await
        }
        WorkerLaunchRequest::SelectedParquet { .. } => Err(NativeExecutionError::Protocol(
            "Parquet partition cannot be invoked as a language program".into(),
        )),
    }
}

async fn execute_staged_graph(
    reference: StagedGraphWorkerReference,
    channel: collective::WorkerControlChannel,
    pool_attachments: Option<Box<crate::pool_attachments::PoolAttachmentSnapshot>>,
    shared_hook_graph: Option<SharedHookGraph>,
) -> NativeExecutionResult<WorkerExecutionOutcome> {
    let attempt_id = reference.assignment.attempt_id;
    reference
        .resources
        .validate()
        .map_err(|error| NativeExecutionError::Protocol(error.to_string()))?;
    reference
        .assignment
        .resources
        .validate_for_request(&reference.resources)
        .map_err(|error| NativeExecutionError::Protocol(error.to_string()))?;
    let resources = reference.resources.clone();
    let console_budget = reference.console_budget;
    let wire_bytes = usize::try_from(reference.stored_length).map_err(|_| {
        NativeExecutionError::Protocol("Graph wire length exceeds this worker address space".into())
    })?;
    let assignment = reference.assignment.clone();
    let (opened, shared_hook_roots) = match shared_hook_graph {
        Some(SharedHookGraph { opened, roots }) => (opened, Some(roots)),
        None => (open_staged_graph(reference)?, None),
    };
    let VerifiedOpenedGraph {
        program:
            StoredGraphProgram {
                request,
                attached_task_hooks,
                ..
            },
        script_grant,
        empty_attachment_inventory,
    } = opened;
    if pool_attachments.is_some()
        && (request.job_id.is_some() || attached_task_hooks.is_some() || script_grant.is_some())
    {
        return Err(NativeExecutionError::Protocol(
            "pool attachments cannot share a durable Graph invocation".into(),
        ));
    }
    let attached_bytes = attached_task_hooks
        .as_ref()
        .map(crate::supervisor::ExplicitGraphTaskHooks::validate)
        .transpose()
        .map_err(NativeExecutionError::Protocol)?
        .unwrap_or_default();
    let controls = request
        .invocation_controls
        .as_ref()
        .and_then(|controls| controls.console);
    if console_budget.is_some() || attached_task_hooks.is_some() || pool_attachments.is_some() {
        let pool_memory = pool_attachments
            .as_ref()
            .map(|data| data.memory_bytes())
            .transpose()?
            .unwrap_or_default();
        let original_floor = request
            .input_allocation_floor_bytes(wire_bytes)
            .map_err(|error| NativeExecutionError::Protocol(error.to_string()))?
            .checked_add(attached_bytes)
            .and_then(|bytes| bytes.checked_add(pool_memory))
            .ok_or_else(|| {
                NativeExecutionError::Protocol("Graph attachment memory floor overflows".into())
            })?;
        let memory =
            crate::console_retention::allocation_floor(original_floor, controls, console_budget)?;
        let encoded = crate::console_retention::artifact_floor(0, controls, console_budget)?;
        if memory > resources.memory_bytes || encoded > resources.max_artifact_bytes {
            return Err(NativeExecutionError::Protocol(
                "Graph console subtree and original inputs exceed the original worker reservation"
                    .into(),
            ));
        }
    }
    let console_host = console::graph_host(
        request
            .invocation_controls
            .as_ref()
            .and_then(|controls| controls.console),
        console_budget,
        &assignment,
        channel.writer().clone(),
    )?;
    if request.project_runtime_policy.is_some() {
        let policy = runmat_core::cluster_settings::validate_graph_policy(&request)
            .map_err(NativeExecutionError::Protocol)?;
        crate::remote::runtime_settings::admit_config(
            &policy
                .runtime_config()
                .map_err(|error| NativeExecutionError::Protocol(error.to_string()))?,
            &resources,
            request.assignment.as_ref(),
        )
        .map_err(NativeExecutionError::Protocol)?;
    }
    let scratch = std::env::var(crate::driver::NATIVE_GRAPH_ATTEMPT_SCRATCH_ENV).map_err(|_| {
        NativeExecutionError::Protocol("selected Graph attempt scratch is absent".into())
    })?;
    let cancellation = runmat_execution::cancellation::CancellationSource::new();
    let execution = crate::test_workload::execute_host_graph_request_in_parent_scratch(
        request,
        cancellation.token(),
        std::path::Path::new(&scratch),
        crate::test_workload::GraphAttemptHost {
            attached_task_hooks: attached_task_hooks.map(|hooks| (hooks, resources.scratch_bytes)),
            pool_attachments: pool_attachments.map(|data| (*data, resources.scratch_bytes)),
            console_host: console_host.clone(),
            script_grant,
            empty_attachment_inventory,
            shared_hook_roots,
        },
    );
    tokio::pin!(execution);
    let mut control_open = true;
    // This loop owns the parent channel while the Graph runs; a secret reply
    // reaches its waiting getSecret through it.
    secret::set_routed(true);
    loop {
        tokio::select! {
            // Consume an already queued cancellation before polling the
            // Graph, including the first shared-root hook.
            biased;
            control = channel.read_payload(), if control_open => {
                match control {
                    Ok(payload) => match serde_json::from_slice::<WorkerDriverMessage>(&payload) {
                        Ok(WorkerDriverMessage::CancelAttempt { attempt_id: received, reason })
                            if received == attempt_id => {
                                cancellation.cancel(reason);
                            }
                        Ok(WorkerDriverMessage::SecretReply { reply }) => {
                            // A reply nobody waits for is a protocol error.
                            if !secret::deliver(reply) {
                                cancellation.cancel(runmat_execution::CancellationReason::Shutdown);
                                control_open = false;
                            }
                        }
                        _ => {
                            cancellation.cancel(runmat_execution::CancellationReason::Shutdown);
                            control_open = false;
                        }
                    },
                    Err(_) => {
                        cancellation.cancel(runmat_execution::CancellationReason::Shutdown);
                        control_open = false;
                    }
                }
            }
            response = &mut execution => return Ok(match response {
                crate::test_workload::GraphHostExecution::Completed(response) => {
                    let transcript = console_host.as_ref()
                        .map(|host| host.finish(!cancellation.token().is_cancelled()))
                        .transpose()
                        .map_err(|error| NativeExecutionError::Protocol(error.to_string()))?;
                    let console = transcript.as_ref().map(|transcript| transcript.receipt())
                        .transpose()
                        .map_err(|error| NativeExecutionError::Protocol(error.to_string()))?;
                    let captured = transcript.map(|transcript| crate::console_bridge::NativeCapturedConsole {
                        transcript: Box::new(transcript),
                        scopes: console_host.as_ref().expect("captured host").retained_console_source(),
                        budget: console_budget.expect("captured grant"),
                    });
                    WorkerExecutionOutcome::Completed { response: Box::new(response), console, captured }
                }
                crate::test_workload::GraphHostExecution::RetirementUnverified { message, owner } => {
                    WorkerExecutionOutcome::RetirementUnverified { message, owner }
                }
            }),
        }
    }
}

/// Already verified at the private descriptor boundary. Reuse these bytes at
/// dispatch; do not reopen the staged artifact to recreate its authority.
pub(super) struct SharedHookGraph {
    opened: VerifiedOpenedGraph,
    roots: WorkerSharedHookRoots,
}

pub(crate) struct WorkerSharedHookRoots {
    pub(crate) assignment: runmat_execution::ProgramExecutionAssignment,
    pub(crate) job: runmat_execution::JobId,
    pub(crate) identities: Vec<runmat_execution::Digest>,
    pub(crate) grants: Vec<WorkerSharedReadGrant>,
    pub(crate) _live: std::sync::Arc<()>,
}

impl WorkerSharedHookRoots {
    pub(crate) fn select<'a>(
        &'a self,
        runtime: &'a RuntimeContext,
        job: &'a ProgramExecutionJobGuard,
    ) -> std::io::Result<SelectedWorkerSharedRoots<'a>> {
        SelectedWorkerSharedRoots::bind(
            runtime,
            job,
            self.assignment.clone(),
            self.job,
            &self.identities,
            self.grants.clone(),
        )
    }
}

/// Result of the existing private staged launch verification. The optional
/// empty inventory is an invocation receipt, never a field on the wire.
pub(crate) struct VerifiedOpenedGraph {
    pub(crate) program: StoredGraphProgram,
    pub(crate) script_grant: Option<VerifiedStagedScriptGrant>,
    pub(crate) empty_attachment_inventory: Option<Rc<CapturedWorkerAttachments>>,
}

fn open_staged_graph(
    reference: StagedGraphWorkerReference,
) -> NativeExecutionResult<VerifiedOpenedGraph> {
    use runmat_execution::identity::ArtifactId;

    let expected_id =
        ArtifactId::derive(&[b"graph-worker-request-v10", reference.stored_digest.bytes()]);
    if reference.artifact_id != expected_id {
        return Err(NativeExecutionError::Protocol(
            "staged Graph artifact ID differs from its exact digest".into(),
        ));
    }
    reference
        .assignment
        .validate()
        .map_err(|error| NativeExecutionError::Protocol(error.to_string()))?;
    let root = std::env::var(crate::driver::NATIVE_ARTIFACT_STORE_ROOT_ENV).map_err(|_| {
        NativeExecutionError::Protocol("staged Graph artifact root is absent".into())
    })?;
    let store = crate::local_store::ArtifactStore::from_existing_root(root.into())?;
    open_staged_graph_in_store(reference, &store)
}

pub(crate) fn open_staged_graph_in_store(
    reference: StagedGraphWorkerReference,
    store: &crate::local_store::ArtifactStore,
) -> NativeExecutionResult<VerifiedOpenedGraph> {
    use runmat_execution::identity::ArtifactId;
    if reference.artifact_id
        != ArtifactId::derive(&[b"graph-worker-request-v10", reference.stored_digest.bytes()])
    {
        return Err(NativeExecutionError::Protocol(
            "staged Graph artifact ID differs from its exact digest".into(),
        ));
    }
    reference
        .assignment
        .validate()
        .map_err(|error| NativeExecutionError::Protocol(error.to_string()))?;
    reference
        .resources
        .validate()
        .map_err(|error| NativeExecutionError::Protocol(error.to_string()))?;
    reference
        .assignment
        .resources
        .validate_for_request(&reference.resources)
        .map_err(|error| NativeExecutionError::Protocol(error.to_string()))?;
    let mut stored: StoredGraphProgram = store.read_verified(
        reference.artifact_id,
        &reference.stored_digest,
        reference.stored_length,
        runmat_execution::resource::MAX_GRAPH_PROGRAM_WIRE_BYTES,
    )?;
    #[cfg(target_os = "linux")]
    if stored.shared_root_transfer
        != reference
            .shared_root_ticket
            .as_deref()
            .map(crate::shared_root_transfer::SharedRootTicket::fingerprint)
            .transpose()?
    {
        return Err(NativeExecutionError::Protocol(
            "private shared directory ticket differs from the exact staged Graph".into(),
        ));
    }
    if stored.request.assignment.is_some()
        || (stored.attached_task_hooks.is_some()
            && (stored.request.job_id.is_none()
                || reference.assignment.backend != runmat_execution::PoolBackend::LocalProcesses))
        || stored.request.context != reference.context
        || stored.request.requested_outputs != reference.requested_outputs
    {
        return Err(NativeExecutionError::Protocol(
            "staged Graph placement differs from its launch descriptor".into(),
        ));
    }
    // The parent-issued digest authenticates the existing optional job field.
    // Durable Graph owners stamp it only after verifying their job and lease;
    // ordinary caller/remote ingress still rejects self-issued placement.
    // Older artifacts carry None and remain ordinary assigned tasks. The child
    // may not supply its own assignment, and tampered bytes fail read_verified.
    stored.request.assignment = Some(reference.assignment.clone());
    stored
        .request
        .validate()
        .map_err(|error| NativeExecutionError::Protocol(error.to_string()))?;
    let script_grant = if matches!(
        &stored.request.roots,
        runmat_execution_artifact::GraphInvocationRoots::ScriptWorkspace { .. }
    ) {
        Some(VerifiedStagedScriptGrant::from_private_parent(
            &stored.request,
            &reference,
            stored.attached_task_hooks.as_ref(),
        )?)
    } else {
        None
    };
    // A missing attachment manifest is evidence only inside this verified
    // durable local Graph launch. The normal pool and direct routes cannot
    // supply a persisted job identity. Script grants use the same inventory.
    let empty_attachment_inventory = if stored.attached_task_hooks.is_none()
        && reference.assignment.backend == runmat_execution::PoolBackend::LocalProcesses
    {
        stored
            .request
            .job_id
            .map(|job| {
                CapturedWorkerAttachments::from_certified_empty_graph_hook_inventory(
                    reference.assignment.clone(),
                    job,
                )
                .map(Rc::new)
                .map_err(NativeExecutionError::Protocol)
            })
            .transpose()?
    } else {
        None
    };
    Ok(VerifiedOpenedGraph {
        program: stored,
        script_grant,
        empty_attachment_inventory,
    })
}

pub(crate) async fn execute(request: WorkerRequest) -> WorkerResponse {
    match request {
        WorkerRequest::Direct(request) => crate::execute_host_program_request(*request).await,
        WorkerRequest::Graph(request) => {
            crate::test_workload::execute_host_graph_request(*request, None).await
        }
    }
}

#[cfg(test)]
mod tests {
    use runmat_execution::{
        Digest, OutputContract, ProgramCallable, ProgramEnvironment, ProgramFunctionId,
        ProgramRevision,
    };
    use runmat_execution_artifact::{ExecutableForm, ProgramArtifact, ProgramBuildRecipe};

    use super::*;

    #[tokio::test]
    async fn work_that_is_done_as_the_run_ends_keeps_its_result() {
        let ended = || async { NativeExecutionError::Protocol("the run ended".into()) };
        for _ in 0..100 {
            let done = while_run_lasts(async { Ok(412.5) }, ended()).await;
            assert_eq!(done.unwrap(), 412.5);
        }
        let waiting = while_run_lasts(
            std::future::pending::<NativeExecutionResult<f64>>(),
            ended(),
        );
        assert!(waiting
            .await
            .unwrap_err()
            .to_string()
            .contains("the run ended"));
    }

    #[tokio::test]
    async fn worker_rejects_a_tampered_materialized_program_before_decoding() {
        let revision = ProgramRevision::new(
            Digest::sha256(b"graph"),
            Digest::sha256(b"source"),
            ProgramEnvironment::new(
                runmat_execution::schema::PROGRAM_SEMANTIC_SCHEMA_V2,
                runmat_execution::schema::PROGRAM_COMPILER_SCHEMA_V2,
                Digest::sha256(b"runtime"),
                Digest::sha256(b"catalog"),
                "matlab",
            )
            .unwrap(),
        )
        .unwrap();
        let recipe = ProgramBuildRecipe {
            schema_version: runmat_execution_artifact::PROGRAM_BUILD_RECIPE_SCHEMA_VERSION,
            program_revision: revision,
            entrypoint: "0".into(),
            outputs: OutputContract {
                requested_outputs: 1,
                owned_work: None,
            },
            execution_mode: "interpreter".into(),
            target: runmat_execution_artifact::ProgramTarget::portable(
                "test-interpreter-bytecode-v2",
            ),
            interop: runmat_types::InteropManifest::empty(),
            accelerators: Vec::new(),
            features: Default::default(),
            compile_options: Default::default(),
            source_objects: Vec::new(),
            foreign_policy: None,
            expected_artifact_id: None,
        };
        let mut artifact = ProgramArtifact::materialize(
            &recipe,
            ExecutableForm::InterpreterBytecodeV2,
            b"not reached".to_vec(),
        )
        .unwrap();
        artifact.executable_bytes.push(0);
        let response = execute(WorkerRequest::direct(
            runmat_execution_artifact::ProgramExecutionRequest {
                controls: runmat_execution::ProgramInvocationControls::full(),
                schema_version: runmat_execution_artifact::PROGRAM_EXECUTION_REQUEST_SCHEMA_VERSION,
                recipe,
                artifact,
                callable: ProgramCallable::semantic(ProgramFunctionId(0), None),
                context: runmat_execution::ProgramInvocationContext::Direct,
                assignment: None,
                job_id: None,
                arguments: Vec::new(),
                requested_outputs: 1,
                environment: runmat_execution::EnvironmentSnapshot::default(),
                console: None,
            },
        ))
        .await;
        assert!(
            matches!(response, WorkerResponse::Failure { message } if message.contains("identity mismatch"))
        );
    }
}
