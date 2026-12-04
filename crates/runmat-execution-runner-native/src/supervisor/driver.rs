use std::path::Path;
use std::time::Instant;

use super::driver_files::{write_completion, write_driver_marker};
use super::model::{
    BatchDriverInvocation, DriverCompletion, DurableProgramAttempt, GraphBatchSubmission,
    ProgramBatchExecution, ProgramBatchSubmission,
};
use crate::protocol::WorkerResponse;
use crate::{NativeExecutionError, NativeExecutionResult};

pub fn prepare_batch_driver() -> NativeExecutionResult<BatchDriverInvocation> {
    let job_directory = std::env::var_os("RUNMAT_EXECUTION_JOB_DIR")
        .map(std::path::PathBuf::from)
        .ok_or_else(|| {
            NativeExecutionError::Configuration(
                "durable driver is missing its supervisor job directory".into(),
            )
        })?;
    let assigned =
        match std::env::var(super::program_store::ATTEMPT_ID_ENV) {
            Ok(value) => Some(value.parse().map_err(
                |error: runmat_execution::ContractError| {
                    NativeExecutionError::Protocol(error.to_string())
                },
            )?),
            Err(std::env::VarError::NotPresent) => None,
            Err(std::env::VarError::NotUnicode(_)) => {
                return Err(NativeExecutionError::Protocol(
                    "durable driver assignment identity is not UTF-8".into(),
                ));
            }
        };
    #[cfg(target_os = "linux")]
    let (invocation, commit) =
        super::driver_files::load_driver_invocation_with_bootstrap(&job_directory, assigned)?;
    #[cfg(not(target_os = "linux"))]
    let invocation = super::driver_files::load_driver_invocation(&job_directory, assigned)?;
    let attempt_id = match &invocation {
        BatchDriverInvocation::Program { attempt, .. }
        | BatchDriverInvocation::GraphTask { attempt, .. } => Some(attempt.request.id),
        BatchDriverInvocation::Script { .. } | BatchDriverInvocation::Graph { .. } => None,
    };
    write_driver_marker(&job_directory, std::process::id(), attempt_id)?;
    #[cfg(target_os = "linux")]
    if let Some(commit) = commit {
        commit.committed()?;
    }
    Ok(invocation)
}

pub fn complete_batch_driver(
    job_directory: &Path,
    success: bool,
    exit_code: Option<i32>,
    message: Option<String>,
) -> NativeExecutionResult<()> {
    write_completion(
        job_directory,
        &DriverCompletion {
            schema_version: 4,
            success,
            exit_code,
            message,
            response: None,
        },
    )
}

/// Commits a detached Graph batch's typed response with its driver completion.
pub fn complete_batch_driver_with_response(
    job_directory: &Path,
    response: WorkerResponse,
) -> NativeExecutionResult<()> {
    let (success, exit_code, message) = match &response {
        WorkerResponse::Success { .. }
        | WorkerResponse::GraphSuccess { .. }
        | WorkerResponse::ExternalizedSuccess { .. } => (true, Some(0), None),
        WorkerResponse::SpmdSuccess { .. } => (
            false,
            None,
            Some("SPMD responses require an interactive gang driver".into()),
        ),
        WorkerResponse::Failure { message } => (false, None, Some(message.clone())),
        WorkerResponse::RuntimeFailure { failure } => (false, None, Some(failure.message.clone())),
    };
    write_completion(
        job_directory,
        &DriverCompletion {
            schema_version: 4,
            success,
            exit_code,
            message,
            response: Some(response),
        },
    )
}

pub async fn execute_graph_batch(
    submission: GraphBatchSubmission,
    job_id: runmat_execution::JobId,
) -> WorkerResponse {
    let mut request = submission.request;
    request.job_id = Some(job_id);
    crate::worker::execute(crate::protocol::WorkerRequest::graph(request)).await
}

/// A retained Graph grant uses the ordinary durable assignment/report lifecycle
/// and the local staged Graph process-tree owner, not the direct-root provider.
pub async fn execute_and_complete_graph_batch(
    attempt: DurableProgramAttempt,
    submission: GraphBatchSubmission,
    lease: super::DurableAttemptLease,
) -> NativeExecutionResult<ProgramBatchExecution> {
    #[cfg(target_os = "linux")]
    let (lease, received) = {
        let mut lease = lease;
        let received = lease.take_driver_shared_roots();
        (lease, received)
    };
    #[cfg(target_os = "linux")]
    let relay = received
        .as_ref()
        .map(crate::shared_root_transfer::ReceivedDriverSharedRoots::relay);
    execute_and_complete_graph_batch_inner(
        attempt,
        submission,
        &lease,
        #[cfg(target_os = "linux")]
        relay.as_ref(),
    )
    .await
}

/// Selected embedding hosts use the original durable attempt and already
/// authorized directory offer. The worker fails before language execution
/// until managed source and file consumption are installed.
#[cfg(target_os = "linux")]
#[doc(hidden)]
pub async fn execute_and_complete_graph_batch_with_shared_roots(
    attempt: DurableProgramAttempt,
    submission: GraphBatchSubmission,
    lease: &super::DurableAttemptLease,
    shared_roots: super::AuthorizedSharedRootTransfer<'_>,
) -> NativeExecutionResult<ProgramBatchExecution> {
    execute_and_complete_graph_batch_inner(attempt, submission, lease, Some(&shared_roots)).await
}

async fn execute_and_complete_graph_batch_inner(
    attempt: DurableProgramAttempt,
    submission: GraphBatchSubmission,
    lease: &super::DurableAttemptLease,
    #[cfg(target_os = "linux")] shared_roots: Option<&super::AuthorizedSharedRootTransfer<'_>>,
) -> NativeExecutionResult<ProgramBatchExecution> {
    use crate::process_provider::ProcessControl;
    use std::sync::atomic::Ordering;
    lease.validate(&attempt.job_directory, &attempt.request)?;
    let job_id = lease.job_id().ok_or_else(|| {
        NativeExecutionError::Protocol(
            "durable Graph attempt lacks its verified parent job identity".into(),
        )
    })?;
    submission.validate_retained()?;
    #[cfg(target_os = "linux")]
    if let Some(transfer) = shared_roots {
        transfer
            .ticket
            .check_submission(submission.request_digest()?)?;
    }
    lease.validate_graph_hook_capture(submission.attached_task_hooks.as_ref())?;
    attempt
        .config
        .validate()
        .map_err(NativeExecutionError::Configuration)?;
    let original = submission.task.as_ref().ok_or_else(|| {
        NativeExecutionError::Protocol("retained Graph driver lacks its original task".into())
    })?;
    if attempt.schema_version != 1 || attempt.request.task != original.request {
        return Err(NativeExecutionError::Protocol(
            "durable Graph provider differs from original assigned invocation".into(),
        ));
    }
    let artifacts =
        crate::local_store::ArtifactStore::new(attempt.config.store_root.join("artifacts"))?;
    let objects = crate::FilesystemObjectStore::open(
        attempt.config.store_root.join("objects"),
        attempt.config.max_object_bytes,
    )
    .map_err(|error| NativeExecutionError::Protocol(error.to_string()))?;
    let provider = crate::process_provider::NativeProcessProvider {
        config: &attempt.config,
        artifacts: &artifacts,
        objects: &objects,
    };
    let control = super::control::DurableControl::for_attempt(&attempt, lease)?;
    let cancellation =
        super::program_store::cancel_path(&attempt.job_directory, attempt.request.id);
    #[cfg(target_os = "linux")]
    if shared_roots.is_some() {
        match super::control::pending(&cancellation, &attempt.request) {
            Ok(None) => {}
            Ok(Some(reason)) => control.stop(Ok(reason)),
            Err(error) => control.stop(Err(error)),
        }
    }
    let script_grant = if submission.is_script_workspace() {
        match lease.script_worker_grant(&attempt, &submission) {
            Ok(grant) => Some(grant),
            Err(error) => match super::control::pending(&cancellation, &attempt.request) {
                Ok(None) => return Err(error),
                Ok(Some(reason)) => {
                    control.stop(Ok(reason));
                    None
                }
                Err(error) => {
                    control.stop(Err(error));
                    None
                }
            },
        }
    } else {
        None
    };
    let observed = {
        let execution = crate::driver::process::graph::execute_attempt(
            &provider,
            &attempt.request,
            original,
            submission.request,
            job_id,
            &control,
            crate::driver::process::graph::GraphAttemptGrants {
                attached_task_hooks: submission.attached_task_hooks,
                script_grant: script_grant.as_ref(),
                #[cfg(target_os = "linux")]
                shared_roots,
            },
        );
        tokio::pin!(execution);
        tokio::select! {
            observed = &mut execution => observed,
            result = super::control::watch(&cancellation, &attempt.request) => {
                control.stop(result);
                execution.await
            },
        }
    };
    if script_grant.is_some()
        && observed.result.is_err()
        && !control.cancellation().load(Ordering::Acquire)
    {
        // A seal can observe revocation while synchronous staging is still
        // being polled. Deliver that same exact fenced cause through the
        // existing control owner before producing its terminal report.
        match super::control::pending(&cancellation, &attempt.request) {
            Ok(Some(reason)) => control.stop(Ok(reason)),
            Err(error) => control.stop(Err(error)),
            Ok(None) => {}
        }
    }
    let response = match &observed.result {
        Ok(runmat_execution_runner::AttemptSuccess::Graph { graph, .. }) => {
            WorkerResponse::GraphSuccess {
                graph: graph.clone(),
            }
        }
        Ok(_) => WorkerResponse::Failure {
            message: "Graph provider returned a non-Graph result".into(),
        },
        Err(error) => WorkerResponse::Failure {
            message: error.to_string(),
        },
    };
    let verified_cancel = control.cancellation().load(Ordering::Acquire)
        && control.cancellation_reason().is_some()
        && control.failure().is_none()
        && !matches!(
            &observed.result,
            Err(crate::driver::TransferFailure::RetirementUnverified(_))
        );
    let (_, report) = observed.into_backend_report(&attempt.request, verified_cancel);
    let response = match &report.report {
        runmat_execution_runner::AttemptReport::Succeeded { .. } => response,
        runmat_execution_runner::AttemptReport::RuntimeFailed { failure } => {
            WorkerResponse::RuntimeFailure {
                failure: failure.clone(),
            }
        }
        runmat_execution_runner::AttemptReport::Failed { message, .. }
        | runmat_execution_runner::AttemptReport::Lost { message }
        | runmat_execution_runner::AttemptReport::RetirementUnverified { message } => {
            WorkerResponse::Failure {
                message: message.clone(),
            }
        }
        _ => WorkerResponse::Failure {
            message: "durable Graph execution was cancelled".into(),
        },
    };
    let completed = ProgramBatchExecution {
        response,
        report,
        latest_progress: control.latest_progress(),
    };
    super::program_store::write_program_completion(&attempt.job_directory, completed.clone())?;
    Ok(completed)
}

pub async fn execute_and_complete_program_batch(
    attempt: DurableProgramAttempt,
    submission: ProgramBatchSubmission,
    lease: super::DurableAttemptLease,
) -> NativeExecutionResult<ProgramBatchExecution> {
    lease.validate(&attempt.job_directory, &attempt.request)?;
    use crate::process_provider::NativeProcessProvider;
    submission.validate()?;
    attempt
        .config
        .validate()
        .map_err(NativeExecutionError::Configuration)?;
    if attempt.schema_version != 1 || attempt.request.task != submission.task.request {
        return Err(NativeExecutionError::Protocol(
            "durable provider differs from original assigned invocation".into(),
        ));
    }
    let artifacts =
        crate::local_store::ArtifactStore::new(attempt.config.store_root.join("artifacts"))?;
    let objects = crate::FilesystemObjectStore::open(
        attempt.config.store_root.join("objects"),
        attempt.config.max_object_bytes,
    )
    .map_err(|error| NativeExecutionError::Protocol(error.to_string()))?;
    let control = super::control::DurableControl::for_attempt(&attempt, &lease)?;
    let cancellation =
        super::program_store::cancel_path(&attempt.job_directory, attempt.request.id);
    let provider = NativeProcessProvider {
        config: &attempt.config,
        artifacts: &artifacts,
        objects: &objects,
    };
    let execution = crate::process_provider::execute_attempt(
        &provider,
        &attempt.request,
        &control,
        Instant::now(),
    );
    tokio::pin!(execution);
    let observed = tokio::select! {
        observed = &mut execution => observed,
        result = super::control::watch(&cancellation, &attempt.request) => {
            control.stop(result);
            execution.await
        },
    };
    let response = observed
        .response
        .clone()
        .unwrap_or_else(|| WorkerResponse::Failure {
            message: observed
                .result
                .as_ref()
                .err()
                .cloned()
                .unwrap_or_else(|| "provider response is unavailable".into()),
        });
    let (_, report) = observed.into_report(&attempt.request, &control);
    // Cancellation/transport failure may follow an otherwise valid response.
    let response = if matches!(
        report.report,
        runmat_execution_runner::AttemptReport::Succeeded { .. }
    ) {
        response
    } else {
        WorkerResponse::Failure {
            message: match &report.report {
                runmat_execution_runner::AttemptReport::Failed { message, .. }
                | runmat_execution_runner::AttemptReport::Lost { message } => message.clone(),
                _ => "durable execution was cancelled".into(),
            },
        }
    };
    let latest_progress = control.latest_progress();
    let completed = ProgramBatchExecution {
        response,
        report,
        latest_progress,
    };
    // Publish before releasing physical ownership. A cold supervisor cannot see
    // an absent lease in the successful-report publication gap.
    super::program_store::write_program_completion(&attempt.job_directory, completed.clone())?;
    drop(lease);
    Ok(completed)
}
