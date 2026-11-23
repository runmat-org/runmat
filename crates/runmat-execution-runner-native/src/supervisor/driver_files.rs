//! Frozen driver invocation and marker files; job retention belongs to JobStore.
use super::filesystem::{atomic_json, io_error, read_json};
use super::model::DurableProgramAttempt;
use super::model::{BatchDriverInvocation, BatchSubmission, DriverCompletion, DriverMarker};
use super::program_store::{load_assignment, validate_assignment};
use super::store::{PersistedRequest, PersistedWorkload};
use super::DurableAttemptLease;
use crate::{NativeExecutionError, NativeExecutionResult};
use runmat_execution::{identity::AttemptId, Digest, JobId};
use std::path::{Path, PathBuf};

pub(super) fn write_completion(
    job_dir: &Path,
    completion: &DriverCompletion,
) -> NativeExecutionResult<()> {
    atomic_json(&job_dir.join("completion.json"), completion)
}

pub(super) fn write_driver_marker(
    job_dir: &Path,
    process_id: u32,
    attempt_id: Option<runmat_execution::identity::AttemptId>,
) -> NativeExecutionResult<()> {
    if process_id == 0 {
        return Err(NativeExecutionError::Protocol(
            "durable driver process id must be non-zero".into(),
        ));
    }
    atomic_json(
        &marker_path(job_dir, attempt_id),
        &DriverMarker {
            schema_version: if attempt_id.is_some() { 3 } else { 2 },
            process_id,
            attempt_id,
        },
    )
}

pub(super) fn marker_path(
    job_dir: &Path,
    attempt: Option<runmat_execution::identity::AttemptId>,
) -> PathBuf {
    match attempt {
        Some(id) => job_dir.join(format!("{id}.driver.json")),
        None => job_dir.join("driver.json"),
    }
}

#[cfg(any(test, not(target_os = "linux")))]
pub(super) fn load_driver_invocation(
    job_dir: &Path,
    assigned: Option<AttemptId>,
) -> NativeExecutionResult<BatchDriverInvocation> {
    load_driver_invocation_with(job_dir, assigned, read_json)
}

#[cfg(any(test, not(target_os = "linux")))]
pub(super) fn load_driver_invocation_with(
    job_dir: &Path,
    assigned: Option<AttemptId>,
    read_request: impl FnOnce(&Path) -> NativeExecutionResult<PersistedRequest>,
) -> NativeExecutionResult<BatchDriverInvocation> {
    load_driver_invocation_inner(
        job_dir,
        assigned,
        read_request,
        #[cfg(target_os = "linux")]
        None,
    )
}

#[cfg(target_os = "linux")]
pub(super) fn load_driver_invocation_with_bootstrap(
    job_dir: &Path,
    assigned: Option<AttemptId>,
) -> NativeExecutionResult<(
    BatchDriverInvocation,
    Option<super::driver_shared_roots::PendingCommit>,
)> {
    let mut pending_commit = None;
    let invocation =
        load_driver_invocation_inner(job_dir, assigned, read_json, Some(&mut pending_commit))?;
    Ok((invocation, pending_commit))
}

fn load_driver_invocation_inner(
    job_dir: &Path,
    assigned: Option<AttemptId>,
    read_request: impl FnOnce(&Path) -> NativeExecutionResult<PersistedRequest>,
    #[cfg(target_os = "linux")] pending_commit: Option<
        &mut Option<super::driver_shared_roots::PendingCommit>,
    >,
) -> NativeExecutionResult<BatchDriverInvocation> {
    if !job_dir.is_absolute() {
        return Err(NativeExecutionError::Configuration(
            "durable driver job directory must be absolute".into(),
        ));
    }
    let directory_id: JobId = job_dir
        .file_name()
        .and_then(|name| name.to_str())
        .and_then(|name| name.parse().ok())
        .ok_or_else(|| invalid("durable driver job directory has no valid job identity"))?;
    // Claim the exact routed attempt before reading or hashing the workload.
    // This reservation stays private until the full request authenticates its
    // task. The provider marker is written only after that authentication.
    let pending = assigned
        .map(|id| -> NativeExecutionResult<_> {
            let attempt = load_assignment(job_dir, id)?;
            let lease =
                DurableAttemptLease::acquire_for_job(job_dir, &attempt.request, directory_id)?;
            Ok((attempt, lease))
        })
        .transpose()?;
    let request = read_request(&job_dir.join("request.json"))?;
    if request.schema_version != 1 || request.handle.id != directory_id {
        return Err(NativeExecutionError::Protocol(
            "durable driver request identity is invalid".into(),
        ));
    }
    if request.graph_shared_roots.is_some() {
        if !matches!(&request.workload, PersistedWorkload::Graph { submission }
            if submission.task.is_some() && !submission.is_script_workspace())
        {
            return Err(invalid(
                "shared roots require an original assigned Graph job",
            ));
        }
        #[cfg(not(target_os = "linux"))]
        return Err(invalid(
            "detached shared directory startup is only supported on Linux",
        ));
        #[cfg(target_os = "linux")]
        if pending_commit.is_none() {
            return Err(invalid(
                "selected shared directories require the original detached bootstrap",
            ));
        }
    }
    match request.workload {
        PersistedWorkload::Script {
            source_digest,
            source_name,
            arguments,
            working_directory,
        } => {
            require_legacy_invocation(pending)?;
            if !super::model::valid_source_name(&source_name) {
                return Err(NativeExecutionError::Protocol(
                    "frozen source name is invalid".into(),
                ));
            }
            let source_path = job_dir.join(&source_name);
            let source = runmat_filesystem::NativeFsProvider
                .read_bounded_sync(&source_path, super::model::MAX_BATCH_SOURCE_BYTES as u64)
                .map_err(io_error)?;
            if Digest::sha256(&source) != source_digest {
                return Err(NativeExecutionError::Protocol(
                    "durable driver source no longer matches its frozen request".into(),
                ));
            }
            let submission = BatchSubmission {
                source_name,
                source,
                arguments,
                working_directory,
                idempotency_key: None,
                retention_millis: request.retention_millis,
            };
            submission.validate()?;
            if super::store::bind_organization(
                submission.request_digest()?,
                request.local_fea_organization,
            ) != request.request_digest
            {
                return Err(NativeExecutionError::Protocol(
                    "durable driver request no longer matches its identity".into(),
                ));
            }
            Ok(BatchDriverInvocation::Script {
                job_directory: job_dir.to_path_buf(),
                source_path,
                arguments: submission.arguments,
                working_directory: PathBuf::from(submission.working_directory),
            })
        }
        PersistedWorkload::Program { mut submission } => {
            submission.idempotency_key = None;
            submission.validate()?;
            if super::store::bind_organization(
                submission.request_digest()?,
                request.local_fea_organization,
            ) != request.request_digest
            {
                return Err(NativeExecutionError::Protocol(
                    "durable program request no longer matches its identity".into(),
                ));
            }
            let (attempt, lease) = bind_assignment(pending, &submission.task)?;
            Ok(BatchDriverInvocation::Program {
                job_directory: job_dir.to_path_buf(),
                attempt: Box::new(attempt),
                submission,
                lease: Box::new(lease),
            })
        }
        PersistedWorkload::Graph { mut submission } => {
            submission.idempotency_key = None;
            submission.validate_retained()?;
            let digest = submission.request_digest()?;
            let selected_digest = request
                .graph_shared_roots
                .as_ref()
                .map(|roots| roots.bind_request(digest))
                .transpose()?
                .unwrap_or(digest);
            if super::store::bind_organization(selected_digest, request.local_fea_organization)
                != request.request_digest
            {
                return Err(NativeExecutionError::Protocol(
                    "durable graph request no longer matches its identity".into(),
                ));
            }
            if let Some(task) = &submission.task {
                let (attempt, lease) = bind_assignment(pending, task)?;
                let lease = lease
                    .with_original_graph_hook_capture(submission.attached_task_hooks.as_ref())?;
                #[cfg(target_os = "linux")]
                let lease = if let Some(retained) = &request.graph_shared_roots {
                    let record: super::LocalJobRecord = read_json(&job_dir.join("record.json"))?;
                    record.validate()?;
                    if record.handle != request.handle
                        || record.request_digest != request.request_digest
                        || record.local_fea_organization != request.local_fea_organization
                        || record.workload_kind != super::LocalJobWorkloadKind::Graph
                        || record.state.is_terminal()
                    {
                        return Err(invalid(
                            "shared directories differ from the original retained Graph record",
                        ));
                    }
                    let (roots, commit) = super::driver_shared_roots::receive(
                        retained,
                        &attempt,
                        directory_id,
                        digest,
                    )?;
                    let mut lease = lease;
                    lease.install_driver_shared_roots(roots)?;
                    *pending_commit.expect("selected driver bootstrap owner was checked") =
                        Some(commit);
                    lease
                } else {
                    lease
                };
                return Ok(BatchDriverInvocation::GraphTask {
                    job_directory: job_dir.to_path_buf(),
                    attempt: Box::new(attempt),
                    submission,
                    lease: Box::new(lease),
                });
            }
            require_legacy_invocation(pending)?;
            Ok(BatchDriverInvocation::Graph {
                job_directory: job_dir.to_path_buf(),
                job_id: request.handle.id,
                submission,
            })
        }
    }
}

fn bind_assignment(
    pending: Option<(DurableProgramAttempt, DurableAttemptLease)>,
    task: &runmat_execution_runner::TaskSubmission,
) -> NativeExecutionResult<(DurableProgramAttempt, DurableAttemptLease)> {
    let (attempt, lease) = pending
        .ok_or_else(|| invalid("durable provider lacks its original assignment identity"))?;
    validate_assignment(&attempt, task)?;
    Ok((attempt, lease))
}

fn require_legacy_invocation(
    pending: Option<(DurableProgramAttempt, DurableAttemptLease)>,
) -> NativeExecutionResult<()> {
    if pending.is_some() {
        return Err(invalid(
            "legacy driver invocation carries a retained assignment",
        ));
    }
    Ok(())
}

fn invalid(message: &str) -> NativeExecutionError {
    NativeExecutionError::Protocol(message.into())
}
