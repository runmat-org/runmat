//! Physical durable-provider ownership, independent of reusable process IDs.
use std::path::{Path, PathBuf};

use runmat_execution::Digest;
use runmat_execution_runner::AttemptRequest;
use runmat_filesystem::ExclusiveFileLock;

use super::filesystem::io_error;
use crate::{NativeExecutionError, NativeExecutionResult};

mod script;
pub(crate) use script::DurableScriptWorkerGrant;
#[cfg(target_os = "linux")]
mod shared_roots;
#[cfg(target_os = "linux")]
pub use shared_roots::DurableSelectedSharedRoots;

/// Construction requires the original persisted assignment and its kernel lock.
/// This guard is neither cloneable nor serializable. Hold it through publication
/// of the original terminal report; PID metadata is only a display hint.
pub struct DurableAttemptLease {
    request: AttemptRequest,
    graph_hook_capture: GraphHookCapture,
    directory: PathBuf,
    job_id: Option<runmat_execution::JobId>,
    #[cfg(target_os = "linux")]
    shared_root_transfer_selected: std::sync::OnceLock<()>,
    #[cfg(target_os = "linux")]
    received_driver_shared_roots: Option<crate::shared_root_transfer::ReceivedDriverSharedRoots>,
    _guard: ExclusiveFileLock,
}

enum GraphHookCapture {
    Unbound,
    Verified(Option<Digest>),
}

impl std::fmt::Debug for DurableAttemptLease {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("DurableAttemptLease")
            .field("attempt_id", &self.request.id)
            .finish_non_exhaustive()
    }
}

impl DurableAttemptLease {
    /// Bind a job only after the driver has verified its persisted request and
    /// original assignment. The directory check prevents a foreign handle from
    /// being attached to an otherwise valid physical attempt lease.
    pub(super) fn acquire_for_job(
        directory: &Path,
        request: &AttemptRequest,
        job_id: runmat_execution::JobId,
    ) -> NativeExecutionResult<Self> {
        if directory.file_name().and_then(|name| name.to_str()) != Some(job_id.to_string().as_str())
        {
            return Err(NativeExecutionError::Configuration(
                "durable job identity differs from its verified request directory".into(),
            ));
        }
        let mut lease = Self::acquire(directory, request)?;
        lease.job_id = Some(job_id);
        Ok(lease)
    }

    pub(super) fn job_id(&self) -> Option<runmat_execution::JobId> {
        self.job_id
    }

    pub(super) fn acquire(
        directory: &Path,
        request: &AttemptRequest,
    ) -> NativeExecutionResult<Self> {
        let started = std::time::Instant::now();
        let claimed = super::driver_files::marker_path(directory, Some(request.id));
        let closed = closed_path(directory, request);
        let guard = loop {
            // An attempt gets one physical execution. A released old lease is
            // not authority to replay the same assignment after a provider loss.
            if claimed.try_exists().map_err(io_error)? {
                return Err(NativeExecutionError::Configuration(
                    "original durable attempt already claimed its physical provider".into(),
                ));
            }
            if closed.try_exists().map_err(io_error)? {
                return Err(NativeExecutionError::Configuration(
                    "original durable attempt was closed before provider admission".into(),
                ));
            }
            if let Some(guard) =
                ExclusiveFileLock::try_acquire(&path(directory, request)).map_err(io_error)?
            {
                // A competing provider may have published before releasing.
                if claimed.try_exists().map_err(io_error)? {
                    return Err(NativeExecutionError::Configuration(
                        "original durable provider claim prevents attempt replay".into(),
                    ));
                }
                if closed.try_exists().map_err(io_error)? {
                    return Err(NativeExecutionError::Configuration(
                        "original durable attempt was closed before provider admission".into(),
                    ));
                }
                break guard;
            }
            // A supervisor's lock probe is transient. Do not confuse it with
            // a second provider; wait only within the existing launch grace.
            if started.elapsed().as_millis()
                >= u128::from(super::service::STARTING_RECOVERY_GRACE_MILLIS)
            {
                return Err(NativeExecutionError::Configuration(
                    "original durable provider ownership cannot be acquired".into(),
                ));
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        };
        Ok(Self {
            request: request.clone(),
            graph_hook_capture: GraphHookCapture::Unbound,
            directory: directory.to_path_buf(),
            job_id: None,
            #[cfg(target_os = "linux")]
            shared_root_transfer_selected: std::sync::OnceLock::new(),
            #[cfg(target_os = "linux")]
            received_driver_shared_roots: None,
            _guard: guard,
        })
    }

    pub(super) fn with_original_graph_hook_capture(
        mut self,
        hooks: Option<&super::ExplicitGraphTaskHooks>,
    ) -> NativeExecutionResult<Self> {
        if !matches!(self.graph_hook_capture, GraphHookCapture::Unbound) || self.job_id.is_none() {
            return Err(NativeExecutionError::Protocol(
                "Graph attachments require a single capture of the original durable job".into(),
            ));
        }
        self.graph_hook_capture = GraphHookCapture::Verified(graph_hook_identity(hooks)?);
        Ok(self)
    }

    pub(super) fn validate_graph_hook_capture(
        &self,
        hooks: Option<&super::ExplicitGraphTaskHooks>,
    ) -> NativeExecutionResult<()> {
        let GraphHookCapture::Verified(original) = &self.graph_hook_capture else {
            return Err(NativeExecutionError::Protocol(
                "durable Graph attempt has no original attachment capture".into(),
            ));
        };
        if original != &graph_hook_identity(hooks)? {
            return Err(NativeExecutionError::Protocol(
                "durable Graph hook files differ from the original retained request".into(),
            ));
        }
        Ok(())
    }

    pub(super) fn validate(
        &self,
        directory: &Path,
        request: &AttemptRequest,
    ) -> NativeExecutionResult<()> {
        if self.directory != directory || self.request != *request {
            return Err(NativeExecutionError::Configuration(
                "physical durable lease differs from the original assignment".into(),
            ));
        }
        Ok(())
    }
}

/// The supervisor holds the same kernel lock as the provider while checking
/// for a final report and closing the attempt to late admission.
pub(super) struct UnownedAttempt {
    closed_path: PathBuf,
    _guard: ExclusiveFileLock,
}

impl UnownedAttempt {
    pub(super) fn is_closed(&self) -> NativeExecutionResult<bool> {
        self.closed_path.try_exists().map_err(io_error)
    }

    pub(super) fn close(&self) -> NativeExecutionResult<()> {
        // Existing identical publication is reaffirmed after a restart before
        // the scheduler can record loss. The path names the exact attempt.
        super::filesystem::immutable_json(&self.closed_path, &1_u16)
    }
}

pub(super) fn probe_unowned(
    directory: &Path,
    request: &AttemptRequest,
) -> NativeExecutionResult<Option<UnownedAttempt>> {
    Ok(ExclusiveFileLock::try_acquire(&path(directory, request))
        .map_err(io_error)?
        .map(|guard| UnownedAttempt {
            closed_path: closed_path(directory, request),
            _guard: guard,
        }))
}

fn graph_hook_identity(
    hooks: Option<&super::ExplicitGraphTaskHooks>,
) -> NativeExecutionResult<Option<Digest>> {
    hooks
        .map(super::ExplicitGraphTaskHooks::capture_identity)
        .transpose()
        .map_err(NativeExecutionError::Protocol)
}

/// Probe the original persistent inode without replacing or deleting it.
/// `false` means the provider guard is absent; it does not prove its descendants
/// exited, recover missing consumption, or establish terminal result authority.
pub(super) fn is_owned(directory: &Path, request: &AttemptRequest) -> NativeExecutionResult<bool> {
    Ok(probe_unowned(directory, request)?.is_none())
}

pub(super) fn has_closure(
    directory: &Path,
    request: &AttemptRequest,
) -> NativeExecutionResult<bool> {
    closed_path(directory, request)
        .try_exists()
        .map_err(io_error)
}

fn path(directory: &Path, request: &AttemptRequest) -> PathBuf {
    directory.join(format!("{}.provider.lock", request.id))
}

fn closed_path(directory: &Path, request: &AttemptRequest) -> PathBuf {
    directory.join(format!("{}.provider-closed.json", request.id))
}

#[cfg(all(test, unix))]
mod tests;
