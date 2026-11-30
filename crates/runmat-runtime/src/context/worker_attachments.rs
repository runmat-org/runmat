//! Host-issued attachment roots bound to the exact worker invocation.
//!
//! This view does not stage files or discover paths. An execution host may
//! issue it only after authenticating captured attachments and materializing
//! them in a separate retained root. Program/foreign staging is not evidence
//! of a job attachment root.
use super::{RuntimeContext, RuntimeContextState};
use runmat_execution::{cancellation::CancellationToken, JobId, ProgramExecutionAssignment};
use runmat_filesystem::{is_portable_relative, InvocationFilesystem};
use std::{
    collections::BTreeMap,
    io,
    path::{Component, Path, PathBuf},
    rc::Rc,
    sync::{Arc, Weak},
};

mod task_hooks;
pub use task_hooks::{CapturedTaskHookSource, SelectedAttachedTaskHook, WorkerTaskHook};

pub const MAX_WORKER_ATTACHMENT_ENTRIES: usize = 4096;
pub const MAX_WORKER_ATTACHMENT_PATH_BYTES: usize = 32768;
pub const MAX_WORKER_ATTACHMENT_METADATA_BYTES: usize = 16 * 1024 * 1024;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct WorkerAttachmentInvocation {
    assignment: Option<ProgramExecutionAssignment>,
    job: Option<JobId>,
}

impl WorkerAttachmentInvocation {
    pub fn new(
        assignment: Option<ProgramExecutionAssignment>,
        job: Option<JobId>,
    ) -> Result<Self, String> {
        if assignment.is_none() && job.is_none() {
            return Err("an attachment root requires a worker or durable job invocation".into());
        }
        if let Some(assignment) = &assignment {
            assignment.validate().map_err(|error| error.to_string())?;
        }
        Ok(Self { assignment, job })
    }
    pub(super) fn matches(&self, runtime: &RuntimeContext) -> bool {
        self.assignment.as_ref() == runtime.state().execution_assignment.borrow().as_ref()
            && self.job == runtime.execution_job()
    }
}

/// An explicitly selected top-level attachment. Directory children do not
/// become additional lookup entries merely because they are materialized.
#[derive(Clone, Debug)]
pub struct WorkerAttachedFile {
    pub logical_name: String,
    pub destination: PathBuf,
}

/// Trusted host boundary. The implementation retains the actual private root
/// lease and exposes attachment objects only, never foreign artifacts, source
/// roots, credentials or process scratch. Paths must remain valid while this
/// owner is retained; validating bytes/symlink confinement is the stager's job.
/// Root and entry metadata are immutable for the lifetime of this owner.
pub trait RuntimeWorkerAttachmentRoot: std::fmt::Debug {
    fn root(&self) -> &Path;
    fn top_level_entries(&self) -> &[WorkerAttachedFile];

    /// Exact direct-child hook name certified by the private manifest
    /// stager, including its explicitly selected parent. Descendants are
    /// never searched. This reports an identity, not a readable pathname.
    fn direct_folder_hook_name(&self, _kind: WorkerTaskHook) -> Option<&str> {
        None
    }

    /// Isolated durable Scripts may only read the files in this host-issued
    /// attempt root. Implementations must bind the exact staged inventory and
    /// refuse acquisition/read after the private lease or cancellation ends.
    fn script_read_filesystem(
        &self,
        _lifetime: Weak<()>,
        _cancellation: CancellationToken,
    ) -> io::Result<InvocationFilesystem> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "attachment host has no isolated Script read service",
        ))
    }
}

#[derive(Debug)]
pub struct CapturedWorkerAttachments {
    invocation: WorkerAttachmentInvocation,
    root: Option<Rc<dyn RuntimeWorkerAttachmentRoot>>,
    task_hooks: BTreeMap<WorkerTaskHook, CapturedTaskHookSource>,
    /// Hooks the client found in `AdditionalPaths` or the installation
    /// folder; one runs only when `task_hooks` has none of its kind.
    search_path_task_hooks: BTreeMap<WorkerTaskHook, CapturedTaskHookSource>,
    complete_graph_hook_inventory: bool,
}

impl CapturedWorkerAttachments {
    /// Verify a Script receipt before passing it into an isolated Script
    /// Runtime whose assignment has not been installed yet. The receipt is
    /// the certified hook inventory: staged files with their hook sources, or
    /// the empty inventory when the job attached nothing.
    pub fn is_script_data_for(&self, assignment: &ProgramExecutionAssignment, job: JobId) -> bool {
        self.invocation.assignment.as_ref() == Some(assignment)
            && self.invocation.job == Some(job)
            && self.complete_graph_hook_inventory
    }

    /// Whether this receipt owns staged attachment files. A certified empty
    /// hook inventory has none.
    pub fn has_staged_root(&self) -> bool {
        self.root.is_some()
    }

    /// Called by the host after captured-byte admission and private staging.
    /// These structural checks do not authenticate an arbitrary filesystem root.
    pub fn from_host_root(
        invocation: WorkerAttachmentInvocation,
        root: Rc<dyn RuntimeWorkerAttachmentRoot>,
    ) -> Result<Self, String> {
        if !root.root().is_absolute()
            || !normal_absolute(root.root())
            || root.root().as_os_str().len() > MAX_WORKER_ATTACHMENT_PATH_BYTES
        {
            return Err(
                "attachment host root must be an absolute normalized worker-local path".into(),
            );
        }
        if root.top_level_entries().len() > MAX_WORKER_ATTACHMENT_ENTRIES {
            return Err("attachment top-level entry count exceeds its bound".into());
        }
        let mut names = std::collections::BTreeSet::new();
        let mut destinations = std::collections::BTreeSet::new();
        let mut metadata_bytes = root.root().as_os_str().len();
        for entry in root.top_level_entries() {
            let name = &entry.logical_name;
            if !is_portable_relative(name) {
                return Err(
                    "attachment logical name must be a normalized portable relative path".into(),
                );
            }
            let relative = entry
                .destination
                .strip_prefix(root.root())
                .map_err(|_| "attachment destination is outside its retained root")?;
            metadata_bytes = metadata_bytes
                .checked_add(name.len())
                .and_then(|bytes| bytes.checked_add(entry.destination.as_os_str().len()))
                .ok_or("attachment metadata byte length overflow")?;
            if metadata_bytes > MAX_WORKER_ATTACHMENT_METADATA_BYTES
                || entry.destination.as_os_str().len() > MAX_WORKER_ATTACHMENT_PATH_BYTES
            {
                return Err("attachment path metadata exceeds its host-view byte bound".into());
            }
            if relative.as_os_str().is_empty()
                || !relative
                    .components()
                    .all(|part| matches!(part, Component::Normal(_)))
                || !names.insert(name.as_str())
                || !destinations.insert(entry.destination.as_path())
            {
                return Err("attachment destination/name is duplicated, unnormalized or not inside the retained root".into());
            }
        }
        drop(names);
        drop(destinations);
        Ok(Self {
            invocation,
            root: Some(root),
            task_hooks: BTreeMap::new(),
            search_path_task_hooks: BTreeMap::new(),
            complete_graph_hook_inventory: false,
        })
    }

    pub(crate) fn root(&self) -> &Path {
        self.root
            .as_ref()
            .expect("selected attachment folder")
            .root()
    }
    pub(crate) fn entries(&self) -> &[WorkerAttachedFile] {
        self.root
            .as_ref()
            .map_or(&[], |root| root.top_level_entries())
    }
}

fn normal_absolute(path: &Path) -> bool {
    path.components()
        .all(|part| !matches!(part, Component::ParentDir | Component::CurDir))
}

#[must_use]
pub struct WorkerAttachmentsGuard {
    state: Rc<RuntimeContextState>,
    previous: Option<Rc<CapturedWorkerAttachments>>,
    previous_filesystem: Option<ScriptAttachmentFilesystem>,
    lifetime: Option<Arc<()>>,
}

pub(super) struct ScriptAttachmentFilesystem {
    filesystem: InvocationFilesystem,
    cancellation: CancellationToken,
}

impl std::fmt::Debug for ScriptAttachmentFilesystem {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ScriptAttachmentFilesystem")
            .finish_non_exhaustive()
    }
}

impl Drop for WorkerAttachmentsGuard {
    fn drop(&mut self) {
        drop(self.lifetime.take());
        *self.state.script_attachment_filesystem.borrow_mut() = self.previous_filesystem.take();
        *self.state.worker_attachments.borrow_mut() = self.previous.take();
    }
}

impl RuntimeContext {
    /// Install a host-issued receipt for one exact invocation extent. An inner
    /// task cannot read its caller's root because every lookup rechecks identity.
    pub fn enter_worker_attachments(
        &self,
        attachments: Option<Rc<CapturedWorkerAttachments>>,
    ) -> WorkerAttachmentsGuard {
        WorkerAttachmentsGuard {
            state: Rc::clone(self.state()),
            previous: self.state().worker_attachments.replace(attachments),
            previous_filesystem: self.state().script_attachment_filesystem.replace(None),
            lifetime: None,
        }
    }

    /// Adopt the already-verified Script data receipt before publishing the
    /// child frame. The resolver exposes it only inside its matched assignment.
    pub fn enter_selected_script_attachments(
        &self,
        attachments: Rc<CapturedWorkerAttachments>,
    ) -> Result<WorkerAttachmentsGuard, crate::RuntimeError> {
        let invalid = |message: String| {
            crate::build_runtime_error(message)
                .with_identifier("RunMat:GraphScriptWorkerAuthority")
                .build()
        };
        if !self.service_ports().accepts_script_attachment_filesystem()
            || !attachments.complete_graph_hook_inventory
            || attachments.invocation.job.is_none()
            || !attachments
                .invocation
                .assignment
                .as_ref()
                .is_some_and(|assignment| {
                    assignment.backend == runmat_execution::PoolBackend::LocalProcesses
                })
        {
            return Err(invalid(
                "invalid isolated Script attachment filesystem owner".into(),
            ));
        }
        let lifetime = Arc::new(());
        let cancellation = self.cancellation();
        let cancelled = || {
            crate::execution::ExecutionServiceError::Cancelled
                .into_runtime_error_in_context(Some(self))
        };
        if cancellation.is_cancelled() {
            return Err(cancelled());
        }
        let root = attachments
            .root
            .as_ref()
            .ok_or_else(|| invalid("selected Script attachments have no staged root".into()))?;
        let filesystem =
            root.script_read_filesystem(Arc::downgrade(&lifetime), cancellation.clone());
        if cancellation.is_cancelled() {
            return Err(cancelled());
        }
        let filesystem = filesystem.map_err(|error| invalid(error.to_string()))?;
        let mut guard = self.enter_worker_attachments(Some(attachments));
        *self.state().script_attachment_filesystem.borrow_mut() =
            Some(ScriptAttachmentFilesystem {
                filesystem,
                cancellation,
            });
        guard.lifetime = Some(lifetime);
        Ok(guard)
    }

    /// A local batch Script job (MATLAB workers on the client's machine)
    /// keeps the native filesystem, started at the job's `CurrentFolder`.
    /// When the job staged attached files, its staged root is served
    /// read-only from the host's inventory and the root's parent staging
    /// folder is hidden. Returns the job runtime and its attachment extent;
    /// the files stay readable while the guard is retained.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn enter_local_script_job(
        self,
        attachments: Option<Rc<CapturedWorkerAttachments>>,
        job: JobId,
        current_folder: PathBuf,
    ) -> Result<(RuntimeContext, Option<WorkerAttachmentsGuard>), crate::RuntimeError> {
        let invalid = |message: &str| {
            crate::build_runtime_error(message)
                .with_identifier("RunMat:GraphScriptWorkerAuthority")
                .build()
        };
        let staged = attachments
            .as_ref()
            .filter(|receipt| receipt.has_staged_root())
            .cloned();
        let Some(receipt) = staged else {
            let services = super::RuntimeSelectedLocalServices::for_local_job(job, current_folder)?;
            let ports = self
                .service_ports()
                .clone()
                .with_selected_local_services(services);
            let runtime = self.with_service_ports(ports);
            let guard = attachments.map(|receipt| runtime.enter_worker_attachments(Some(receipt)));
            return Ok((runtime, guard));
        };
        if !receipt.complete_graph_hook_inventory
            || receipt.invocation.job.is_none()
            || !receipt
                .invocation
                .assignment
                .as_ref()
                .is_some_and(|assignment| {
                    assignment.backend == runmat_execution::PoolBackend::LocalProcesses
                })
        {
            return Err(invalid("invalid local Script attachment filesystem owner"));
        }
        let cancellation = self.cancellation();
        let cancelled = || {
            crate::execution::ExecutionServiceError::Cancelled
                .into_runtime_error_in_context(Some(&self))
        };
        if cancellation.is_cancelled() {
            return Err(cancelled());
        }
        let lifetime = Arc::new(());
        let root = receipt
            .root
            .as_ref()
            .ok_or_else(|| invalid("selected Script attachments have no staged root"))?;
        let attached = root
            .script_read_filesystem(Arc::downgrade(&lifetime), cancellation.clone())
            .map_err(|error| invalid(&error.to_string()))?;
        if cancellation.is_cancelled() {
            return Err(cancelled());
        }
        let services = super::RuntimeSelectedLocalServices::for_local_job_with_attachments(
            job,
            current_folder,
            Some((Arc::clone(attached.provider()), root.root())),
        )?;
        let ports = self
            .service_ports()
            .clone()
            .with_selected_local_services(services);
        let runtime = self.with_service_ports(ports);
        let mut guard = runtime.enter_worker_attachments(Some(receipt));
        guard.lifetime = Some(lifetime);
        Ok((runtime, Some(guard)))
    }

    pub(super) fn selected_script_attachment_filesystem(&self) -> Option<InvocationFilesystem> {
        if self.is_cancelled()
            || !self.service_ports().accepts_script_attachment_filesystem()
            || self.worker_attachments().is_none()
        {
            return None;
        }
        self.state()
            .script_attachment_filesystem
            .borrow()
            .as_ref()
            .filter(|owner| owner.cancellation.same_generation(&self.cancellation()))
            .map(|owner| owner.filesystem.clone())
    }
    pub(crate) fn worker_attachments(&self) -> Option<Rc<CapturedWorkerAttachments>> {
        self.worker_attachment_inventory()
            .filter(|receipt| receipt.root.is_some())
    }

    pub(super) fn worker_attachment_inventory(&self) -> Option<Rc<CapturedWorkerAttachments>> {
        self.state()
            .worker_attachments
            .borrow()
            .as_ref()
            .filter(|attachments| attachments.invocation.matches(self))
            .cloned()
    }

    pub(crate) fn is_worker_attachment_invocation(&self) -> bool {
        self.state().execution_assignment.borrow().is_some() || self.execution_job().is_some()
    }
}
