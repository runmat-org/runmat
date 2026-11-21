//! Host-issued attachment roots bound to the exact worker invocation.
//!
//! This view does not stage files or discover paths. An execution host may
//! issue it only after authenticating captured attachments and materializing
//! them in a separate retained root. Program/foreign staging is not evidence
//! of a job attachment root.
use super::{RuntimeContext, RuntimeContextState};
use runmat_execution::{JobId, ProgramExecutionAssignment};
use std::{
    collections::BTreeMap,
    path::{Component, Path, PathBuf},
    rc::Rc,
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
    fn matches(&self, runtime: &RuntimeContext) -> bool {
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
}

#[derive(Debug)]
pub struct CapturedWorkerAttachments {
    invocation: WorkerAttachmentInvocation,
    root: Rc<dyn RuntimeWorkerAttachmentRoot>,
    task_hooks: BTreeMap<WorkerTaskHook, CapturedTaskHookSource>,
}

impl CapturedWorkerAttachments {
    /// Verify an ordinary data receipt before passing it into an isolated
    /// Script Runtime whose assignment has not been installed yet.
    pub fn is_script_data_for(
        &self,
        assignment: &ProgramExecutionAssignment,
        job: JobId,
    ) -> bool {
        self.invocation.assignment.as_ref() == Some(assignment)
            && self.invocation.job == Some(job)
            && self.task_hooks.is_empty()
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
            if name.is_empty()
                || name.len() > 4096
                || name.contains(['\\', '\0', ':'])
                || name.starts_with('/')
                || name
                    .split('/')
                    .any(|part| part.is_empty() || matches!(part, "." | ".."))
            {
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
            root,
            task_hooks: BTreeMap::new(),
        })
    }

    pub(crate) fn root(&self) -> &Path {
        self.root.root()
    }
    pub(crate) fn entries(&self) -> &[WorkerAttachedFile] {
        self.root.top_level_entries()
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
}
impl Drop for WorkerAttachmentsGuard {
    fn drop(&mut self) {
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
        }
    }
    pub(crate) fn worker_attachments(&self) -> Option<Rc<CapturedWorkerAttachments>> {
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
