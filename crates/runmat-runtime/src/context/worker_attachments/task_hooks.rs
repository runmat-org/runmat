//! Exact attached hook sources from the retained job snapshot. A staged path
//! or the caller's ordinary search path cannot supply an executable hook.

use super::*;
use runmat_execution::{cancellation::CancellationToken, Digest};
use std::sync::{Arc, Weak};

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum WorkerTaskHook {
    Startup,
    Finish,
}

impl WorkerTaskHook {
    pub fn file_name(self) -> &'static str {
        match self {
            Self::Startup => "taskStartup.m",
            Self::Finish => "taskFinish.m",
        }
    }
}

/// One hook on the explicitly attached path and the exact text retained by
/// its trusted capture host. The digest comes from capture, not path lookup.
#[derive(Clone)]
pub struct CapturedTaskHookSource {
    pub kind: WorkerTaskHook,
    pub logical_name: String,
    pub content_digest: Digest,
    pub text: Arc<str>,
}

impl std::fmt::Debug for CapturedTaskHookSource {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("CapturedTaskHookSource")
            .field("kind", &self.kind)
            .field("logical_name", &self.logical_name)
            .field("content_digest", &self.content_digest)
            .finish_non_exhaustive()
    }
}

impl CapturedWorkerAttachments {
    /// Only the host opening the exact verified durable Graph artifact may
    /// publish this root-free decision. It proves no files were selected; it
    /// cannot authorize a filesystem or an attachment folder projection.
    #[doc(hidden)]
    pub fn from_certified_empty_graph_hook_inventory(
        assignment: ProgramExecutionAssignment,
        job: JobId,
    ) -> Result<Self, String> {
        if assignment.backend != runmat_execution::PoolBackend::LocalProcesses {
            return Err("empty attached hook inventory requires an assigned local job".into());
        }
        Ok(Self {
            invocation: WorkerAttachmentInvocation::new(Some(assignment), Some(job))?,
            root: None,
            task_hooks: BTreeMap::new(),
            search_path_task_hooks: BTreeMap::new(),
            complete_graph_hook_inventory: true,
        })
    }

    /// The same certified inventory with the hooks the client found below
    /// `AttachedFiles` (MATLAB searches `AttachedFiles`, then
    /// `AdditionalPaths`, then the installation folder). Only a complete
    /// attached inventory can certify the miss that lets one of them run.
    #[doc(hidden)]
    pub fn with_search_path_task_hooks(
        &self,
        hooks: &[runmat_execution::SearchPathTaskHook],
    ) -> Result<Self, String> {
        if !self.complete_graph_hook_inventory || !self.search_path_task_hooks.is_empty() {
            return Err("search-path task hooks need the complete attached hook inventory".into());
        }
        runmat_execution::SearchPathTaskHook::validate_all(hooks)
            .map_err(|error| error.to_string())?;
        let mut search_path_task_hooks = BTreeMap::new();
        for hook in hooks {
            let kind = [WorkerTaskHook::Startup, WorkerTaskHook::Finish]
                .into_iter()
                .find(|kind| kind.file_name() == hook.file)
                .ok_or("a search-path task hook has no hook role")?;
            search_path_task_hooks.insert(
                kind,
                CapturedTaskHookSource {
                    kind,
                    logical_name: hook.origin.clone(),
                    content_digest: hook.digest,
                    text: Arc::from(hook.source.as_str()),
                },
            );
        }
        Ok(Self {
            invocation: self.invocation.clone(),
            root: self.root.clone(),
            task_hooks: self.task_hooks.clone(),
            search_path_task_hooks,
            complete_graph_hook_inventory: true,
        })
    }

    #[doc(hidden)]
    pub fn is_certified_empty_graph_hook_inventory_for(
        &self,
        assignment: Option<&ProgramExecutionAssignment>,
        job: Option<JobId>,
    ) -> bool {
        self.root.is_none()
            && self.complete_graph_hook_inventory
            && self.invocation.assignment.as_ref() == assignment
            && self.invocation.job == job
    }

    /// The durable Graph stager has checked its entire immutable attachment
    /// manifest, including eligible directory descendants, and supplied every
    /// permitted hook with its original bytes. Only that host can certify an
    /// absent hook in this tier. A partial or data-only receipt cannot.
    #[doc(hidden)]
    pub fn from_certified_graph_hook_inventory(
        invocation: WorkerAttachmentInvocation,
        root: Rc<dyn RuntimeWorkerAttachmentRoot>,
        sources: Vec<CapturedTaskHookSource>,
    ) -> Result<Self, String> {
        if !invocation.assignment.as_ref().is_some_and(|assignment| {
            assignment.backend == runmat_execution::PoolBackend::LocalProcesses
        }) {
            return Err(
                "the complete attached hook inventory requires an assigned local job".into(),
            );
        }
        let mut receipt = Self::from_host_root_with_task_hooks(invocation, root, sources)?;
        for kind in [WorkerTaskHook::Startup, WorkerTaskHook::Finish] {
            let has_candidate = receipt.attached_hook_name(kind)?.is_some();
            if has_candidate != receipt.task_hooks.contains_key(&kind) {
                return Err("the complete attached hook inventory omits a candidate".into());
            }
        }
        receipt.complete_graph_hook_inventory = true;
        Ok(receipt)
    }

    /// Add explicitly captured hook code to the same attachment receipt that
    /// owns staged data. Only the trusted host that captured the immutable job
    /// attachment manifest can provide this code. The host must resolve the
    /// full attached tier before naming a winner. This receipt never reopens
    /// a staged file or directory to complete that search.
    pub fn from_host_root_with_task_hooks(
        invocation: WorkerAttachmentInvocation,
        root: Rc<dyn RuntimeWorkerAttachmentRoot>,
        sources: Vec<CapturedTaskHookSource>,
    ) -> Result<Self, String> {
        if invocation.assignment.is_none() || invocation.job.is_none() {
            return Err("attached task hooks require the exact job and scheduled attempt".into());
        }
        if sources.len() > 2 {
            return Err("too many captured task hook sources".into());
        }
        let mut receipt = Self::from_host_root(invocation, root)?;
        let mut source_bytes = 0usize;
        for source in sources {
            let kind = source.kind;
            source_bytes = source_bytes
                .checked_add(source.text.len())
                .filter(|bytes| *bytes <= MAX_WORKER_ATTACHMENT_METADATA_BYTES)
                .ok_or("captured task hook source bytes exceed the host-view bound")?;
            if receipt.attached_hook_name(kind)? != Some(source.logical_name.as_str()) {
                return Err("task hook source must match one explicit captured attachment".into());
            }
            if source.content_digest != Digest::sha256(source.text.as_bytes()) {
                return Err("task hook text differs from its captured attachment digest".into());
            }
            if receipt.task_hooks.insert(kind, source).is_some() {
                return Err("captured task hook role is duplicated".into());
            }
        }
        Ok(receipt)
    }

    fn attached_hook_name(&self, kind: WorkerTaskHook) -> Result<Option<&str>, String> {
        let mut listed = self
            .entries()
            .iter()
            .filter(|entry| entry.logical_name.rsplit('/').next() == Some(kind.file_name()));
        let file = listed.next().map(|entry| entry.logical_name.as_str());
        let from_folder = self
            .root
            .as_ref()
            .and_then(|root| root.direct_folder_hook_name(kind));
        if listed.next().is_some() || (file.is_some() && from_folder.is_some()) {
            return Err("the attached hook role has more than one candidate".into());
        }
        if let Some(child) = from_folder {
            let (parent, basename) = child
                .rsplit_once('/')
                .ok_or("a folder hook must name its attached parent")?;
            if !is_portable_relative(child)
                || basename != kind.file_name()
                || !self
                    .entries()
                    .iter()
                    .any(|entry| entry.logical_name == parent)
            {
                return Err(
                    "the captured hook is not a direct child of a listed attachment".into(),
                );
            }
        }
        Ok(file.or(from_folder))
    }
}

/// A selected source retains its original attachment root. A later use must
/// still be in that exact invocation and attachment selection.
#[derive(Debug)]
pub struct SelectedAttachedTaskHook {
    receipt: Rc<CapturedWorkerAttachments>,
    kind: WorkerTaskHook,
    /// The hook came from `AdditionalPaths` or the installation folder.
    search_path: bool,
    session: Weak<()>,
    cancellation: CancellationToken,
}

impl SelectedAttachedTaskHook {
    pub fn kind(&self) -> WorkerTaskHook {
        self.kind
    }

    pub fn source<'a>(
        &'a self,
        runtime: &RuntimeContext,
    ) -> Result<&'a CapturedTaskHookSource, String> {
        // An AttachedFiles hook needs the materialized attachment root. A
        // search-path hook travels in the inventory itself, which can be the
        // certified empty inventory of a job without AttachedFiles.
        let current = if self.search_path {
            runtime.worker_attachment_inventory()
        } else {
            runtime.worker_attachments()
        };
        if !self.session.ptr_eq(&runtime.session_lease())
            || !self.cancellation.same_generation(&runtime.cancellation())
            || !current.is_some_and(|current| Rc::ptr_eq(&current, &self.receipt))
        {
            return Err("the selected attached task hook owner changed".into());
        }
        let hooks = if self.search_path {
            &self.receipt.search_path_task_hooks
        } else {
            &self.receipt.task_hooks
        };
        hooks
            .get(&self.kind)
            .ok_or_else(|| "the selected attached task hook source is absent".into())
    }
}

impl RuntimeContext {
    /// Search the first worker hook tier in the exact matching durable Graph
    /// attempt. `Ok(None)` is a certified miss in that one manifest; no
    /// receipt, a foreign attempt, or a partial inventory remains an error.
    #[doc(hidden)]
    pub fn resolve_certified_attached_task_hook(
        &self,
        kind: WorkerTaskHook,
    ) -> Result<Option<SelectedAttachedTaskHook>, String> {
        if self.is_cancelled() {
            return Err("the selected attached hook inventory is cancelled".into());
        }
        let receipt = self
            .worker_attachment_inventory()
            .filter(|receipt| receipt.complete_graph_hook_inventory)
            .ok_or("no complete attached hook inventory for this worker attempt")?;
        if receipt.task_hooks.contains_key(&kind) {
            return Ok(Some(self.bind_attached_task_hook(receipt, kind, false)));
        }
        // A certified AttachedFiles miss continues to the hooks the client
        // found in AdditionalPaths or the installation folder.
        Ok(receipt
            .search_path_task_hooks
            .contains_key(&kind)
            .then(|| self.bind_attached_task_hook(receipt, kind, true)))
    }

    /// Select the positively authenticated AttachedFiles tier. Neither an
    /// absent receipt nor absent captured code proves a hook does not exist:
    /// directory attachments, AdditionalPaths and installation defaults need
    /// their own authority before a caller may choose a lower tier.
    pub fn select_attached_task_hook(
        &self,
        kind: WorkerTaskHook,
    ) -> Result<SelectedAttachedTaskHook, String> {
        let receipt = self
            .worker_attachments()
            .filter(|receipt| receipt.task_hooks.contains_key(&kind))
            .ok_or("no authorized captured attachment for the selected task hook")?;
        Ok(self.bind_attached_task_hook(receipt, kind, false))
    }

    fn bind_attached_task_hook(
        &self,
        receipt: Rc<CapturedWorkerAttachments>,
        kind: WorkerTaskHook,
        search_path: bool,
    ) -> SelectedAttachedTaskHook {
        SelectedAttachedTaskHook {
            receipt,
            kind,
            search_path,
            session: self.session_lease(),
            cancellation: self.cancellation(),
        }
    }
}
