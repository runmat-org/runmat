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

/// One explicit top-level attachment and the exact text retained by its
/// trusted capture host. The digest comes from that capture, not a path lookup.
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
    /// Add explicitly captured hook code to the same attachment receipt that
    /// owns staged data. Only the trusted host that captured the immutable job
    /// attachment manifest can provide this code. The host must resolve the
    /// full attached tier, including eligible directory contents, before
    /// naming a winner. This receipt admits explicit top-level files only
    /// and never reopens a destination to complete that search.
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
            let mut candidates = receipt
                .entries()
                .iter()
                .filter(|entry| entry.logical_name.rsplit('/').next() == Some(kind.file_name()));
            if !candidates
                .next()
                .is_some_and(|entry| entry.logical_name == source.logical_name)
                || candidates.next().is_some()
            {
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
}

/// A selected source retains its original attachment root. A later use must
/// still be in that exact invocation and attachment selection.
#[derive(Debug)]
pub struct SelectedAttachedTaskHook {
    receipt: Rc<CapturedWorkerAttachments>,
    kind: WorkerTaskHook,
    session: Weak<()>,
    cancellation: CancellationToken,
}

impl SelectedAttachedTaskHook {
    pub fn source<'a>(
        &'a self,
        runtime: &RuntimeContext,
    ) -> Result<&'a CapturedTaskHookSource, String> {
        if !self.session.ptr_eq(&runtime.session_lease())
            || !self.cancellation.same_generation(&runtime.cancellation())
            || !runtime
                .worker_attachments()
                .is_some_and(|current| Rc::ptr_eq(&current, &self.receipt))
        {
            return Err("the selected attached task hook owner changed".into());
        }
        self.receipt
            .task_hooks
            .get(&self.kind)
            .ok_or_else(|| "the selected attached task hook source is absent".into())
    }
}

impl RuntimeContext {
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
        Ok(SelectedAttachedTaskHook {
            receipt,
            kind,
            session: self.session_lease(),
            cancellation: self.cancellation(),
        })
    }
}
