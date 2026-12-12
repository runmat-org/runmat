//! Bounded in-memory staging for the explicitly selected in-process authority.
use super::{check_resource, invalid, validate_receipt};
use crate::{
    workspace::{
        streaming::WorkspaceTransferCheckpoint, WorkspaceBudget, WorkspaceBudgetExceeded,
        WorkspaceCaptureRequest, WorkspaceEdit, WorkspacePublicationId,
        WorkspacePublicationOutcome, WorkspacePublicationRequest, WorkspaceRevision,
        WorkspaceSnapshot,
    },
    workspace_access::{LocalWorkspaceAuthority, WorkspaceResourceLimit},
    CapturedFsResourceLease, FsProvider, MemoryFsProvider,
};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    io::{self, ErrorKind},
    path::{Component, Path, PathBuf},
    sync::Arc,
};

/// The in-process journal that owns a local stage. A synchronous authority
/// (the Rust memory provider) answers in place. An asynchronous one keeps its
/// journal in the same process but answers through the provider's capture,
/// publish and receipt-lookup callbacks; the browser's in-memory and IndexedDB
/// workspaces declare this with `localWorkspaceTransactions`. Both commit one
/// conditional publication against the captured revision, so a stage commits
/// atomically or not at all on either route.
#[derive(Clone, Copy)]
pub(super) enum LocalAuthority<'a> {
    Synchronous(&'a dyn LocalWorkspaceAuthority),
    Asynchronous(&'a dyn FsProvider),
}

impl<'a> LocalAuthority<'a> {
    /// The provider's in-process authority, if it has one. A provider that
    /// offers both routes uses the synchronous one.
    pub(super) fn select(provider: &'a dyn FsProvider) -> Option<Self> {
        if let Some(authority) = provider.local_workspace_authority() {
            return Some(Self::Synchronous(authority));
        }
        provider
            .supports_local_async_workspace()
            .then_some(Self::Asynchronous(provider))
    }

    /// The synchronous authority captures an absent root as an empty
    /// workspace. The browser contract reports an absent root as not found, so
    /// a writable capture first creates the empty root directory. That
    /// directory holds no results; they appear only with the publication.
    async fn capture(
        self,
        request: WorkspaceCaptureRequest,
        writable: bool,
    ) -> io::Result<WorkspaceSnapshot> {
        match self {
            Self::Synchronous(authority) => authority.capture_local(request),
            Self::Asynchronous(provider) => {
                match provider.capture_workspace(request.clone()).await {
                    Err(error) if writable && error.kind() == ErrorKind::NotFound => {
                        provider.create_dir_all(&request.root).await?;
                        provider.capture_workspace(request).await
                    }
                    captured => captured,
                }
            }
        }
    }

    async fn publish(
        self,
        request: WorkspacePublicationRequest,
        budget: WorkspaceBudget,
    ) -> io::Result<WorkspacePublicationOutcome> {
        match self {
            Self::Synchronous(authority) => authority.publish_local(request, budget),
            Self::Asynchronous(provider) => provider.publish_workspace(request, budget).await,
        }
    }

    async fn lookup(
        self,
        request: &WorkspacePublicationRequest,
    ) -> io::Result<Option<WorkspacePublicationOutcome>> {
        match self {
            Self::Synchronous(authority) => authority.lookup_local(request),
            Self::Asynchronous(provider) => provider.lookup_workspace_publication(request).await,
        }
    }
}

pub(super) struct Stage {
    view: Arc<MemoryFsProvider>,
    before: BTreeMap<PathBuf, [u8; 32]>,
    budget: WorkspaceBudget,
}

impl Stage {
    pub(super) async fn capture(
        authority: LocalAuthority<'_>,
        root: &Path,
        writable: bool,
        maximum: u64,
        check: WorkspaceTransferCheckpoint<'_>,
    ) -> io::Result<(Self, WorkspaceRevision)> {
        // The transaction was opened with the run's admitted bytes; they are its budget.
        let budget = WorkspaceBudget::admitted(maximum, 0)?;
        let maximum = budget.max_bytes();
        check()?;
        let snapshot = authority.capture(request(root, &budget), writable).await?;
        check()?;
        if snapshot.root != root
            || !snapshot.excluded_subtrees.is_empty()
            || snapshot.files.len() as u64 > budget.max_entries()
        {
            return Err(invalid(
                "local authority returned a different or oversized inventory",
            ));
        }
        let mut before = BTreeMap::new();
        let mut total = 0u64;
        for file in &snapshot.files {
            check()?;
            if file.path.as_os_str().is_empty()
                || file.path.as_os_str().len() > 1024
                || file
                    .path
                    .components()
                    .any(|part| !matches!(part, Component::Normal(_)))
            {
                return Err(invalid("invalid local workspace path"));
            }
            total = admitted_bytes(total, file.bytes.len(), maximum)?;
            if before
                .insert(file.path.clone(), digest(&file.bytes, check)?)
                .is_some()
            {
                return Err(invalid("duplicate local workspace file"));
            }
        }
        let revision = snapshot.revision;
        let view = Arc::new(crate::memory::scope::from_local_snapshot(snapshot)?);
        check()?;
        Ok((
            Self {
                view,
                before,
                budget,
            },
            revision,
        ))
    }

    pub(super) fn view(&self) -> Arc<dyn FsProvider> {
        self.view.clone()
    }

    pub(super) async fn commit(
        self,
        authority: LocalAuthority<'_>,
        root: PathBuf,
        revision: WorkspaceRevision,
        resource: Option<&CapturedFsResourceLease>,
        check: WorkspaceTransferCheckpoint<'_>,
    ) -> io::Result<Option<WorkspacePublicationOutcome>> {
        check()?;
        let after = self.view.capture_local(request(&root, &self.budget))?;
        let mut remaining = self.before;
        let mut edits = Vec::new();
        for file in after.files {
            check()?;
            if let Some(previous) = remaining.remove(&file.path) {
                if previous == digest(&file.bytes, check)? {
                    continue;
                }
            }
            edits.push(WorkspaceEdit::Write {
                path: file.path,
                bytes: file.bytes,
            });
        }
        for path in remaining.into_keys() {
            check()?;
            edits.push(WorkspaceEdit::Remove { path });
        }
        if edits.is_empty() {
            return Ok(None);
        }
        self.budget
            .check_edits(&edits)
            .map_err(WorkspaceBudgetExceeded::into_io)?;
        let request = WorkspacePublicationRequest {
            id: WorkspacePublicationId::new(),
            root,
            excluded_subtrees: Vec::new(),
            expected_revision: revision,
            edits,
        };
        let pending = request.clone();
        check()?;
        let outcome = match authority.publish(pending, self.budget).await {
            Ok(outcome) => outcome,
            Err(error) => {
                // Cancellation cannot undo a completed publication. Recover
                // only its exact receipt, while the original lease is valid.
                check_resource(resource)?;
                match authority.lookup(&request).await {
                    Ok(Some(outcome)) => outcome,
                    _ => return Err(error),
                }
            }
        };
        validate_receipt(request.id, outcome).map(Some)
    }
}

fn request(root: &Path, budget: &WorkspaceBudget) -> WorkspaceCaptureRequest {
    WorkspaceCaptureRequest {
        root: root.to_owned(),
        excluded_subtrees: Vec::new(),
        max_files: budget.capture_files(),
        max_bytes: budget.max_bytes(),
    }
}

fn admitted_bytes(before: u64, bytes: usize, maximum: u64) -> io::Result<u64> {
    let required_bytes = before
        .checked_add(bytes as u64)
        .ok_or_else(|| invalid("local workspace inventory size overflow"))?;
    if required_bytes > maximum {
        return Err(io::Error::new(
            ErrorKind::InvalidInput,
            WorkspaceResourceLimit {
                required_bytes,
                maximum_bytes: maximum,
            },
        ));
    }
    Ok(required_bytes)
}

fn digest(bytes: &[u8], check: WorkspaceTransferCheckpoint<'_>) -> io::Result<[u8; 32]> {
    let mut digest = Sha256::new();
    for chunk in bytes.chunks(256 * 1024) {
        check()?;
        digest.update(chunk);
    }
    Ok(digest.finalize().into())
}
