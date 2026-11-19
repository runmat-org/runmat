//! Bounded in-memory staging for the explicitly selected in-process authority.
use super::{check_resource, invalid, validate_receipt};
use crate::{
    workspace::{
        streaming::WorkspaceTransferCheckpoint, WorkspaceCaptureRequest, WorkspaceEdit,
        WorkspacePublicationId, WorkspacePublicationOutcome, WorkspacePublicationRequest,
        WorkspaceRevision, MAX_WORKSPACE_PUBLICATION_BYTES, MAX_WORKSPACE_PUBLICATION_EDITS,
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

pub(super) struct Stage {
    view: Arc<MemoryFsProvider>,
    before: BTreeMap<PathBuf, [u8; 32]>,
    maximum: u64,
}

impl Stage {
    pub(super) fn capture(
        authority: &dyn LocalWorkspaceAuthority,
        root: &Path,
        maximum: u64,
        check: WorkspaceTransferCheckpoint<'_>,
    ) -> io::Result<(Self, WorkspaceRevision)> {
        let maximum = maximum.min(MAX_WORKSPACE_PUBLICATION_BYTES as u64);
        check()?;
        let snapshot = authority.capture_local(request(root, maximum))?;
        check()?;
        if snapshot.root != root
            || !snapshot.excluded_subtrees.is_empty()
            || snapshot.files.len() > MAX_WORKSPACE_PUBLICATION_EDITS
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
                maximum,
            },
            revision,
        ))
    }

    pub(super) fn view(&self) -> Arc<dyn FsProvider> {
        self.view.clone()
    }

    pub(super) fn commit(
        self,
        authority: &dyn LocalWorkspaceAuthority,
        root: PathBuf,
        revision: WorkspaceRevision,
        resource: Option<&CapturedFsResourceLease>,
        check: WorkspaceTransferCheckpoint<'_>,
    ) -> io::Result<Option<WorkspacePublicationOutcome>> {
        check()?;
        let after = self.view.capture_local(request(&root, self.maximum))?;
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
        if edits.len() > MAX_WORKSPACE_PUBLICATION_EDITS {
            return Err(invalid("local workspace edit inventory exceeds its budget"));
        }
        let request = WorkspacePublicationRequest {
            id: WorkspacePublicationId::new(),
            root,
            excluded_subtrees: Vec::new(),
            expected_revision: revision,
            edits,
        };
        let pending = request.clone();
        check()?;
        let outcome = match authority.publish_local(pending) {
            Ok(outcome) => outcome,
            Err(error) => {
                // Cancellation cannot undo a completed publication. Recover
                // only its exact receipt, while the original lease is valid.
                check_resource(resource)?;
                match authority.lookup_local(&request) {
                    Ok(Some(outcome)) => outcome,
                    _ => return Err(error),
                }
            }
        };
        validate_receipt(request.id, outcome).map(Some)
    }
}

fn request(root: &Path, maximum: u64) -> WorkspaceCaptureRequest {
    WorkspaceCaptureRequest {
        root: root.to_owned(),
        excluded_subtrees: Vec::new(),
        max_files: MAX_WORKSPACE_PUBLICATION_EDITS as u32,
        max_bytes: maximum,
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
