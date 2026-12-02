//! Mesh files belong to the result store. They are written through the captured
//! result transaction when one is open, otherwise through the result store's
//! own provider. The process's installed provider is used only when the result
//! store keeps results in memory and so has no filesystem of its own.
use std::{
    io,
    io::ErrorKind,
    path::{Path, PathBuf},
};

use super::super::storage::{AnalysisPublicationError, ResultStoreProvider};
use runmat_filesystem::{workspace_access::WorkspaceAccess, AtomicCreateResult};

/// Names a stored file by its content: `None` when the bytes are not a valid
/// file of that kind.
pub(super) type StoredFileIdentity = &'static dyn Fn(&[u8]) -> Option<String>;

/// Snapshot and commit through one admitted workspace scope. An existing
/// identical file is reusable; a collision in either half must be found
/// before storing either edit.
pub(super) fn publish_supplied_pair(
    scope: &dyn WorkspaceAccess,
    files: [(PathBuf, Vec<u8>); 2],
    digests: &[String; 2],
    identities: [StoredFileIdentity; 2],
    maximum: u64,
    check: &impl Fn() -> io::Result<()>,
) -> Result<(), AnalysisPublicationError> {
    use runmat_filesystem::workspace::{
        WorkspaceBudget, WorkspaceCaptureRequest, WorkspaceEdit, WorkspacePublicationId,
        WorkspacePublicationOutcome, WorkspacePublicationRequest,
    };
    check()?;
    let snapshot = scope.capture(
        WorkspaceCaptureRequest {
            root: ".".into(),
            excluded_subtrees: Vec::new(),
            max_files: WorkspaceBudget::admitted(maximum, 0)
                .map_err(|error| AnalysisPublicationError::from_io(error.into()))?
                .capture_files(),
            max_bytes: maximum,
        },
        maximum,
    )?;
    let mut edits = Vec::with_capacity(files.len());
    let mut existing = Vec::with_capacity(files.len());
    for (((path, bytes), digest), identify) in files.into_iter().zip(digests).zip(identities) {
        check()?;
        match snapshot.files.iter().find(|file| file.path == path) {
            Some(file) if file.bytes == bytes => existing.push(path),
            // A stored object with another canonical digest, or bytes that do
            // not decode, is stale or corrupt and is replaced. The same digest
            // with different bytes is an encoder defect and an error.
            Some(file) => {
                let object = MeshObject {
                    path: &path,
                    bytes: &bytes,
                    digest,
                    identify,
                };
                super::reconcile_existing(&object, Some(&file.bytes))?;
                edits.push(WorkspaceEdit::Write { path, bytes });
            }
            None => edits.push(WorkspaceEdit::Write { path, bytes }),
        }
    }
    let expected_revision = snapshot.revision;
    drop(snapshot);
    for path in existing {
        check()?;
        scope.synchronize_immutable(&path)?;
    }
    if edits.is_empty() {
        return Ok(());
    }
    let id = WorkspacePublicationId::new();
    check()?;
    match scope.publish(
        WorkspacePublicationRequest {
            id,
            root: ".".into(),
            excluded_subtrees: Vec::new(),
            expected_revision,
            edits,
        },
        maximum,
    )? {
        WorkspacePublicationOutcome::Published { receipt }
        | WorkspacePublicationOutcome::CommittedPendingRecovery { receipt }
            if receipt.id == id =>
        {
            Ok(())
        }
        WorkspacePublicationOutcome::DurabilityIndeterminate { receipt } if receipt.id == id => {
            Err(AnalysisPublicationError::DurabilityIndeterminate {
                workspace: receipt,
                publication: None,
            })
        }
        WorkspacePublicationOutcome::Conflict { .. } => {
            Err("supplied mesh workspace changed before publication".into())
        }
        WorkspacePublicationOutcome::IdReused => {
            Err("supplied mesh publication identity was reused".into())
        }
        _ => Err("supplied mesh publication returned a different receipt".into()),
    }
}

/// One canonical mesh object and the digest that names it.
pub(super) struct MeshObject<'a> {
    pub(super) path: &'a Path,
    pub(super) bytes: &'a [u8],
    /// The canonical digest of `bytes`, as it appears in the file name.
    pub(super) digest: &'a str,
    /// Decodes stored bytes and recomputes their canonical digest. `None`
    /// means the stored bytes do not decode as this kind of object.
    pub(super) identify: &'a dyn Fn(&[u8]) -> Option<String>,
}

pub(super) struct MeshPersistence {
    scope: Option<Box<dyn WorkspaceAccess>>,
}

impl MeshPersistence {
    #[cfg(test)]
    pub(super) fn capture(root: &Path) -> Result<Self, String> {
        Self::capture_typed(root).map_err(|error| error.to_string())
    }

    pub(super) fn capture_typed(root: &Path) -> Result<Self, AnalysisPublicationError> {
        let provider = ResultStoreProvider::capture()?;
        if matches!(provider, ResultStoreProvider::HostOfMemoryStore(_)) {
            runmat_filesystem::create_dir_all(root).map_err(AnalysisPublicationError::from_io)?;
            return Ok(Self { scope: None });
        }
        let maximum = super::super::configuration::publication_staging_budget()
            .map_err(AnalysisPublicationError::from)?;
        let scope = provider.workspace_access(root, true, maximum)?;
        // A native scope creates its writable root when it opens, and refuses
        // `.` as a target because the root's parent holds the publication
        // journal. A transaction view needs the directory staged.
        if matches!(provider, ResultStoreProvider::Scoped(_)) {
            scope
                .create_dir_all(Path::new("."))
                .map_err(AnalysisPublicationError::from_io)?;
        }
        Ok(Self { scope: Some(scope) })
    }

    pub(super) fn for_workspace(
        scope: Box<dyn WorkspaceAccess>,
    ) -> Result<Self, AnalysisPublicationError> {
        scope
            .create_dir_all(Path::new("."))
            .map_err(AnalysisPublicationError::from_io)?;
        Ok(Self { scope: Some(scope) })
    }

    pub(super) fn persist_typed(
        &self,
        object: &MeshObject<'_>,
    ) -> Result<(), AnalysisPublicationError> {
        let Some(scope) = &self.scope else {
            return super::persist_canonical(object).map_err(Into::into);
        };
        let relative = Path::new(
            object
                .path
                .file_name()
                .ok_or("mesh artifact has no file name")?,
        );
        let existing_len = match scope.metadata(relative) {
            Ok(metadata) => Some(metadata.len()),
            Err(error) if error.kind() == ErrorKind::NotFound => None,
            Err(error) => return Err(AnalysisPublicationError::from_io(error)),
        };
        if let Some(existing_len) = existing_len {
            if crate::interrupt::is_cancelled() {
                return Err("meshing persistence cancelled".into());
            }
            let existing = if existing_len <= super::stored_object_read_limit(object.bytes) {
                Some(
                    scope
                        .read(relative, existing_len)
                        .map_err(AnalysisPublicationError::from_io)?,
                )
            } else {
                None
            };
            if super::reconcile_existing(object, existing.as_deref())? == super::Reconciled::Current
            {
                return scope
                    .synchronize_immutable(relative)
                    .map_err(AnalysisPublicationError::from_io);
            }
            // Stale or corrupt: replace it. The create below is conditional on
            // the name being free, so a concurrent writer's object is compared,
            // never overwritten.
            scope
                .remove_file(relative)
                .map_err(AnalysisPublicationError::from_io)?;
        }
        if crate::interrupt::is_cancelled() {
            return Err("meshing persistence cancelled".into());
        }
        // Only a concurrent creator needs an owned comparison buffer. Its
        // maximum is the incoming wire length, reserved by the caller's
        // mesh-persistence phase before either encoding is allocated.
        match scope
            .atomic_create_new(relative, object.bytes, object.bytes.len() as u64)
            .map_err(AnalysisPublicationError::from_io)?
        {
            AtomicCreateResult::Published { .. } => {}
            AtomicCreateResult::Existing(existing) => {
                if super::reconcile_existing(object, Some(&existing))? != super::Reconciled::Current
                {
                    return Err(format!(
                        "canonical meshing output collision at {}: another writer created a different object while this one was saved",
                        object.path.display()
                    )
                    .into());
                }
            }
        }
        scope
            .synchronize_immutable(relative)
            .map_err(AnalysisPublicationError::from_io)
    }
}
