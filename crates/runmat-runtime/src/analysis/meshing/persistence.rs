//! Mesh files share the result transaction when publication has captured one.
use std::{
    io,
    io::ErrorKind,
    path::{Path, PathBuf},
};

use super::super::storage::AnalysisPublicationError;
use runmat_filesystem::{workspace_access::WorkspaceAccess, AtomicCreateResult};

/// Snapshot and commit through one admitted workspace scope. An existing
/// identical file is reusable; a collision in either half must be found
/// before storing either edit.
pub(super) fn publish_supplied_pair(
    scope: &dyn WorkspaceAccess,
    files: [(PathBuf, Vec<u8>); 2],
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
    for (path, bytes) in files {
        check()?;
        match snapshot.files.iter().find(|file| file.path == path) {
            Some(file) if file.bytes == bytes => existing.push(path),
            Some(_) => {
                return Err(
                    format!("canonical meshing output collision at {}", path.display(),).into(),
                )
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

pub(super) struct MeshPersistence {
    scope: Option<Box<dyn WorkspaceAccess>>,
}

impl MeshPersistence {
    #[cfg(test)]
    pub(super) fn capture(root: &Path) -> Result<Self, String> {
        Self::capture_typed(root).map_err(|error| error.to_string())
    }

    pub(super) fn capture_typed(root: &Path) -> Result<Self, AnalysisPublicationError> {
        let scope = super::super::storage::scoped_artifact_provider()
            .map(|provider| {
                let maximum = super::super::configuration::publication_staging_budget()
                    .map_err(AnalysisPublicationError::from)?;
                provider
                    .workspace_access(root, true, maximum)
                    .map_err(AnalysisPublicationError::from_io)
            })
            .transpose()?;
        if let Some(scope) = scope {
            return Self::for_workspace(scope);
        }
        runmat_filesystem::create_dir_all(root).map_err(AnalysisPublicationError::from_io)?;
        Ok(Self { scope: None })
    }

    pub(super) fn for_workspace(
        scope: Box<dyn WorkspaceAccess>,
    ) -> Result<Self, AnalysisPublicationError> {
        scope
            .create_dir_all(Path::new("."))
            .map_err(AnalysisPublicationError::from_io)?;
        Ok(Self { scope: Some(scope) })
    }

    #[cfg(test)]
    pub(super) fn persist(&self, path: &Path, bytes: &[u8]) -> Result<(), String> {
        self.persist_typed(path, bytes)
            .map_err(|error| error.to_string())
    }

    pub(super) fn persist_typed(
        &self,
        path: &Path,
        bytes: &[u8],
    ) -> Result<(), AnalysisPublicationError> {
        let Some(scope) = &self.scope else {
            return super::persist_canonical(path, bytes).map_err(Into::into);
        };
        let relative = Path::new(path.file_name().ok_or("mesh artifact has no file name")?);
        let exists = match scope.metadata(relative) {
            Ok(_) => true,
            Err(error) if error.kind() == ErrorKind::NotFound => false,
            Err(error) => return Err(AnalysisPublicationError::from_io(error)),
        };
        if exists {
            let mut existing = scope
                .open_read(relative)
                .map_err(AnalysisPublicationError::from_io)?;
            super::compare_canonical(path, bytes, &mut existing)?;
        } else {
            if crate::interrupt::is_cancelled() {
                return Err("meshing persistence cancelled".into());
            }
            // Only a concurrent creator needs an owned comparison buffer. Its
            // maximum is the incoming wire length, reserved by the caller's
            // mesh-persistence phase before either encoding is allocated.
            match scope
                .atomic_create_new(relative, bytes, bytes.len() as u64)
                .map_err(AnalysisPublicationError::from_io)?
            {
                AtomicCreateResult::Published { .. } => {}
                AtomicCreateResult::Existing(existing) => {
                    super::compare_canonical(path, bytes, &mut std::io::Cursor::new(existing))?;
                }
            }
        }
        scope
            .synchronize_immutable(relative)
            .map_err(AnalysisPublicationError::from_io)
    }
}
