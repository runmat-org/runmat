//! Bounded coherent capture for consumers that need the exact file identities.
use super::*;
use crate::workspace::{WorkspaceCaptureRequest, WorkspaceFile, WorkspaceSnapshot};
use std::{io::Read, io::Seek, io::Write, path::Path};

/// The compiler sees the logical selection. A subsequent streamed publisher
/// must reopen the original provider and match this effective wire selection.
#[derive(Debug)]
pub struct StreamedWorkspaceSnapshot {
    pub snapshot: WorkspaceSnapshot,
    pub wire_selection: WorkspaceTransferScope,
}

/// A single file and the original directory's compare-and-publish authority.
pub enum StreamedWorkspaceFileCapture {
    Unavailable,
    Missing,
    Conflict,
    Captured {
        file: WorkspaceFile,
        revision: WorkspaceRevision,
        wire_selection: WorkspaceTransferScope,
    },
}

impl WorkspaceTransaction {
    /// Read a single checked file through the directory's immutable manifest.
    /// Retain the directory revision for later staging, but transfer no other
    /// file bodies. Declining to open this capability is distinct from a
    /// rejected operation on an already selected transfer.
    pub async fn capture_streamed_file_for_edit(
        provider: &Arc<dyn FsProvider>,
        directory: &Path,
        name: &Path,
        maximum_file_bytes: u64,
        checkpoint: WorkspaceTransferCheckpoint<'_>,
    ) -> io::Result<StreamedWorkspaceFileCapture> {
        use StreamedWorkspaceFileCapture::*;
        if provider.path_namespace() != FsPathNamespace::VirtualRooted {
            return Ok(Unavailable);
        }
        let logical = logical_selection(directory, &[])?;
        let name = wire_path(name)?;
        validate_relative_path(name).map_err(invalid)?;
        let resource = capture_resource_lease_for_effect(Arc::clone(provider))?;
        let mut check = || {
            checkpoint()?;
            check_resource(resource.as_ref())
        };
        check()?;
        let Some(access) = open(provider, &logical, true)? else {
            return Ok(Unavailable);
        };
        if !access.wire.permits_file_write(name) {
            return Err(io::Error::new(
                ErrorKind::PermissionDenied,
                "workspace source is outside the selected writable scope",
            ));
        }
        let mut traversal =
            WorkspaceManifestTraversal::new(access.wire.clone()).map_err(invalid)?;
        loop {
            let outcome = read_manifest_page(access.transfer, &mut traversal, &mut check).await?;
            let page = match outcome {
                WorkspaceManifestOutcome::Page { page } => page,
                WorkspaceManifestOutcome::Conflict { .. } => return Ok(Conflict),
                WorkspaceManifestOutcome::MissingRoot { .. } => return Ok(Missing),
            };
            if let Some(entry) = page.entries.into_iter().find(|entry| entry.path == name) {
                if entry.readonly {
                    return Err(io::Error::new(
                        ErrorKind::PermissionDenied,
                        "workspace source is read-only",
                    ));
                }
                if entry.content.size > maximum_file_bytes {
                    return Err(invalid("workspace source exceeds its file byte limit"));
                }
                let file = read_snapshot_file(&access, page.revision, entry, &mut check).await?;
                return Ok(Captured {
                    file,
                    revision: page.revision,
                    wire_selection: access.wire.clone(),
                });
            }
            if traversal.completed_revision().is_some() {
                return Ok(Missing);
            }
        }
    }

    /// Capture one explicitly selected streamed workspace. This never retries
    /// through a local or inline provider. An expected revision is checked
    /// before opening any content at a different revision.
    pub async fn capture_streamed_snapshot(
        provider: &Arc<dyn FsProvider>,
        request: WorkspaceCaptureRequest,
        expected: Option<WorkspaceRevision>,
        checkpoint: WorkspaceTransferCheckpoint<'_>,
    ) -> io::Result<Result<StreamedWorkspaceSnapshot, WorkspaceRevision>> {
        if provider.path_namespace() != FsPathNamespace::VirtualRooted {
            return Err(missing_streaming());
        }
        let logical = logical_selection(&request.root, &request.excluded_subtrees)?;
        let resource = capture_resource_lease_for_effect(Arc::clone(provider))?;
        let mut check = || {
            checkpoint()?;
            check_resource(resource.as_ref())
        };
        check()?;
        let access = open(provider, &logical, false)?.ok_or_else(missing_streaming)?;
        let mut traversal =
            WorkspaceManifestTraversal::new(access.wire.clone()).map_err(invalid)?;
        let mut files = Vec::new();
        let mut size = 0u64;
        let revision = loop {
            let outcome = read_manifest_page(access.transfer, &mut traversal, &mut check).await?;
            let page = match outcome {
                WorkspaceManifestOutcome::Page { page } => page,
                WorkspaceManifestOutcome::Conflict { current } => return Ok(Err(current)),
                WorkspaceManifestOutcome::MissingRoot { revision } => {
                    if expected.is_some_and(|expected| expected != revision) {
                        return Ok(Err(revision));
                    }
                    return Err(io::Error::new(
                        ErrorKind::NotFound,
                        "selected workspace root is absent",
                    ));
                }
            };
            if expected.is_some_and(|expected| expected != page.revision) {
                return Ok(Err(page.revision));
            }
            let total_files = (request.max_files as usize).saturating_sub(files.len());
            if page.entries.len() > total_files {
                return Err(invalid("workspace capture exceeds its file limit"));
            }
            // Refuse the whole page before opening any of its content.
            size = page
                .entries
                .iter()
                .try_fold(size, |size, entry| size.checked_add(entry.content.size))
                .filter(|size| *size <= request.max_bytes)
                .ok_or_else(|| invalid("workspace capture exceeds its byte limit"))?;
            for entry in page.entries {
                files.push(read_snapshot_file(&access, page.revision, entry, &mut check).await?);
            }
            if let Some(revision) = traversal.completed_revision() {
                break revision;
            }
        };
        check()?;
        Ok(Ok(StreamedWorkspaceSnapshot {
            snapshot: WorkspaceSnapshot {
                root: request.root,
                excluded_subtrees: request.excluded_subtrees,
                revision,
                files,
            },
            wire_selection: access.wire.clone(),
        }))
    }
}

async fn read_snapshot_file(
    access: &WorkspaceTransferAccess<'_>,
    revision: WorkspaceRevision,
    entry: WorkspaceManifestEntry,
    check: WorkspaceTransferCheckpoint<'_>,
) -> io::Result<WorkspaceFile> {
    check()?;
    let mut sink = SnapshotFile::new(entry.content)?;
    access
        .transfer
        .read_file(
            &WorkspaceContentReadRequest {
                selection: access.wire.clone(),
                revision,
                path: entry.path.clone(),
                version: entry.version.clone(),
            },
            entry.content,
            &mut sink,
            check,
        )
        .await?;
    check()?;
    Ok(WorkspaceFile {
        path: entry.path.into(),
        version: entry.version,
        bytes: sink.finish()?,
        readonly: entry.readonly,
    })
}

pub(super) fn logical_selection(
    root: &Path,
    exclusions: &[PathBuf],
) -> io::Result<WorkspaceTransferScope> {
    let selection = WorkspaceTransferScope {
        root: wire_path(root)?.to_owned(),
        excluded_subtrees: exclusions
            .iter()
            .map(|path| wire_path(path).map(str::to_owned))
            .collect::<io::Result<_>>()?,
    };
    validate_scope(&selection)?;
    Ok(selection)
}

pub(super) fn wire_path(path: &Path) -> io::Result<&str> {
    path.to_str()
        .ok_or_else(|| invalid("workspace path must be UTF-8"))
}

/// Bind allocation and digest to the admitted entry, independent of the
/// provider's own validation. A partially copied file is never returned.
struct SnapshotFile {
    bytes: Vec<u8>,
    verifier: WorkspaceContentVerifier,
}

impl SnapshotFile {
    fn new(content: WorkspaceContentIdentity) -> io::Result<Self> {
        let mut bytes = Vec::new();
        let size = usize::try_from(content.size).map_err(invalid)?;
        bytes.try_reserve_exact(size).map_err(invalid)?;
        Ok(Self {
            bytes,
            verifier: WorkspaceContentVerifier::new(content),
        })
    }

    fn finish(self) -> io::Result<Vec<u8>> {
        self.verifier.verify().map_err(invalid)?;
        Ok(self.bytes)
    }
}

impl Write for SnapshotFile {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.verifier.update(bytes).map_err(invalid)?;
        self.bytes.extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl Read for SnapshotFile {
    fn read(&mut self, _: &mut [u8]) -> io::Result<usize> {
        Err(io::Error::new(
            ErrorKind::Unsupported,
            "capture sink is write-only",
        ))
    }
}

impl Seek for SnapshotFile {
    fn seek(&mut self, _: SeekFrom) -> io::Result<u64> {
        Err(io::Error::new(
            ErrorKind::Unsupported,
            "capture sink is sequential",
        ))
    }
}

impl FileHandle for SnapshotFile {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn captured_bytes_must_match_the_pinned_entry() {
        let content = WorkspaceContentIdentity {
            size: 3,
            sha256: WorkspaceContentDigest(Sha256::digest(b"abc").into()),
        };
        let mut changed = SnapshotFile::new(content).unwrap();
        changed.write_all(b"abd").unwrap();
        assert!(changed.finish().is_err());

        let mut too_large = SnapshotFile::new(content).unwrap();
        assert!(too_large.write_all(b"abcd").is_err());
        assert!(too_large.finish().is_err());
    }
}
