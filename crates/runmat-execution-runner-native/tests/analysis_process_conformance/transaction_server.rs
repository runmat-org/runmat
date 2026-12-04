//! A cloud project server that speaks the 0.7.3 scoped workspace streaming
//! protocol over an in-memory project. A remote provider publishes only
//! through scoped streaming: manifest pages, verified content reads, invisible
//! uploads and one conditional finish with a durable receipt. The project's
//! revision check and atomic commit are the memory provider's own.
use std::collections::BTreeMap;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use runmat_filesystem::workspace::streaming::*;
use runmat_filesystem::workspace::{
    WorkspaceBudget, WorkspaceCaptureRequest, WorkspaceEdit, WorkspacePublicationId,
    WorkspacePublicationOutcome, WorkspacePublicationRequest, WorkspaceSnapshot,
};
use runmat_filesystem::{CapturedIo, FileHandle, FsProvider, MemoryFsProvider};
use sha2::{Digest, Sha256};

#[derive(Default)]
struct ServerState {
    next_stage: u64,
    staged: BTreeMap<String, Vec<u8>>,
    open: BTreeMap<[u8; 16], (WorkspacePublicationStart, Vec<StagedWorkspaceEdit>)>,
    receipts: BTreeMap<[u8; 16], WorkspacePublicationOutcome>,
}

pub(super) struct TransactionServer {
    project: Arc<MemoryFsProvider>,
    state: Mutex<ServerState>,
}

impl TransactionServer {
    pub(super) fn new(project: Arc<MemoryFsProvider>) -> Self {
        Self {
            project,
            state: Mutex::default(),
        }
    }

    fn budget() -> WorkspaceBudget {
        let ceiling = runmat_filesystem::workspace::platform_ceiling_bytes();
        WorkspaceBudget::admitted(ceiling, 0).unwrap()
    }

    async fn capture(&self, selection: &WorkspaceTransferScope) -> io::Result<WorkspaceSnapshot> {
        let budget = Self::budget();
        self.project
            .capture_workspace(WorkspaceCaptureRequest {
                root: PathBuf::from(&selection.root),
                excluded_subtrees: selection
                    .excluded_subtrees
                    .iter()
                    .map(PathBuf::from)
                    .collect(),
                max_files: u32::try_from(budget.max_entries()).unwrap_or(u32::MAX),
                max_bytes: budget.max_bytes(),
            })
            .await
    }
}

fn identity(bytes: &[u8]) -> WorkspaceContentIdentity {
    WorkspaceContentIdentity {
        size: bytes.len() as u64,
        sha256: WorkspaceContentDigest(Sha256::digest(bytes).into()),
    }
}

fn relative(path: &Path) -> String {
    path.to_string_lossy().replace('\\', "/")
}

#[async_trait::async_trait(?Send)]
impl CapturedIo for TransactionServer {
    fn open_workspace_transfer(
        &self,
        logical: WorkspaceTransferScope,
        wire: WorkspaceTransferScope,
        writable: bool,
    ) -> io::Result<Option<WorkspaceTransferAccess<'_>>> {
        WorkspaceTransferAccess::new(self, logical, wire, writable).map(Some)
    }

    async fn capture_workspace(&self, _: WorkspaceCaptureRequest) -> io::Result<WorkspaceSnapshot> {
        panic!("a 0.7.3 result transaction must not use the inline capture")
    }

    async fn lookup_workspace_publication(
        &self,
        _: &WorkspacePublicationRequest,
    ) -> io::Result<Option<WorkspacePublicationOutcome>> {
        panic!("a 0.7.3 result transaction must not use the inline receipt lookup")
    }

    async fn publish_workspace(
        &self,
        _: WorkspacePublicationRequest,
        _: WorkspaceBudget,
    ) -> io::Result<WorkspacePublicationOutcome> {
        panic!("a 0.7.3 result transaction must not use the inline publication")
    }

    async fn read_version(&self, _: &Path, _: &str, _: u64, _: &str) -> io::Result<Vec<u8>> {
        Err(io::ErrorKind::Unsupported.into())
    }

    async fn publish_output(&self, _: &Path, _: &[u8], _: Option<&str>) -> io::Result<String> {
        Err(io::ErrorKind::Unsupported.into())
    }

    async fn remove_output(&self, _: &Path, _: &str) -> io::Result<()> {
        Err(io::ErrorKind::Unsupported.into())
    }
}

#[async_trait::async_trait(?Send)]
impl WorkspaceTransfer for TransactionServer {
    async fn manifest(
        &self,
        request: &WorkspaceManifestRequest,
        _: WorkspaceTransferCheckpoint<'_>,
    ) -> io::Result<WorkspaceManifestOutcome> {
        // One page holds the whole inventory, so a request never has a cursor.
        assert!(request.cursor.is_none(), "the server issued no cursor");
        let snapshot = self.capture(&request.selection).await?;
        let mut entries: Vec<_> = snapshot
            .files
            .iter()
            .map(|file| WorkspaceManifestEntry {
                path: relative(&file.path),
                version: file.version.clone(),
                content: identity(&file.bytes),
                readonly: file.readonly,
            })
            .collect();
        entries.sort_by(|left, right| left.path.as_bytes().cmp(right.path.as_bytes()));
        Ok(WorkspaceManifestOutcome::Page {
            page: WorkspaceManifestPage {
                revision: snapshot.revision,
                entries,
                next: None,
            },
        })
    }

    async fn read_file(
        &self,
        request: &WorkspaceContentReadRequest,
        expected: WorkspaceContentIdentity,
        destination: &mut dyn FileHandle,
        _: WorkspaceTransferCheckpoint<'_>,
    ) -> io::Result<()> {
        let snapshot = self.capture(&request.selection).await?;
        if snapshot.revision != request.revision {
            return Err(io::Error::other("the pinned revision is no longer served"));
        }
        let file = snapshot
            .files
            .iter()
            .find(|file| relative(&file.path) == request.path && file.version == request.version)
            .ok_or_else(|| io::Error::from(io::ErrorKind::NotFound))?;
        assert_eq!(identity(&file.bytes), expected, "{}", request.path);
        let mut written = 0;
        while written < file.bytes.len() {
            written += destination.write_async(&file.bytes[written..]).await?;
        }
        destination.flush_async().await
    }

    async fn stage_file(
        &self,
        expected: WorkspaceContentIdentity,
        source: &mut dyn FileHandle,
        _: WorkspaceTransferCheckpoint<'_>,
    ) -> io::Result<StagedWorkspaceContent> {
        let mut bytes = Vec::new();
        let mut chunk = vec![0; 64 * 1024];
        loop {
            let read = source.read_async(&mut chunk).await?;
            if read == 0 {
                break;
            }
            bytes.extend_from_slice(&chunk[..read]);
        }
        if identity(&bytes) != expected {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "the upload does not match its declared content",
            ));
        }
        let mut state = self.state.lock().unwrap();
        state.next_stage += 1;
        let stage_id = format!("stage-{}", state.next_stage);
        state.staged.insert(stage_id.clone(), bytes);
        Ok(StagedWorkspaceContent {
            stage_id,
            content: expected,
        })
    }

    async fn start_publication(
        &self,
        request: &WorkspacePublicationStart,
        _: WorkspaceTransferCheckpoint<'_>,
    ) -> io::Result<WorkspacePublicationAppendAck> {
        let mut state = self.state.lock().unwrap();
        let open = state
            .open
            .entry(request.id.0)
            .or_insert_with(|| (request.clone(), Vec::new()));
        if open.0 != *request {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a repeated start changed its header",
            ));
        }
        Ok(WorkspacePublicationAppendAck {
            next: open.1.len() as u64,
        })
    }

    async fn append_publication(
        &self,
        request: &WorkspacePublicationAppend,
        _: WorkspaceTransferCheckpoint<'_>,
    ) -> io::Result<WorkspacePublicationAppendAck> {
        let mut state = self.state.lock().unwrap();
        let (_, edits) = state
            .open
            .get_mut(&request.id.0)
            .ok_or_else(|| io::Error::from(io::ErrorKind::NotFound))?;
        if request.start != edits.len() as u64 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a page does not continue the publication",
            ));
        }
        edits.extend(request.edits.iter().cloned());
        Ok(WorkspacePublicationAppendAck {
            next: edits.len() as u64,
        })
    }

    async fn finish_publication(
        &self,
        request: &WorkspacePublicationFinish,
        _: WorkspaceTransferCheckpoint<'_>,
    ) -> io::Result<WorkspacePublicationOutcome> {
        let publication = {
            let mut state = self.state.lock().unwrap();
            if let Some(outcome) = state.receipts.get(&request.id.0) {
                return Ok(outcome.clone());
            }
            let (start, staged) = state
                .open
                .remove(&request.id.0)
                .ok_or_else(|| io::Error::from(io::ErrorKind::NotFound))?;
            assert_eq!(staged.len() as u64, request.edit_count);
            let mut edits = Vec::with_capacity(staged.len());
            for edit in staged {
                edits.push(match edit {
                    StagedWorkspaceEdit::Write { path, upload } => WorkspaceEdit::Write {
                        path: PathBuf::from(path),
                        bytes: state
                            .staged
                            .remove(&upload.stage_id)
                            .ok_or_else(|| io::Error::other("unknown staged upload"))?,
                    },
                    StagedWorkspaceEdit::Remove { path } => WorkspaceEdit::Remove {
                        path: PathBuf::from(path),
                    },
                    StagedWorkspaceEdit::Rename { from, to } => WorkspaceEdit::Rename {
                        from: PathBuf::from(from),
                        to: PathBuf::from(to),
                    },
                });
            }
            WorkspacePublicationRequest {
                id: WorkspacePublicationId(request.id.0),
                root: PathBuf::from(&start.selection.root),
                excluded_subtrees: start
                    .selection
                    .excluded_subtrees
                    .iter()
                    .map(PathBuf::from)
                    .collect(),
                expected_revision: start.expected_revision,
                edits,
            }
        };
        let outcome = self
            .project
            .publish_workspace(publication, Self::budget())
            .await?;
        self.state
            .lock()
            .unwrap()
            .receipts
            .insert(request.id.0, outcome.clone());
        Ok(outcome)
    }

    async fn lookup_publication(
        &self,
        request: &WorkspacePublicationFinish,
        _: WorkspaceTransferCheckpoint<'_>,
    ) -> io::Result<Option<WorkspacePublicationOutcome>> {
        Ok(self
            .state
            .lock()
            .unwrap()
            .receipts
            .get(&request.id.0)
            .cloned())
    }
}
