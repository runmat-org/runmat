//! A staged view for synchronous algorithms that use coherent workspace data.
//! Only the original scoped authority can publish the result.
use crate::{
    capture_resource_lease_for_effect,
    workspace::{
        streaming::*, WorkspacePublicationId, WorkspacePublicationOutcome, WorkspaceRevision,
    },
    workspace_access::within_publication_journal,
    CapturedFsResourceLease, FileHandle, FsPathNamespace, FsProvider,
};
use sha2::{Digest, Sha256};
use std::{
    future::Future,
    io::{self, ErrorKind, SeekFrom},
    path::{Path, PathBuf},
    sync::Arc,
};

mod local;
mod publication;
mod snapshot;
#[cfg(any(test, target_arch = "wasm32"))]
pub(crate) mod browser_scratch;
pub use publication::{
    SealedWorkspaceCommitKey, StreamedWorkspacePublication, StreamedWorkspaceReceiptKey,
};
pub use snapshot::{StreamedWorkspaceFileCapture, StreamedWorkspaceSnapshot};

#[cfg(not(target_arch = "wasm32"))]
mod native;
#[cfg(not(target_arch = "wasm32"))]
use native::Staging;
#[cfg(target_arch = "wasm32")]
mod browser;
#[cfg(target_arch = "wasm32")]
use browser::Staging;

pub struct WorkspaceTransaction {
    provider: Arc<dyn FsProvider>,
    resource: Option<CapturedFsResourceLease>,
    logical: WorkspaceTransferScope,
    root: PathBuf,
    revision: WorkspaceRevision,
    stage: TransactionStage,
    captured_seal_authority: Option<[u8; 32]>,
    writable: bool,
    maximum_resident_bytes: u64,
}

enum TransactionStage {
    Local(local::Stage),
    Streamed {
        wire: WorkspaceTransferScope,
        files: Staging,
    },
}

#[derive(Clone, Copy)]
enum CommitSeal {
    None,
    External([u8; 32]),
    SelectedProvider,
}

impl WorkspaceTransaction {
    pub async fn capture(
        provider: Arc<dyn FsProvider>,
        root: PathBuf,
        writable: bool,
        maximum_resident_bytes: u64,
        checkpoint: WorkspaceTransferCheckpoint<'_>,
    ) -> io::Result<Self> {
        Self::capture_selected(
            provider,
            root,
            writable,
            maximum_resident_bytes,
            false,
            checkpoint,
        )
        .await
    }

    /// Require a selected, authenticated streamed writer before reading the
    /// workspace. This transaction cannot later publish without a seal.
    pub async fn capture_with_selected_seal(
        provider: Arc<dyn FsProvider>,
        root: PathBuf,
        maximum_resident_bytes: u64,
        checkpoint: WorkspaceTransferCheckpoint<'_>,
    ) -> io::Result<Self> {
        Self::capture_selected(
            provider,
            root,
            true,
            maximum_resident_bytes,
            true,
            checkpoint,
        )
        .await
    }

    async fn capture_selected(
        provider: Arc<dyn FsProvider>,
        root: PathBuf,
        writable: bool,
        maximum_resident_bytes: u64,
        require_seal: bool,
        checkpoint: WorkspaceTransferCheckpoint<'_>,
    ) -> io::Result<Self> {
        if provider.path_namespace() != FsPathNamespace::VirtualRooted {
            return Err(io::Error::new(
                ErrorKind::Unsupported,
                "streamed workspace requires a virtual-rooted provider",
            ));
        }
        if maximum_resident_bytes == 0 {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                "workspace operation requires a resident budget",
            ));
        }
        let mut parts = Vec::new();
        for part in root.components() {
            match part {
                std::path::Component::RootDir | std::path::Component::CurDir => {}
                std::path::Component::Normal(name) => {
                    parts.push(
                        name.to_str()
                            .ok_or_else(|| invalid("workspace root must be UTF-8"))?,
                    );
                }
                _ => {
                    return Err(io::Error::new(
                        ErrorKind::PermissionDenied,
                        "workspace root escapes its mount",
                    ))
                }
            }
        }
        let logical = WorkspaceTransferScope {
            root: format!("/{}", parts.join("/")),
            excluded_subtrees: Vec::new(),
        };
        validate_scope(&logical)?;
        let root = PathBuf::from(&logical.root);
        let resource = capture_resource_lease_for_effect(Arc::clone(&provider))?;
        let mut check = || {
            checkpoint()?;
            check_resource(resource.as_ref())
        };
        check()?;
        let Some(access) = open(&provider, &logical, writable)? else {
            if require_seal {
                return Err(missing_streaming());
            }
            let authority =
                local::LocalAuthority::select(provider.as_ref()).ok_or_else(missing_authority)?;
            let (stage, revision) = local::Stage::capture(
                authority,
                &root,
                writable,
                maximum_resident_bytes,
                &mut check,
            )
            .await?;
            return Ok(Self {
                provider,
                resource,
                logical,
                root,
                revision,
                stage: TransactionStage::Local(stage),
                captured_seal_authority: None,
                writable,
                maximum_resident_bytes,
            });
        };
        let (access, captured_seal_authority) = if require_seal {
            let authority = access.transfer.prepare_workspace_seal(&mut check).await?;
            if authority.identity == [0; 32] {
                return Err(invalid("workspace seal authority is invalid"));
            }
            check()?;
            (
                publication::reopen(&provider, &logical, &access.wire)?,
                Some(authority.identity),
            )
        } else {
            (access, None)
        };
        let mut traversal =
            WorkspaceManifestTraversal::new(access.wire.clone()).map_err(invalid)?;
        #[cfg(not(target_arch = "wasm32"))]
        let mut stage = Staging::new(&root, maximum_resident_bytes)?;
        #[cfg(target_arch = "wasm32")]
        let mut stage = {
            let scratch = match access.transaction_scratch {
                Some(selected) => Some(selected.open(&mut check).await?),
                None => None,
            };
            Staging::new(&root, maximum_resident_bytes, scratch)?
        };
        let revision = loop {
            let at_root = traversal
                .request()
                .is_some_and(|request| request.cursor.is_none());
            let outcome = read_manifest_page(access.transfer, &mut traversal, &mut check).await?;
            match outcome {
                WorkspaceManifestOutcome::Page { page } => {
                    for entry in page.entries {
                        check()?;
                        // A journal under the selected scope belongs to the
                        // workspace that wrote it. The stage keeps its own, so
                        // the captured one is neither staged nor recorded as
                        // original, and its publication never removes it.
                        if within_publication_journal(Path::new(&entry.path)) {
                            continue;
                        }
                        let mut target = stage.create_file(&entry)?;
                        #[cfg(target_arch = "wasm32")]
                        let scratch_empty = stage.scratch_empty(&entry);
                        #[cfg(not(target_arch = "wasm32"))]
                        let scratch_empty = false;
                        if scratch_empty {
                            // An admitted manifest contains the complete identity
                            // of an empty file. Verify it without a per-file HTTP
                            // content exchange for its zero-byte payload.
                            WorkspaceContentVerifier::new(entry.content)
                                .verify()
                                .map_err(invalid)?;
                            target.flush_async().await?;
                        } else {
                            access
                                .transfer
                                .read_file(
                                    &WorkspaceContentReadRequest {
                                        selection: access.wire.clone(),
                                        revision: page.revision,
                                        path: entry.path.clone(),
                                        version: entry.version.clone(),
                                    },
                                    entry.content,
                                    target.as_mut(),
                                    &mut check,
                                )
                                .await?;
                        }
                        drop(target);
                        check()?;
                        stage.accept_file(entry)?;
                    }
                    if let Some(revision) = traversal.completed_revision() {
                        break revision;
                    }
                }
                WorkspaceManifestOutcome::MissingRoot { revision } if at_root && writable => {
                    // Staging may create a local view of an absent root. The
                    // project root remains absent until the atomic finalization.
                    break revision;
                }
                WorkspaceManifestOutcome::MissingRoot { .. } if at_root => {
                    return Err(io::Error::new(
                        ErrorKind::NotFound,
                        "selected workspace root is absent",
                    ));
                }
                WorkspaceManifestOutcome::Conflict { .. }
                | WorkspaceManifestOutcome::MissingRoot { .. } => {
                    return Err(io::Error::new(
                        ErrorKind::Interrupted,
                        "workspace revision changed during capture",
                    ));
                }
            }
        };
        let wire = access.wire.clone();
        drop(access);
        Ok(Self {
            provider,
            resource,
            logical,
            root,
            revision,
            stage: TransactionStage::Streamed { wire, files: stage },
            captured_seal_authority,
            writable,
            maximum_resident_bytes,
        })
    }
    /// Capture a read-only snapshot of `root` for a synchronous caller.
    ///
    /// The returned view grants coherent read access to one consistent
    /// revision of the provider's workspace. It has no persistence authority,
    /// so nothing written to it reaches the provider. Native callers wait on a
    /// separate thread; in the browser the provider must answer without
    /// suspending, or the capture fails with `WouldBlock`.
    pub fn capture_read_view_blocking(
        provider: Arc<dyn FsProvider>,
        root: PathBuf,
        maximum: u64,
    ) -> io::Result<Arc<dyn FsProvider>> {
        crate::wait_for_fs("capture_read_view", move || async move {
            Ok(
                Self::capture(provider, root, false, maximum, &mut || Ok(()))
                    .await?
                    .view(),
            )
        })
    }
    pub fn view(&self) -> Arc<dyn FsProvider> {
        match &self.stage {
            TransactionStage::Local(stage) => stage.view(),
            TransactionStage::Streamed { files, .. } => files.view(),
        }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub async fn commit(
        self,
        checkpoint: WorkspaceTransferCheckpoint<'_>,
    ) -> io::Result<Option<WorkspacePublicationOutcome>> {
        self.commit_with_recovery_authority(checkpoint, &mut || Ok(()))
            .await
    }

    /// Reconcile a lost final response on the same transfer. Cancellation
    /// alone cannot undo a committed publication; a changed host authority
    /// may still prevent lookup and leave the original operation unsettled.
    pub async fn commit_with_recovery_authority(
        self,
        checkpoint: WorkspaceTransferCheckpoint<'_>,
        recovery_authority: WorkspaceTransferCheckpoint<'_>,
    ) -> io::Result<Option<WorkspacePublicationOutcome>> {
        self.commit_selected(
            checkpoint,
            recovery_authority,
            CommitSeal::None,
            |_| async { Ok(()) },
        )
        .await
    }

    /// For an explicitly selected streamed write, let its trusted host retain
    /// the exact sealed key before dispatching finish. The host attests the
    /// original authenticated installation, project and writer. Its hook owns
    /// durable storage and must independently fence its writes to that same
    /// live selection. A failed or revoked hook does not dispatch finish.
    ///
    /// No key is retained for an empty edit set. Local and read-only
    /// transactions do not support this host contract.
    pub async fn commit_with_before_finish<F, P>(
        self,
        authority: [u8; 32],
        checkpoint: WorkspaceTransferCheckpoint<'_>,
        recovery_authority: WorkspaceTransferCheckpoint<'_>,
        before_finish: F,
    ) -> io::Result<Option<WorkspacePublicationOutcome>>
    where
        F: FnOnce(SealedWorkspaceCommitKey) -> P,
        P: Future<Output = io::Result<()>>,
    {
        if authority == [0; 32] {
            return Err(invalid(
                "streamed workspace receipt requires an authenticated authority",
            ));
        }
        self.require_streamed_seal()?;
        self.commit_selected(
            checkpoint,
            recovery_authority,
            CommitSeal::External(authority),
            before_finish,
        )
        .await
    }

    /// Explicitly use this selected provider's seal port. Attest the original
    /// writable mount before staging edits, and retain the exact key before
    /// sending Finish. Give the original key to the caller's checkpoint so
    /// recovery can use it even if Finish loses its reply. An absent, retired
    /// or mismapped port never falls back.
    pub async fn commit_with_selected_seal<F, P>(
        self,
        checkpoint: WorkspaceTransferCheckpoint<'_>,
        recovery_authority: WorkspaceTransferCheckpoint<'_>,
        record_key: F,
    ) -> io::Result<Option<WorkspacePublicationOutcome>>
    where
        F: FnOnce(SealedWorkspaceCommitKey) -> P,
        P: Future<Output = io::Result<()>>,
    {
        self.require_streamed_seal()?;
        self.commit_selected(
            checkpoint,
            recovery_authority,
            CommitSeal::SelectedProvider,
            record_key,
        )
        .await
    }

    fn require_streamed_seal(&self) -> io::Result<()> {
        if self.writable && matches!(&self.stage, TransactionStage::Streamed { .. }) {
            Ok(())
        } else {
            Err(io::Error::new(
                ErrorKind::Unsupported,
                "receipt retention requires a selected streamed write",
            ))
        }
    }

    async fn commit_selected<F, P>(
        self,
        checkpoint: WorkspaceTransferCheckpoint<'_>,
        recovery_authority: WorkspaceTransferCheckpoint<'_>,
        seal: CommitSeal,
        before_finish: F,
    ) -> io::Result<Option<WorkspacePublicationOutcome>>
    where
        F: FnOnce(SealedWorkspaceCommitKey) -> P,
        P: Future<Output = io::Result<()>>,
    {
        if !self.writable {
            return Ok(None);
        }
        if self.captured_seal_authority.is_some() && !matches!(seal, CommitSeal::SelectedProvider) {
            return Err(io::Error::new(
                ErrorKind::PermissionDenied,
                "the captured workspace write requires its selected seal",
            ));
        }
        let mut check = || {
            checkpoint()?;
            check_resource(self.resource.as_ref())
        };
        check()?;
        let (wire, stage) = match self.stage {
            TransactionStage::Local(stage) => {
                let authority = local::LocalAuthority::select(self.provider.as_ref())
                    .ok_or_else(missing_streaming)?;
                return stage
                    .commit(
                        authority,
                        self.root,
                        self.revision,
                        self.resource.as_ref(),
                        &mut check,
                    )
                    .await;
            }
            TransactionStage::Streamed { wire, files } => (wire, files),
        };
        let access = publication::reopen(&self.provider, &self.logical, &wire)?;
        let (access, sealing_authority) = match seal {
            CommitSeal::None => (access, None),
            CommitSeal::External(authority) => (access, Some(authority)),
            CommitSeal::SelectedProvider => {
                let authority = access.transfer.prepare_workspace_seal(&mut check).await?;
                if authority.identity == [0; 32] {
                    return Err(invalid("workspace seal authority is invalid"));
                }
                if self
                    .captured_seal_authority
                    .is_some_and(|original| original != authority.identity)
                {
                    return Err(io::Error::new(
                        ErrorKind::PermissionDenied,
                        "workspace seal authority changed after capture",
                    ));
                }
                check()?;
                (
                    publication::reopen(&self.provider, &self.logical, &wire)?,
                    Some(authority.identity),
                )
            }
        };
        let start = WorkspacePublicationStart {
            id: WorkspacePublicationId::new(),
            selection: wire,
            expected_revision: self.revision,
        };
        let mut publisher = Publisher::new(access.transfer, &start)?;
        let mut hash_buffer = vec![0; self.maximum_resident_bytes.min(256 * 1024) as usize];
        for path in stage.paths(false)? {
            check()?;
            let path = path?;
            let mut source = stage.open_file(&path).await?;
            let identity = hash_file(source.as_mut(), &mut hash_buffer, &mut check).await?;
            if stage
                .original(&path)?
                .is_some_and(|before| before == identity)
            {
                continue;
            }
            if !start.selection.permits_file_write(&path) {
                return Err(io::Error::new(
                    ErrorKind::PermissionDenied,
                    "workspace edit targets or shadows an excluded subtree",
                ));
            }
            source.seek(SeekFrom::Start(0))?;
            let upload = publisher
                .transfer
                .stage_file(identity, source.as_mut(), &mut check)
                .await?;
            check()?;
            upload.validate().map_err(invalid)?;
            if upload.content != identity {
                return Err(invalid(
                    "staging receipt did not match the selected file content",
                ));
            }
            publisher
                .push(StagedWorkspaceEdit::Write { path, upload }, &mut check)
                .await?;
        }
        for path in stage.paths(true)? {
            check()?;
            let path = path?;
            if !stage.exists(&path)? {
                publisher
                    .push(StagedWorkspaceEdit::Remove { path }, &mut check)
                    .await?;
            }
        }
        publisher.flush(&mut check).await?;
        if !publisher.started {
            return Ok(None);
        }
        let request = publisher.transcript.finish();
        check()?;
        let access = if let Some(authority) = sealing_authority {
            let key = SealedWorkspaceCommitKey::new(
                authority,
                self.logical.clone(),
                start.clone(),
                request,
            );
            match seal {
                CommitSeal::SelectedProvider => {
                    access
                        .transfer
                        .retain_workspace_seal(&key, &mut check)
                        .await?;
                    check()?;
                    before_finish(key.clone()).await?;
                    // The caller's durable checkpoint may suspend. Retain
                    // the original authority rather than finishing under a
                    // different authenticated writer now using this mount.
                    check()?;
                    let access =
                        publication::reopen(&self.provider, &self.logical, &start.selection)?;
                    let current = access.transfer.prepare_workspace_seal(&mut check).await?;
                    key.verify_authority(current.identity)?;
                }
                CommitSeal::External(_) => before_finish(key).await?,
                CommitSeal::None => unreachable!("unselected seal has no authority"),
            }
            check()?;
            // A host save can suspend while the selected mount is replaced.
            // Verify the original wire route again before any finish call.
            publication::reopen(&self.provider, &self.logical, &start.selection)?
        } else {
            access
        };
        // Nothing after this call can safely assume an error means rejection.
        // Reconcile the exact operation with the same provider's receipt;
        // a cancelled computation does not invalidate that completed commit.
        match access
            .transfer
            .finish_publication(&request, &mut check)
            .await
            .and_then(|outcome| validate_receipt(request.id, outcome))
        {
            Ok(outcome) => Ok(Some(outcome)),
            Err(_) => {
                let mut check_receipt = || {
                    recovery_authority()?;
                    check_resource(self.resource.as_ref())
                };
                let receipt_access = async {
                    check_receipt()?;
                    if !matches!(seal, CommitSeal::SelectedProvider) {
                        return Ok(access);
                    }
                    // Recovery may use the original streamed receipt only
                    // while it still has the exact mapped/authenticated owner.
                    let access =
                        publication::reopen(&self.provider, &self.logical, &start.selection)?;
                    let proof = access.transfer.prepare_workspace_seal(&mut check_receipt).await?;
                    if Some(proof.identity) != sealing_authority {
                        return Err(io::Error::new(
                            ErrorKind::PermissionDenied,
                            "workspace receipt belongs to a different authenticated writer or project",
                        ));
                    }
                    check_receipt()?;
                    publication::reopen(&self.provider, &self.logical, &start.selection)
                }
                .await;
                if let Ok(access) = receipt_access {
                    if let Ok(Some(outcome)) = access
                        .transfer
                        .lookup_publication(&request, &mut check_receipt)
                        .await
                    {
                        if check_receipt().is_ok() {
                            if let Ok(outcome) = validate_receipt(request.id, outcome) {
                                return Ok(Some(outcome));
                            }
                        }
                    }
                }
                Err(io::Error::other(
                    crate::workspace::UnverifiedWorkspaceCommit { finish: request },
                ))
            }
        }
    }
}

async fn read_manifest_page(
    transfer: &dyn WorkspaceTransfer,
    traversal: &mut WorkspaceManifestTraversal,
    checkpoint: WorkspaceTransferCheckpoint<'_>,
) -> io::Result<WorkspaceManifestOutcome> {
    checkpoint()?;
    let request = traversal
        .request()
        .ok_or_else(|| invalid("incomplete workspace traversal"))?;
    let outcome = transfer.manifest(request, checkpoint).await?;
    checkpoint()?;
    if let WorkspaceManifestOutcome::Page { page } = &outcome {
        traversal.accept(page).map_err(invalid)?;
    }
    Ok(outcome)
}

fn open<'a>(
    provider: &'a Arc<dyn FsProvider>,
    scope: &WorkspaceTransferScope,
    writable: bool,
) -> io::Result<Option<WorkspaceTransferAccess<'a>>> {
    let access = provider.open_workspace_transfer(scope.clone(), writable)?;
    if access
        .as_ref()
        .is_some_and(|access| !access.matches(scope, writable))
    {
        return Err(io::Error::new(
            ErrorKind::PermissionDenied,
            "provider returned a different workspace selection",
        ));
    }
    Ok(access)
}

fn missing_streaming() -> io::Error {
    io::Error::new(
        ErrorKind::Unsupported,
        "this provider has no scoped workspace streaming authority",
    )
}

/// A provider offered neither publication route. A remote mount either opens a scoped stream
/// or keeps an in-process journal (`FsProvider::supports_local_async_workspace`), such as a
/// local cache that publishes there and uploads afterwards.
fn missing_authority() -> io::Error {
    io::Error::new(
        ErrorKind::Unsupported,
        "this provider has no scoped workspace streaming authority and no in-process workspace journal, so it cannot capture or publish a workspace transaction",
    )
}

fn check_resource(resource: Option<&CapturedFsResourceLease>) -> io::Result<()> {
    if resource.is_some_and(|lease| !lease.is_valid()) {
        Err(io::Error::new(
            ErrorKind::PermissionDenied,
            "original workspace resource lease is no longer valid",
        ))
    } else {
        Ok(())
    }
}

/// A receipt-bearing result must identify the exact publication being
/// completed or recovered. Conflict and ID reuse do not carry a receipt.
pub fn validate_receipt(
    id: WorkspacePublicationId,
    outcome: WorkspacePublicationOutcome,
) -> io::Result<WorkspacePublicationOutcome> {
    match &outcome {
        WorkspacePublicationOutcome::Published { receipt }
        | WorkspacePublicationOutcome::CommittedPendingRecovery { receipt }
        | WorkspacePublicationOutcome::DurabilityIndeterminate { receipt }
            if receipt.id != id =>
        {
            Err(invalid("workspace receipt did not match the finalization"))
        }
        _ => Ok(outcome),
    }
}

async fn hash_file(
    file: &mut dyn FileHandle,
    buffer: &mut [u8],
    check: WorkspaceTransferCheckpoint<'_>,
) -> io::Result<WorkspaceContentIdentity> {
    let mut hash = Sha256::new();
    let mut size = 0_u64;
    loop {
        check()?;
        let n = file.read_async(buffer).await?;
        check()?;
        if n == 0 {
            break;
        }
        if n > buffer.len() {
            return Err(invalid("workspace staging handle exceeded its read buffer"));
        }
        size = size
            .checked_add(n as u64)
            .ok_or_else(|| invalid("workspace file length overflow"))?;
        hash.update(&buffer[..n]);
    }
    let result = WorkspaceContentIdentity {
        size,
        sha256: WorkspaceContentDigest(hash.finalize().into()),
    };
    result.validate().map_err(invalid)?;
    Ok(result)
}

struct Publisher<'a> {
    transfer: &'a dyn WorkspaceTransfer,
    start: &'a WorkspacePublicationStart,
    transcript: WorkspacePublicationTranscript<'a>,
    edits: Vec<StagedWorkspaceEdit>,
    next: u64,
    started: bool,
}

impl<'a> Publisher<'a> {
    fn new(
        transfer: &'a dyn WorkspaceTransfer,
        start: &'a WorkspacePublicationStart,
    ) -> io::Result<Self> {
        Ok(Self {
            transfer,
            start,
            transcript: WorkspacePublicationTranscript::new(start).map_err(invalid)?,
            edits: Vec::new(),
            next: 0,
            started: false,
        })
    }

    async fn push(
        &mut self,
        edit: StagedWorkspaceEdit,
        check: WorkspaceTransferCheckpoint<'_>,
    ) -> io::Result<()> {
        self.edits.push(edit);
        if self.edits.len() == MAX_WORKSPACE_PAGE_ENTRIES {
            self.flush(check).await?;
        }
        Ok(())
    }

    async fn flush(&mut self, check: WorkspaceTransferCheckpoint<'_>) -> io::Result<()> {
        if self.edits.is_empty() {
            return Ok(());
        }
        check()?;
        if !self.started {
            if self
                .transfer
                .start_publication(self.start, check)
                .await?
                .next
                != 0
            {
                return Err(invalid(
                    "new workspace publication returned a nonzero offset",
                ));
            }
            check()?;
            self.started = true;
        }
        let page = WorkspacePublicationAppend {
            id: self.start.id,
            start: self.next,
            edits: std::mem::take(&mut self.edits),
        };
        let acknowledgement = self.transcript.append(&page).map_err(invalid)?;
        if self.transfer.append_publication(&page, check).await? != acknowledgement {
            return Err(invalid(
                "workspace append did not acknowledge the original page",
            ));
        }
        check()?;
        self.next = acknowledgement.next;
        Ok(())
    }
}

fn invalid(error: impl std::fmt::Display) -> io::Error {
    io::Error::new(ErrorKind::InvalidData, error.to_string())
}
