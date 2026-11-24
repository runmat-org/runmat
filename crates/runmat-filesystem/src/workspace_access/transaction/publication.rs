//! Publish explicit checked edits without converting renames to file diffs.
use super::{
    snapshot::{logical_selection, wire_path},
    *,
};
use crate::workspace::{
    publication_digest, WorkspaceBudget, WorkspaceBudgetExceeded, WorkspaceEdit,
    WorkspacePublicationRequest,
};
use serde::{Deserialize, Serialize};
use std::io::{Cursor, Read, Seek, Write};
use std::path::Path;

/// A staged transcript on one original provider. Staging has no visible
/// effect; the caller can persist the receipt key before attempting finish.
pub struct StreamedWorkspacePublication {
    provider: Arc<dyn FsProvider>,
    resource: Option<CapturedFsResourceLease>,
    key: StreamedWorkspaceReceiptKey,
}

/// Exact request needed to recover a durable receipt without restaging.
/// Its host still has to select the original project and principal.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StreamedWorkspaceReceiptKey {
    logical: WorkspaceTransferScope,
    start: WorkspacePublicationStart,
    finish: WorkspacePublicationFinish,
    checked_edit_digest: [u8; 32],
}

/// Exact sealed key from an implicit streamed transaction. A saved key grants
/// no authority: the host must independently attest the current authenticated
/// installation, project and writer before recovering an existing receipt.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SealedWorkspaceCommitKey {
    authority: [u8; 32],
    logical: WorkspaceTransferScope,
    start: WorkspacePublicationStart,
    finish: WorkspacePublicationFinish,
}

impl SealedWorkspaceCommitKey {
    pub(super) fn new(
        authority: [u8; 32],
        logical: WorkspaceTransferScope,
        start: WorkspacePublicationStart,
        finish: WorkspacePublicationFinish,
    ) -> Self {
        Self {
            authority,
            logical,
            start,
            finish,
        }
    }

    pub fn logical_selection(&self) -> &WorkspaceTransferScope {
        &self.logical
    }

    pub fn wire_selection(&self) -> &WorkspaceTransferScope {
        &self.start.selection
    }

    pub fn finish_request(&self) -> &WorkspacePublicationFinish {
        &self.finish
    }

    fn validate_finish(&self, expected: &WorkspacePublicationFinish) -> io::Result<()> {
        if self.finish != *expected
            || self.finish.id != self.start.id
            || self.finish.edit_count == 0
        {
            return Err(invalid("workspace receipt differs from the sealed finish"));
        }
        Ok(())
    }

    pub(super) fn verify_authority(&self, attested: [u8; 32]) -> io::Result<()> {
        if attested == [0; 32] || attested != self.authority {
            return Err(io::Error::new(
                ErrorKind::PermissionDenied,
                "workspace receipt belongs to a different authenticated writer or project",
            ));
        }
        Ok(())
    }

    async fn reopen_selected<'a>(
        &self,
        provider: &'a Arc<dyn FsProvider>,
        checkpoint: WorkspaceTransferCheckpoint<'_>,
    ) -> io::Result<WorkspaceTransferAccess<'a>> {
        checkpoint()?;
        let access = reopen(provider, &self.logical, &self.start.selection)?;
        let authority = access.transfer.prepare_workspace_seal(checkpoint).await?;
        self.verify_authority(authority.identity)?;
        checkpoint()?;
        reopen(provider, &self.logical, &self.start.selection)
    }

    /// Re-attest a fresh selected provider and confirm only this known seal.
    /// Retain both original scopes: an overlay may exclude reserved roots
    /// from the wire selection, but must still reopen exactly the same map.
    /// This checks seal retention, not the outcome of Finish.
    pub async fn confirm_with_selected_provider(
        &self,
        provider: &Arc<dyn FsProvider>,
        expected: &WorkspacePublicationFinish,
        checkpoint: WorkspaceTransferCheckpoint<'_>,
    ) -> io::Result<bool> {
        self.validate_finish(expected)?;
        if provider.path_namespace() != FsPathNamespace::VirtualRooted {
            return Err(missing_streaming());
        }
        let resource = capture_resource_lease_for_effect(Arc::clone(provider))?;
        let mut check = || {
            checkpoint()?;
            check_resource(resource.as_ref())
        };
        let access = self.reopen_selected(provider, &mut check).await?;
        let matched = access
            .transfer
            .confirm_workspace_seal(self, &mut check)
            .await?;
        check()?;
        reopen(provider, &self.logical, &self.start.selection)?;
        Ok(matched)
    }

    /// After reconnecting, query the original Finish on a freshly attested
    /// provider. The saved key is not an authorization grant. If the receipt
    /// is missing, leave the record unresolved and do not restage edits.
    pub async fn lookup_with_selected_provider(
        &self,
        provider: &Arc<dyn FsProvider>,
        expected: &WorkspacePublicationFinish,
        checkpoint: WorkspaceTransferCheckpoint<'_>,
    ) -> io::Result<Option<WorkspacePublicationOutcome>> {
        self.validate_finish(expected)?;
        if provider.path_namespace() != FsPathNamespace::VirtualRooted {
            return Err(missing_streaming());
        }
        let resource = capture_resource_lease_for_effect(Arc::clone(provider))?;
        let mut check = || {
            checkpoint()?;
            check_resource(resource.as_ref())
        };
        let access = self.reopen_selected(provider, &mut check).await?;
        let outcome = lookup_exact(access.transfer, &self.finish, &mut check).await?;
        self.reopen_selected(provider, &mut check).await?;
        Ok(outcome)
    }

    /// Query only the original receipt. The host must supply an identity
    /// freshly attested for this provider and a checkpoint which fences that
    /// selection. Missing means unresolved; it never authorizes restaging.
    pub async fn lookup_with_attested_authority(
        &self,
        provider: &Arc<dyn FsProvider>,
        attested_authority: [u8; 32],
        expected: &WorkspacePublicationFinish,
        checkpoint: WorkspaceTransferCheckpoint<'_>,
    ) -> io::Result<Option<WorkspacePublicationOutcome>> {
        self.verify_authority(attested_authority)?;
        self.validate_finish(expected)?;
        if provider.path_namespace() != FsPathNamespace::VirtualRooted {
            return Err(missing_streaming());
        }
        let resource = capture_resource_lease_for_effect(Arc::clone(provider))?;
        let mut check = || {
            checkpoint()?;
            check_resource(resource.as_ref())
        };
        check()?;
        let access = reopen(provider, &self.logical, &self.start.selection)?;
        lookup_exact(access.transfer, &self.finish, &mut check).await
    }
}

impl WorkspaceTransaction {
    /// Use only the original provider, authority and mapped scope of the
    /// checked draft. Its unsealed disposition never replays edit pages.
    pub async fn streamed_edit_attempt(
        provider: &Arc<dyn FsProvider>,
        checked: &WorkspacePublicationRequest,
        attempt: &WorkspacePublicationAttempt,
        action: WorkspacePublicationAttemptAction,
        checkpoint: WorkspaceTransferCheckpoint<'_>,
    ) -> io::Result<WorkspacePublicationAttemptStatus> {
        attempt.validate().map_err(invalid)?;
        if attempt.start.id != checked.id
            || attempt.start.expected_revision != checked.expected_revision
            || attempt.draft_digest.0 != publication_digest(checked)?
        {
            return Err(invalid(
                "workspace publication attempt differs from the checked edits",
            ));
        }
        let logical = logical_selection(&checked.root, &checked.excluded_subtrees)?;
        let resource = capture_resource_lease_for_effect(Arc::clone(provider))?;
        let mut check = || {
            checkpoint()?;
            check_resource(resource.as_ref())
        };
        check()?;
        let access = reopen(provider, &logical, &attempt.start.selection)?;
        let outcome = access
            .transfer
            .publication_attempt(action, attempt, &mut check)
            .await?;
        check()?;
        Ok(outcome)
    }

    /// Upload and seal the original ordered edit transcript without committing.
    /// Keep the checked ID, base revision, and effective mount unchanged.
    pub async fn stage_streamed_edits(
        provider: &Arc<dyn FsProvider>,
        checked: &WorkspacePublicationRequest,
        captured_wire: &WorkspaceTransferScope,
        budget: WorkspaceBudget,
        checkpoint: WorkspaceTransferCheckpoint<'_>,
    ) -> io::Result<StreamedWorkspacePublication> {
        if checked.edits.is_empty() {
            return Err(invalid("workspace publication must contain an edit"));
        }
        budget
            .check_edits(&checked.edits)
            .map_err(WorkspaceBudgetExceeded::into_io)?;
        let logical = logical_selection(&checked.root, &checked.excluded_subtrees)?;
        let resource = capture_resource_lease_for_effect(Arc::clone(provider))?;
        let mut check = || {
            checkpoint()?;
            check_resource(resource.as_ref())
        };
        check()?;
        let access = reopen(provider, &logical, captured_wire)?;
        for edit in &checked.edits {
            check()?;
            match edit {
                WorkspaceEdit::Write { path, .. } | WorkspaceEdit::Remove { path } => {
                    editable_path(path, &logical, captured_wire)?;
                }
                WorkspaceEdit::Rename { from, to } => {
                    editable_path(from, &logical, captured_wire)?;
                    editable_path(to, &logical, captured_wire)?;
                }
            }
        }
        let checked_edit_digest = publication_digest(checked)?;
        check()?;
        let start = WorkspacePublicationStart {
            id: checked.id,
            selection: access.wire.clone(),
            expected_revision: checked.expected_revision,
        };
        let mut publisher = Publisher::new(access.transfer, &start)?;
        for edit in &checked.edits {
            check()?;
            let staged = match edit {
                WorkspaceEdit::Write { path, bytes } => {
                    let content = WorkspaceContentIdentity {
                        size: bytes.len() as u64,
                        sha256: WorkspaceContentDigest(Sha256::digest(bytes).into()),
                    };
                    content.validate().map_err(invalid)?;
                    let mut source = CheckedBytes(Cursor::new(bytes.as_slice()));
                    let upload = access
                        .transfer
                        .stage_file(content, &mut source, &mut check)
                        .await?;
                    check()?;
                    upload.validate().map_err(invalid)?;
                    if upload.content != content {
                        return Err(invalid(
                            "staging receipt did not match the checked file content",
                        ));
                    }
                    StagedWorkspaceEdit::Write {
                        path: wire_path(path)?.into(),
                        upload,
                    }
                }
                WorkspaceEdit::Remove { path } => StagedWorkspaceEdit::Remove {
                    path: wire_path(path)?.into(),
                },
                WorkspaceEdit::Rename { from, to } => StagedWorkspaceEdit::Rename {
                    from: wire_path(from)?.into(),
                    to: wire_path(to)?.into(),
                },
            };
            publisher.push(staged, &mut check).await?;
        }
        publisher.flush(&mut check).await?;
        let finish = publisher.transcript.finish();
        check()?;
        Ok(StreamedWorkspacePublication {
            provider: Arc::clone(provider),
            resource,
            key: StreamedWorkspaceReceiptKey {
                logical,
                start,
                finish,
                checked_edit_digest,
            },
        })
    }
}

impl StreamedWorkspacePublication {
    /// Check that a saved publication still belongs to this provider's exact
    /// writable transfer scope, without issuing any transfer requests.
    pub fn validate_selection(
        provider: &Arc<dyn FsProvider>,
        request: &WorkspacePublicationRequest,
        wire: &WorkspaceTransferScope,
    ) -> io::Result<()> {
        let logical = logical_selection(&request.root, &request.excluded_subtrees)?;
        reopen(provider, &logical, wire).map(|_| ())
    }

    pub fn receipt_key(&self) -> &StreamedWorkspaceReceiptKey {
        &self.key
    }

    /// Send the same sealed transcript on every attempt. If its reply is lost,
    /// a cancellation cannot undo server-side effects; reconcile the original
    /// receipt when the original resource lease is still usable.
    pub async fn finish(
        &self,
        checkpoint: WorkspaceTransferCheckpoint<'_>,
    ) -> io::Result<WorkspacePublicationOutcome> {
        self.finish_with_recovery_authority(checkpoint, &mut || Ok(()))
            .await
    }

    /// The caller can separately fence post-finish receipt lookup on its
    /// original host authority, without treating user cancellation as a rollback.
    pub async fn finish_with_recovery_authority(
        &self,
        checkpoint: WorkspaceTransferCheckpoint<'_>,
        recovery_authority: WorkspaceTransferCheckpoint<'_>,
    ) -> io::Result<WorkspacePublicationOutcome> {
        let mut check = || {
            checkpoint()?;
            check_resource(self.resource.as_ref())
        };
        check()?;
        let access = reopen(&self.provider, &self.key.logical, &self.key.start.selection)?;
        check()?;
        let request = &self.key.finish;
        let outcome = access
            .transfer
            .finish_publication(request, &mut check)
            .await
            .and_then(|outcome| validate_receipt(request.id, outcome));
        match outcome {
            Ok(outcome) => Ok(outcome),
            Err(_) => {
                let mut check = || {
                    recovery_authority()?;
                    check_resource(self.resource.as_ref())
                };
                if check().is_ok() {
                    if let Ok(Some(outcome)) =
                        lookup_exact(access.transfer, request, &mut check).await
                    {
                        return Ok(outcome);
                    }
                }
                Err(io::Error::other(
                    crate::workspace::UnverifiedWorkspaceCommit { finish: *request },
                ))
            }
        }
    }
}

impl StreamedWorkspaceReceiptKey {
    pub fn wire_selection(&self) -> &WorkspaceTransferScope {
        &self.start.selection
    }

    pub fn finish_request(&self) -> &WorkspacePublicationFinish {
        &self.finish
    }

    /// Match the retained draft before using this key with its admitted host.
    pub fn matches_request(&self, checked: &WorkspacePublicationRequest) -> io::Result<bool> {
        Ok(
            self.logical == logical_selection(&checked.root, &checked.excluded_subtrees)?
                && self.start.expected_revision == checked.expected_revision
                && self.start.id == checked.id
                && self.finish.id == checked.id
                && self.finish.edit_count == checked.edits.len() as u64
                && self.checked_edit_digest == publication_digest(checked)?,
        )
    }

    /// Recover only an existing receipt through the original authorized scope.
    /// A missing receipt is not evidence that a prior finish did not commit.
    pub async fn lookup(
        &self,
        provider: &Arc<dyn FsProvider>,
        checked: &WorkspacePublicationRequest,
        checkpoint: WorkspaceTransferCheckpoint<'_>,
    ) -> io::Result<Option<WorkspacePublicationOutcome>> {
        if self.finish.id != self.start.id
            || self.finish.edit_count != checked.edits.len() as u64
            || !self.matches_request(checked)?
        {
            return Err(invalid("workspace receipt key is inconsistent"));
        }
        let resource = capture_resource_lease_for_effect(Arc::clone(provider))?;
        let mut check = || {
            checkpoint()?;
            check_resource(resource.as_ref())
        };
        check()?;
        let access = reopen(provider, &self.logical, &self.start.selection)?;
        lookup_exact(access.transfer, &self.finish, &mut check).await
    }
}

async fn lookup_exact(
    transfer: &dyn WorkspaceTransfer,
    request: &WorkspacePublicationFinish,
    checkpoint: WorkspaceTransferCheckpoint<'_>,
) -> io::Result<Option<WorkspacePublicationOutcome>> {
    checkpoint()?;
    let receipt = transfer.lookup_publication(request, checkpoint).await?;
    checkpoint()?;
    receipt
        .map(|outcome| validate_receipt(request.id, outcome))
        .transpose()
}

pub(super) fn reopen<'a>(
    provider: &'a Arc<dyn FsProvider>,
    logical: &WorkspaceTransferScope,
    wire: &WorkspaceTransferScope,
) -> io::Result<WorkspaceTransferAccess<'a>> {
    if provider.path_namespace() != FsPathNamespace::VirtualRooted {
        return Err(missing_streaming());
    }
    validate_scope(logical)?;
    validate_scope(wire)?;
    let access = open(provider, logical, true)?.ok_or_else(missing_streaming)?;
    if &access.wire != wire {
        return Err(io::Error::new(
            ErrorKind::PermissionDenied,
            "original workspace mount changed before publication",
        ));
    }
    Ok(access)
}

fn editable_path(
    path: &Path,
    logical: &WorkspaceTransferScope,
    wire: &WorkspaceTransferScope,
) -> io::Result<()> {
    let path = wire_path(path)?;
    validate_relative_path(path).map_err(invalid)?;
    if !logical.permits_file_write(path) || !wire.permits_file_write(path) {
        return Err(io::Error::new(
            ErrorKind::PermissionDenied,
            "checked edit targets or shadows an excluded subtree",
        ));
    }
    Ok(())
}

struct CheckedBytes<'a>(Cursor<&'a [u8]>);

impl Read for CheckedBytes<'_> {
    fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> {
        self.0.read(bytes)
    }
}

impl Seek for CheckedBytes<'_> {
    fn seek(&mut self, position: SeekFrom) -> io::Result<u64> {
        self.0.seek(position)
    }
}

impl Write for CheckedBytes<'_> {
    fn write(&mut self, _: &[u8]) -> io::Result<usize> {
        Err(io::Error::new(
            ErrorKind::Unsupported,
            "checked source bytes are read-only",
        ))
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl FileHandle for CheckedBytes<'_> {}
