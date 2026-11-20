//! An immutable start marker and sealed receipt key live with each source draft.
//! Neither record attests to compiler checks after restart.
use super::*;
use crate::PreparedFeaWorkspacePublication;
use runmat_execution::{cancellation::CancellationSource, CancellationReason, CancellationToken};
use runmat_filesystem::{
    workspace::streaming::{
        WorkspacePublicationAttempt, WorkspacePublicationAttemptAction,
        WorkspacePublicationAttemptStatus, WorkspacePublicationDigest, WorkspacePublicationStart,
        WorkspaceTransferScope,
    },
    workspace_access::{
        StreamedWorkspacePublication, StreamedWorkspaceReceiptKey, WorkspaceTransaction,
    },
};
use serde::de::DeserializeOwned;
use std::{io, path::Path};

pub(super) const ATTEMPTS: &str = ".streamed-attempts";
const MAX_ATTEMPT_BYTES: u64 = 16 * 1024;

/// The trusted host binds a handle to the selected provider and a stable,
/// non-secret identity of its authenticated server, project and principal.
/// Do not derive this identifier from an access token or from the mount path.
pub struct SelectedFeaDraftAuthority {
    provider: Arc<dyn FsProvider>,
    identity: [u8; 32],
    host_selection: CancellationToken,
    session_selection: CancellationSource,
}

impl SelectedFeaDraftAuthority {
    /// The host must supply the revocation token from its selected writable
    /// authenticated generation. Its stable identity is for persisted
    /// receipts; it never substitutes for a live selection.
    pub fn new(
        provider: Arc<dyn FsProvider>,
        identity: [u8; 32],
        host_selection: CancellationToken,
    ) -> Result<Self, String> {
        if identity == [0; 32] {
            return Err("streamed source drafts require a selected authority identity".into());
        }
        Ok(Self {
            provider,
            identity,
            host_selection,
            session_selection: CancellationSource::new(),
        })
    }

    pub(super) fn check_selected(&self) -> io::Result<()> {
        if self.host_selection.is_cancelled()
            || self.session_selection.token().is_cancelled()
            || !Arc::ptr_eq(&self.provider, &runmat_filesystem::current_provider())
        {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "source draft provider is no longer selected",
            ));
        }
        Ok(())
    }

    /// Let the containing host revoke this selection while the session is
    /// borrowed by an in-flight draft operation.
    pub fn revocation_handle(&self) -> CancellationSource {
        self.session_selection.clone()
    }

    fn revoke(&self) {
        self.session_selection.cancel(CancellationReason::Shutdown);
    }

    pub(super) fn selection_for(
        &self,
        plan: &PreparedFeaWorkspacePublication,
    ) -> Result<StreamedDraftSelection, String> {
        self.check_selected().map_err(display_error)?;
        if !Arc::ptr_eq(&self.provider, &plan.provider) {
            return Err("checked plan belongs to a different source draft provider".into());
        }
        let wire = plan
            .streamed_selection
            .clone()
            .ok_or("checked plan has no streamed workspace selection")?;
        Ok(StreamedDraftSelection {
            identity: self.identity,
            wire,
        })
    }

    pub(super) fn check_draft<'a>(
        &self,
        stage: &'a Stage,
    ) -> Result<&'a StreamedDraftSelection, String> {
        self.check_selected().map_err(display_error)?;
        let selection = stage
            .streamed
            .as_ref()
            .ok_or("source draft was captured on the legacy route")?;
        if selection.identity != self.identity {
            return Err("source draft belongs to a different streamed workspace authority".into());
        }
        StreamedWorkspacePublication::validate_selection(
            &self.provider,
            &stage.publication,
            &selection.wire,
        )
        .map_err(display_error)?;
        Ok(selection)
    }

    pub(super) async fn ensure_reviewable(
        &self,
        provider: &Arc<dyn FsProvider>,
        root: &Path,
        stage: &Stage,
    ) -> Result<(), String> {
        let mut check = || self.check_selected();
        if matches!(
            read_attempt::<StartRecord>(
                provider,
                &attempt_path(root, stage.id, "started"),
                &mut check
            )
            .await?,
            Some(StartRecord::Discarded(_))
        ) {
            return Err(DISCARDED_DRAFT.into());
        }
        Ok(())
    }

    pub(super) async fn discard_draft(
        &self,
        provider: &Arc<dyn FsProvider>,
        root: &Path,
        stage: &Stage,
    ) -> Result<(), String> {
        let mut check = || self.check_selected();
        let expected = StartedAttempt::from_stage(stage, self.check_draft(stage)?.clone())?;
        let mut state = read_attempt_state(provider, root, stage.id, &expected, &mut check).await?;
        if matches!(state, AttemptState::Unstarted) {
            // Exactly one caller can claim this immutable slot. Merely reading
            // an absent marker would let another session start after discard.
            let start_path = attempt_path(root, stage.id, "started");
            let directory = start_path
                .parent()
                .ok_or("invalid source attempt directory")?;
            check().map_err(display_error)?;
            provider
                .create_dir_all(directory)
                .await
                .map_err(display_error)?;
            let marker = UnstartedDiscard {
                discarded: expected.clone(),
            };
            state = if create_attempt(provider, &start_path, &marker, &mut check).await? {
                AttemptState::Discarded
            } else {
                read_attempt_state(provider, root, stage.id, &expected, &mut check).await?
            };
        }
        match state {
            AttemptState::Discarded => {}
            AttemptState::Sealed(sealed) => {
                match lookup_sealed(provider, stage, &expected, sealed, &mut check).await? {
                    Some(WorkspacePublicationOutcome::Published { .. }) => {}
                    None if expected
                        .disposition(
                            provider,
                            stage,
                            WorkspacePublicationAttemptAction::Status,
                            &mut check,
                        )
                        .await?
                        == WorkspacePublicationAttemptStatus::Aborted => {}
                    _ => return Err(UNRESOLVED_RECEIPT.into()),
                }
            }
            AttemptState::Unsealed => {
                if expected
                    .disposition(
                        provider,
                        stage,
                        WorkspacePublicationAttemptAction::Abort,
                        &mut check,
                    )
                    .await?
                    != WorkspacePublicationAttemptStatus::Aborted
                {
                    return Err("The Server could not confirm an abort of the original attempt. The source draft was kept.".into());
                }
            }
            AttemptState::Unstarted => {
                return Err("the original source attempt changed; the source draft was kept".into())
            }
        }
        // Keep the original attempt, receipt and any discard fence intact.
        check().map_err(display_error)?;
        provider
            .remove_file(&path(root, stage.id))
            .await
            .map_err(display_error)
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct StreamedDraftSelection {
    identity: [u8; 32],
    wire: WorkspaceTransferScope,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct StartedAttempt {
    id: FeaChangeSetId,
    selection: StreamedDraftSelection,
    draft_digest: [u8; 32],
}

impl StartedAttempt {
    fn from_stage(stage: &Stage, selection: StreamedDraftSelection) -> Result<Self, String> {
        Ok(Self {
            id: stage.id,
            selection,
            draft_digest: publication_digest(&stage.publication).map_err(display_error)?,
        })
    }

    async fn disposition(
        &self,
        provider: &Arc<dyn FsProvider>,
        stage: &Stage,
        action: WorkspacePublicationAttemptAction,
        check: WorkspaceTransferCheckpoint<'_>,
    ) -> Result<WorkspacePublicationAttemptStatus, String> {
        let original = WorkspacePublicationAttempt {
            start: WorkspacePublicationStart {
                id: stage.publication.id,
                selection: self.selection.wire.clone(),
                expected_revision: stage.publication.expected_revision,
            },
            authority: self.selection.identity,
            draft_digest: WorkspacePublicationDigest(self.draft_digest),
        };
        WorkspaceTransaction::streamed_edit_attempt(
            provider,
            &stage.publication,
            &original,
            action,
            check,
        )
        .await
        .map_err(display_error)
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct UnstartedDiscard {
    discarded: StartedAttempt,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum StartRecord {
    Publishing(StartedAttempt),
    Discarded(UnstartedDiscard),
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SealedAttempt {
    started: StartedAttempt,
    key: StreamedWorkspaceReceiptKey,
}

enum AttemptState {
    Unstarted,
    Discarded,
    Unsealed,
    Sealed(SealedAttempt),
}

const DISCARDED_DRAFT: &str = "the source draft was discarded before publication started";
const UNSEALED_DRAFT: &str = "the original streamed attempt has not sealed; it was not restaged";
const ABORTED_DRAFT: &str =
    "the Server confirmed the original streamed attempt was aborted; it was not restaged";
const UNRESOLVED_RECEIPT: &str =
    "the original streamed publication receipt is unresolved; it was not restaged or discarded";

fn attempt_path(root: &Path, id: FeaChangeSetId, phase: &str) -> PathBuf {
    root.join(DIRECTORY)
        .join(ATTEMPTS)
        .join(format!("{}-{phase}.json", uuid::Uuid::from_bytes(id.0)))
}

impl RunMatSession {
    /// Install a trusted host's selected draft owner for the existing
    /// proposal ingress. Plain runtimes never infer this authorization from
    /// filesystem features, draft data, or an execution request.
    pub fn install_selected_fea_draft_authority(
        &mut self,
        authority: SelectedFeaDraftAuthority,
    ) -> Result<(), String> {
        authority.check_selected().map_err(display_error)?;
        self.revoke_selected_fea_draft_authority();
        self.selected_fea_draft_authority = Some(std::rc::Rc::new(authority));
        Ok(())
    }

    /// Retain the revoked selection as a fence: this session must not route
    /// a pending recovery through legacy after authentication or mount change.
    pub fn revoke_selected_fea_draft_authority(&mut self) {
        if let Some(authority) = &self.selected_fea_draft_authority {
            authority.revoke();
        }
    }

    /// Draft operations are interruptible only when they enter the selected
    /// host path. The legacy files' proposal path retains its old lifecycle.
    pub fn selected_fea_draft_interrupt_handle(&self) -> Option<CancellationSource> {
        self.selected_fea_draft_authority
            .as_ref()
            .map(|_| self.interrupt_handle())
    }

    pub(super) async fn publish_fea_changes_in_streamed_workspace(
        &mut self,
        id: FeaChangeSetId,
        authority: &SelectedFeaDraftAuthority,
        checkpoint: WorkspaceTransferCheckpoint<'_>,
    ) -> Result<FeaChangeSetPublication, String> {
        let mut check = || {
            checkpoint()?;
            authority.check_selected()
        };
        check().map_err(display_error)?;
        let (provider, root, _) = self.change_set_scope();
        let stage = Self::read_change_set_on(provider.as_ref(), &root, id).await?;
        check().map_err(display_error)?;
        let selection = authority.check_draft(&stage)?.clone();
        let started = StartedAttempt::from_stage(&stage, selection)?;
        if let Some(outcome) =
            recover_attempt(&provider, &root, &stage, &started, &mut check).await?
        {
            return Ok(outcome);
        }

        self.validate_change_set_environment(&stage)?;
        let mut prepared = match self
            .prepare_streamed_fea_workspace_publication_at(
                stage.source_edits()?,
                Some(stage.publication.expected_revision),
                &mut check,
            )
            .await?
        {
            Ok(prepared) => prepared,
            Err(current) => {
                return Ok(publication(WorkspacePublicationOutcome::Conflict {
                    current,
                }))
            }
        };
        if !prepared.check().publication_valid {
            return Ok(FeaChangeSetPublication::Invalid {
                roots: prepared.check().roots.clone(),
            });
        }
        prepared.request.id = stage.publication.id;
        if authority.selection_for(&prepared)? != started.selection
            || prepared.request != stage.publication
        {
            return Err(
                "checked edits or selected workspace changed after saving the source draft".into(),
            );
        }
        let start_path = attempt_path(&root, id, "started");
        let directory = start_path
            .parent()
            .ok_or("invalid source attempt directory")?;
        check().map_err(display_error)?;
        provider
            .create_dir_all(directory)
            .await
            .map_err(display_error)?;
        if !create_attempt(&provider, &start_path, &started, &mut check).await? {
            return recover_attempt(&provider, &root, &stage, &started, &mut check)
                .await?
                .ok_or_else(|| {
                    "the original streamed attempt changed; nothing was restaged".into()
                });
        }

        match started
            .disposition(
                &provider,
                &stage,
                WorkspacePublicationAttemptAction::Bind,
                &mut check,
            )
            .await?
        {
            WorkspacePublicationAttemptStatus::Open => {}
            WorkspacePublicationAttemptStatus::Aborted => return Err(ABORTED_DRAFT.into()),
            WorkspacePublicationAttemptStatus::Indeterminate => return Err(UNSEALED_DRAFT.into()),
        }

        let staged = self
            .stage_streamed_fea_workspace_publication(&prepared, &mut check)
            .await?;
        let sealed = SealedAttempt {
            started,
            key: staged.receipt_key().clone(),
        };
        if !create_attempt(
            &provider,
            &attempt_path(&root, id, "sealed"),
            &sealed,
            &mut check,
        )
        .await?
        {
            return recover_attempt(&provider, &root, &stage, &sealed.started, &mut check)
                .await?
                .ok_or_else(|| "the original sealed receipt key could not be confirmed".into());
        }
        self.finish_streamed_fea_workspace_publication(&staged, &mut check, &mut || {
            authority.check_selected()
        })
        .await
        .map(publication)
    }
}

async fn recover_attempt(
    provider: &Arc<dyn FsProvider>,
    root: &Path,
    stage: &Stage,
    expected: &StartedAttempt,
    check: WorkspaceTransferCheckpoint<'_>,
) -> Result<Option<FeaChangeSetPublication>, String> {
    match read_attempt_state(provider, root, stage.id, expected, check).await? {
        AttemptState::Unstarted => Ok(None),
        AttemptState::Discarded => Err(DISCARDED_DRAFT.into()),
        AttemptState::Unsealed => Err(unsealed_message(
            expected
                .disposition(
                    provider,
                    stage,
                    WorkspacePublicationAttemptAction::Status,
                    check,
                )
                .await?,
        )
        .into()),
        AttemptState::Sealed(sealed) => {
            match lookup_sealed(provider, stage, expected, sealed, check).await? {
                Some(outcome) => Ok(Some(publication(outcome))),
                None => {
                    // A concurrent explicit discard may prove a terminal abort
                    // after this process saved its local key, before Server finish.
                    let status = expected
                        .disposition(
                            provider,
                            stage,
                            WorkspacePublicationAttemptAction::Status,
                            check,
                        )
                        .await?;
                    Err(if status == WorkspacePublicationAttemptStatus::Aborted {
                        ABORTED_DRAFT
                    } else {
                        UNRESOLVED_RECEIPT
                    }
                    .into())
                }
            }
        }
    }
}

fn unsealed_message(status: WorkspacePublicationAttemptStatus) -> &'static str {
    match status {
        WorkspacePublicationAttemptStatus::Aborted => ABORTED_DRAFT,
        WorkspacePublicationAttemptStatus::Open => UNSEALED_DRAFT,
        WorkspacePublicationAttemptStatus::Indeterminate =>
            "the Server could not determine the original streamed attempt; the source draft was kept and nothing was restaged",
    }
}

async fn read_attempt_state(
    provider: &Arc<dyn FsProvider>,
    root: &Path,
    id: FeaChangeSetId,
    expected: &StartedAttempt,
    check: WorkspaceTransferCheckpoint<'_>,
) -> Result<AttemptState, String> {
    // Read the dependent marker first. A concurrent start/seal can yield
    // Unsealed, which deliberately preserves the draft pending another read.
    let sealed: Option<SealedAttempt> =
        read_attempt(provider, &attempt_path(root, id, "sealed"), check).await?;
    let started: Option<StartRecord> =
        read_attempt(provider, &attempt_path(root, id, "started"), check).await?;
    match (started, sealed) {
        (None, None) => Ok(AttemptState::Unstarted),
        (Some(StartRecord::Discarded(marker)), None) if &marker.discarded == expected => {
            Ok(AttemptState::Discarded)
        }
        (Some(StartRecord::Publishing(start)), None) if &start == expected => {
            Ok(AttemptState::Unsealed)
        }
        (Some(StartRecord::Publishing(start)), Some(sealed))
            if &start == expected && &sealed.started == expected =>
        {
            Ok(AttemptState::Sealed(sealed))
        }
        _ => Err("source draft attempt belongs to a different selection or edit transcript".into()),
    }
}

async fn lookup_sealed(
    provider: &Arc<dyn FsProvider>,
    stage: &Stage,
    expected: &StartedAttempt,
    sealed: SealedAttempt,
    check: WorkspaceTransferCheckpoint<'_>,
) -> Result<Option<WorkspacePublicationOutcome>, String> {
    if sealed.key.wire_selection() != &expected.selection.wire {
        return Err(
            "sealed source draft receipt key belongs to a different workspace scope".into(),
        );
    }
    sealed
        .key
        .lookup(provider, &stage.publication, check)
        .await
        .map_err(display_error)
}

async fn create_attempt<T: Serialize>(
    provider: &Arc<dyn FsProvider>,
    path: &Path,
    attempt: &T,
    check: WorkspaceTransferCheckpoint<'_>,
) -> Result<bool, String> {
    let bytes = serde_json::to_vec(attempt).map_err(display_error)?;
    if bytes.len() as u64 > MAX_ATTEMPT_BYTES {
        return Err("source draft attempt exceeds its record budget".into());
    }
    check().map_err(display_error)?;
    let result = provider
        .atomic_create_new(path, &bytes)
        .await
        .map_err(display_error)?;
    check().map_err(display_error)?;
    Ok(matches!(result, AtomicCreateResult::Published { .. }))
}

async fn read_attempt<T: DeserializeOwned>(
    provider: &Arc<dyn FsProvider>,
    path: &Path,
    check: WorkspaceTransferCheckpoint<'_>,
) -> Result<Option<T>, String> {
    check().map_err(display_error)?;
    let metadata = provider.metadata(path).await;
    check().map_err(display_error)?;
    let metadata = match metadata {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(display_error(error)),
    };
    if !metadata.is_file() || metadata.len() > MAX_ATTEMPT_BYTES {
        return Err("invalid source draft attempt record".into());
    }
    let bytes = provider.read(path).await.map_err(display_error)?;
    check().map_err(display_error)?;
    if bytes.len() as u64 > MAX_ATTEMPT_BYTES {
        return Err("source draft attempt exceeds its record budget".into());
    }
    serde_json::from_slice(&bytes)
        .map(Some)
        .map_err(display_error)
}

fn display_error(error: impl std::fmt::Display) -> String {
    error.to_string()
}

pub(super) fn check_draft_cancellation(token: &CancellationToken) -> io::Result<()> {
    if token.is_cancelled() {
        return Err(io::Error::new(
            io::ErrorKind::Interrupted,
            "source draft operation was cancelled",
        ));
    }
    Ok(())
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;
