//! An immutable start marker and sealed receipt key live with each source draft.
//! Neither record attests to compiler checks after restart.
use super::*;
use crate::PreparedFeaWorkspacePublication;
use runmat_filesystem::{
    workspace::streaming::WorkspaceTransferScope, workspace_access::StreamedWorkspaceReceiptKey,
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
}

impl SelectedFeaDraftAuthority {
    pub fn new(provider: Arc<dyn FsProvider>, identity: [u8; 32]) -> Result<Self, String> {
        if identity == [0; 32] {
            return Err("streamed source drafts require a selected authority identity".into());
        }
        Ok(Self { provider, identity })
    }

    pub(super) fn check_selected(&self) -> io::Result<()> {
        if !Arc::ptr_eq(&self.provider, &runmat_filesystem::current_provider()) {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "source draft provider is no longer selected",
            ));
        }
        Ok(())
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
        Ok(selection)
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

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SealedAttempt {
    started: StartedAttempt,
    key: StreamedWorkspaceReceiptKey,
}

fn attempt_path(root: &Path, id: FeaChangeSetId, phase: &str) -> PathBuf {
    root.join(DIRECTORY)
        .join(ATTEMPTS)
        .join(format!("{}-{phase}.json", uuid::Uuid::from_bytes(id.0)))
}

impl RunMatSession {
    /// Opt-in host path; the ordinary publisher remains on the legacy route.
    pub async fn publish_fea_changes_in_streamed_workspace(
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
        let started = StartedAttempt {
            id,
            selection,
            draft_digest: publication_digest(&stage.publication).map_err(display_error)?,
        };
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
        self.finish_streamed_fea_workspace_publication(&staged, &mut check)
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
    let started: Option<StartedAttempt> =
        read_attempt(provider, &attempt_path(root, stage.id, "started"), check).await?;
    let sealed: Option<SealedAttempt> =
        read_attempt(provider, &attempt_path(root, stage.id, "sealed"), check).await?;
    let sealed = match (started, sealed) {
        (None, None) => return Ok(None),
        (Some(start), None) if &start == expected => {
            return Err("the original streamed attempt has not sealed; it was not restaged".into());
        }
        (Some(start), Some(sealed)) if &start == expected && &sealed.started == expected => sealed,
        _ => {
            return Err(
                "source draft attempt belongs to a different selection or edit transcript".into(),
            )
        }
    };
    if sealed.key.wire_selection() != &expected.selection.wire {
        return Err(
            "sealed source draft receipt key belongs to a different workspace scope".into(),
        );
    }
    let outcome = sealed
        .key
        .lookup(provider, &stage.publication, check)
        .await
        .map_err(display_error)?
        .ok_or("the original streamed publication receipt is unresolved; it was not restaged")?;
    Ok(Some(publication(outcome)))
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

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;
