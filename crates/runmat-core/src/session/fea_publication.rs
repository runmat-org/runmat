//! A checked publication handle binds captured source, compiler facts and the
//! provider which arbitrates publication. It cannot be constructed from model
//! output or replaced with a check against live files after writing.
use super::{
    FeaCapturedDependency, FeaWorkspaceCapture, FeaWorkspaceCheckRequest, FeaWorkspaceCheckResult,
    RunMatSession,
};
use runmat_filesystem::{
    workspace::{
        streaming::{WorkspaceTransferCheckpoint, WorkspaceTransferScope},
        *,
    },
    workspace_access::{
        StreamedWorkspacePublication, StreamedWorkspaceReceiptKey, StreamedWorkspaceSnapshot,
        WorkspaceTransaction,
    },
    FsProvider,
};
use runmat_runtime::analysis::{FeaWorkspaceEdit, FeaWorkspaceFile, LogicalSourcePath};
use std::{
    future::Future,
    io,
    path::{Path, PathBuf},
    sync::Arc,
};

pub struct PreparedFeaWorkspacePublication {
    pub(super) provider: Arc<dyn FsProvider>,
    project_revision: Option<runmat_package::ProjectRevision>,
    pub(super) request: WorkspacePublicationRequest,
    check: FeaWorkspaceCheckResult,
    pub(super) original_sources: std::collections::BTreeMap<LogicalSourcePath, String>,
    pub(super) streamed_selection: Option<WorkspaceTransferScope>,
}

pub struct StagedFeaWorkspacePublication<'a> {
    checked: &'a PreparedFeaWorkspacePublication,
    streamed: StreamedWorkspacePublication,
}

impl StagedFeaWorkspacePublication<'_> {
    pub fn receipt_key(&self) -> &StreamedWorkspaceReceiptKey {
        self.streamed.receipt_key()
    }
}

enum CheckedSourceCapture {
    Local(WorkspaceSnapshot),
    Streamed(StreamedWorkspaceSnapshot),
}

/// The in-process journal with its existing checked-source semantics.
/// Unlike an artifact transaction, a checked draft requires an existing
/// workspace root. Remote providers must be selected through the draft port.
pub(super) struct LocalFeaWorkspace<'a>(&'a dyn FsProvider);

impl<'a> LocalFeaWorkspace<'a> {
    pub(super) fn select(provider: &'a dyn FsProvider) -> Result<Self, String> {
        if provider.supports_local_async_workspace() {
            Ok(Self(provider))
        } else {
            Err("checked source drafts require an in-process workspace or a selected streamed workspace with authenticated draft authority".into())
        }
    }

    async fn capture(&self, request: WorkspaceCaptureRequest) -> io::Result<WorkspaceSnapshot> {
        self.0.capture_workspace(request).await
    }

    async fn publish(
        &self,
        request: WorkspacePublicationRequest,
        budget: WorkspaceBudget,
    ) -> io::Result<WorkspacePublicationOutcome> {
        self.0.publish_workspace(request, budget).await
    }

    pub(super) async fn lookup(
        &self,
        request: &WorkspacePublicationRequest,
    ) -> io::Result<Option<WorkspacePublicationOutcome>> {
        self.0.lookup_workspace_publication(request).await
    }
}

impl From<StreamedWorkspaceSnapshot> for CheckedSourceCapture {
    fn from(snapshot: StreamedWorkspaceSnapshot) -> Self {
        Self::Streamed(snapshot)
    }
}

impl PreparedFeaWorkspacePublication {
    pub fn check(&self) -> &FeaWorkspaceCheckResult {
        &self.check
    }
    pub fn publication_id(&self) -> WorkspacePublicationId {
        self.request.id
    }
    pub fn base_revision(&self) -> WorkspaceRevision {
        self.request.expected_revision
    }
}

fn relative(path: &LogicalSourcePath) -> Result<PathBuf, String> {
    if path.is_root() {
        return Err("source edit path must name a workspace-relative file".into());
    }
    let path = Path::new(path.as_str());
    if !matches!(
        path.extension().and_then(|value| value.to_str()),
        Some("fea" | "module" | "m")
    ) {
        return Err("checked source publication accepts FEA, module and MATLAB sources".into());
    }
    Ok(path.to_path_buf())
}

impl RunMatSession {
    /// Prepare a checked plan on an in-process workspace. Authenticated
    /// streamed projects use the selected draft lifecycle and retained receipt.
    pub async fn prepare_fea_workspace_publication(
        &mut self,
        edits: Vec<FeaWorkspaceEdit>,
    ) -> Result<PreparedFeaWorkspacePublication, String> {
        self.prepare_fea_workspace_publication_at(edits, None)
            .await?
            .map_err(|_| "unexpected source publication conflict".into())
    }

    pub(super) async fn prepare_fea_workspace_publication_at(
        &mut self,
        edits: Vec<FeaWorkspaceEdit>,
        expected: Option<WorkspaceRevision>,
    ) -> Result<Result<PreparedFeaWorkspacePublication, WorkspaceRevision>, String> {
        self.prepare_fea_workspace_publication_with_capture(
            edits,
            expected,
            |provider, request, _| async move {
                let snapshot = LocalFeaWorkspace::select(provider.as_ref())?
                    .capture(request)
                    .await
                    .map_err(|error| error.to_string())?;
                Ok(Ok(CheckedSourceCapture::Local(snapshot)))
            },
        )
        .await
    }

    pub(super) async fn prepare_streamed_fea_workspace_publication_at(
        &mut self,
        edits: Vec<FeaWorkspaceEdit>,
        expected: Option<WorkspaceRevision>,
        checkpoint: WorkspaceTransferCheckpoint<'_>,
    ) -> Result<Result<PreparedFeaWorkspacePublication, WorkspaceRevision>, String> {
        self.prepare_fea_workspace_publication_with_capture(
            edits,
            expected,
            move |provider, request, expected| async move {
                WorkspaceTransaction::capture_streamed_snapshot(
                    &provider, request, expected, checkpoint,
                )
                .await
                .map(|capture| capture.map(Into::into))
                .map_err(|error| error.to_string())
            },
        )
        .await
    }

    async fn prepare_fea_workspace_publication_with_capture<F>(
        &mut self,
        edits: Vec<FeaWorkspaceEdit>,
        expected: Option<WorkspaceRevision>,
        capture: impl FnOnce(
            Arc<dyn FsProvider>,
            WorkspaceCaptureRequest,
            Option<WorkspaceRevision>,
        ) -> F,
    ) -> Result<Result<PreparedFeaWorkspacePublication, WorkspaceRevision>, String>
    where
        F: Future<Output = Result<Result<CheckedSourceCapture, WorkspaceRevision>, String>>,
    {
        if edits.is_empty() {
            return Err("a source publication must contain an edit".into());
        }
        let bytes = edits
            .iter()
            .try_fold(0usize, |total, edit| {
                total.checked_add(match edit {
                    FeaWorkspaceEdit::Write { bytes, .. } => bytes.len(),
                    _ => 0,
                })
            })
            .ok_or("source publication size overflow")?;
        if bytes > runmat_fea_source::MAX_FEA_SOURCE_BYTES {
            return Err("source publication exceeds 32 MiB".into());
        }
        // Validate mutation scope before capture or expensive compilation.
        let publication_edits = edits
            .iter()
            .map(|edit| match edit {
                FeaWorkspaceEdit::Write { path, bytes } => Ok(WorkspaceEdit::Write {
                    path: relative(path)?,
                    bytes: bytes.clone(),
                }),
                FeaWorkspaceEdit::Remove { path } => Ok(WorkspaceEdit::Remove {
                    path: relative(path)?,
                }),
                FeaWorkspaceEdit::Rename { from, to } => Ok(WorkspaceEdit::Rename {
                    from: relative(from)?,
                    to: relative(to)?,
                }),
            })
            .collect::<Result<Vec<_>, String>>()?;
        runmat_runtime::analysis::workspace_budget()?
            .check_edits(&publication_edits)
            .map_err(|error| error.to_string())?;
        let provider = runmat_filesystem::current_provider();
        let root = self.project_handoff.as_ref().map_or_else(
            || {
                provider
                    .current_dir_override()
                    .unwrap_or_else(|| PathBuf::from("/"))
            },
            |handoff| handoff.project.workspace_root.clone(),
        );
        let project_revision = self
            .project_handoff
            .as_ref()
            .map(|handoff| handoff.project.revision());
        let (capture, streamed_selection) = match capture(
            Arc::clone(&provider),
            WorkspaceCaptureRequest {
                root,
                excluded_subtrees: vec![
                    ".artifacts".into(),
                    ".git".into(),
                    "node_modules".into(),
                    "target".into(),
                ],
                max_files: runmat_fea_source::MAX_FEA_WORKSPACE_FILES as u32,
                max_bytes: runmat_fea_source::MAX_FEA_CAPTURE_BYTES as u64,
            },
            expected,
        )
        .await?
        {
            Ok(CheckedSourceCapture::Local(snapshot)) => (snapshot, None),
            Ok(CheckedSourceCapture::Streamed(capture)) => {
                (capture.snapshot, Some(capture.wire_selection))
            }
            Err(current) => return Ok(Err(current)),
        };
        // Detect stale proposals before applying a rename/remove or compiling
        // against a changed graph. The provider still arbitrates at publication.
        if expected.is_some_and(|revision| revision != capture.revision) {
            return Ok(Err(capture.revision));
        }
        let files = capture
            .files
            .into_iter()
            .map(|file| {
                let path = file
                    .path
                    .to_str()
                    .ok_or("captured source path is not UTF-8")?;
                Ok(FeaWorkspaceFile {
                    path: LogicalSourcePath::new(path.to_owned())
                        .map_err(|error| error.to_string())?,
                    version: file.version,
                    bytes: file.bytes,
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        // Retain only changed source originals for bounded review, from the exact
        // capture used by the compiler. Reading live files later would mislead review.
        let changed = edits
            .iter()
            .flat_map(|edit| match edit {
                FeaWorkspaceEdit::Write { path, .. } | FeaWorkspaceEdit::Remove { path } => {
                    vec![path]
                }
                FeaWorkspaceEdit::Rename { from, to } => vec![from, to],
            })
            .collect::<std::collections::BTreeSet<_>>();
        let original_sources = files
            .iter()
            .filter(|file| changed.contains(&file.path))
            .map(|file| {
                Ok((
                    file.path.clone(),
                    std::str::from_utf8(&file.bytes)
                        .map_err(|_| "FEA source review requires UTF-8 source")?
                        .to_owned(),
                ))
            })
            .collect::<Result<std::collections::BTreeMap<_, _>, String>>()?;
        let mut dependencies = Vec::new();
        if let Some(handoff) = &self.project_handoff {
            let mut budget = 0usize;
            for (source, path) in &handoff.project.access_paths {
                if source.package_instance == handoff.project.graph.root {
                    continue;
                }
                let metadata = provider
                    .metadata(path)
                    .await
                    .map_err(|error| error.to_string())?;
                if metadata.len() > (runmat_fea_source::MAX_FEA_SOURCE_BYTES - budget) as u64 {
                    return Err("captured dependencies exceed the source budget".into());
                }
                let bytes = provider
                    .read(path)
                    .await
                    .map_err(|error| error.to_string())?;
                budget = budget
                    .checked_add(bytes.len())
                    .ok_or("dependency capture size overflow")?;
                if budget > runmat_fea_source::MAX_FEA_SOURCE_BYTES {
                    return Err("captured dependencies exceed the source budget".into());
                }
                dependencies.push(FeaCapturedDependency {
                    source: source.clone(),
                    bytes,
                });
            }
        }
        let check = self
            .check_fea_workspace(FeaWorkspaceCheckRequest {
                snapshot: FeaWorkspaceCapture { files },
                edits,
                dependencies,
            })
            .await?;
        Ok(Ok(PreparedFeaWorkspacePublication {
            provider,
            project_revision,
            check,
            original_sources,
            streamed_selection,
            request: WorkspacePublicationRequest {
                id: WorkspacePublicationId::new(),
                root: capture.root,
                excluded_subtrees: capture.excluded_subtrees,
                expected_revision: capture.revision,
                edits: publication_edits,
            },
        }))
    }

    pub async fn publish_fea_workspace(
        &self,
        prepared: &PreparedFeaWorkspacePublication,
    ) -> Result<WorkspacePublicationOutcome, String> {
        self.validate_prepared_fea_workspace(prepared)?;
        if prepared.streamed_selection.is_some() {
            return Err(
                "streamed checked source publication requires a retained receipt key".into(),
            );
        }
        LocalFeaWorkspace::select(prepared.provider.as_ref())?
            .publish(
                prepared.request.clone(),
                runmat_runtime::analysis::workspace_budget()?,
            )
            .await
            .map_err(|error| error.to_string())
    }

    /// Seal the original checked edits on the streamed authority without a
    /// visible commit. The durable draft owner must retain its exact receipt
    /// key before calling finish. In-process drafts use a separate local journal.
    pub async fn stage_streamed_fea_workspace_publication<'a>(
        &self,
        prepared: &'a PreparedFeaWorkspacePublication,
        checkpoint: WorkspaceTransferCheckpoint<'_>,
    ) -> Result<StagedFeaWorkspacePublication<'a>, String> {
        self.validate_prepared_fea_workspace(prepared)?;
        let selection = prepared
            .streamed_selection
            .as_ref()
            .ok_or("checked source plan did not capture a streamed workspace")?;
        let streamed = WorkspaceTransaction::stage_streamed_edits(
            &prepared.provider,
            &prepared.request,
            selection,
            runmat_runtime::analysis::workspace_budget()?,
            &mut || {
                checkpoint()?;
                self.validate_prepared_fea_authority(prepared)
                    .map_err(io::Error::other)
            },
        )
        .await
        .map_err(|error| error.to_string())?;
        Ok(StagedFeaWorkspacePublication {
            checked: prepared,
            streamed,
        })
    }

    /// Finish a staged checked plan after its receipt key is durable.
    pub async fn finish_streamed_fea_workspace_publication(
        &self,
        staged: &StagedFeaWorkspacePublication<'_>,
        checkpoint: WorkspaceTransferCheckpoint<'_>,
        recovery_authority: WorkspaceTransferCheckpoint<'_>,
    ) -> Result<WorkspacePublicationOutcome, String> {
        self.validate_prepared_fea_workspace(staged.checked)?;
        staged
            .streamed
            .finish_with_recovery_authority(
                &mut || {
                    checkpoint()?;
                    self.validate_prepared_fea_authority(staged.checked)
                        .map_err(io::Error::other)
                },
                &mut || {
                    recovery_authority()?;
                    self.validate_prepared_fea_authority(staged.checked)
                        .map_err(io::Error::other)
                },
            )
            .await
            .map_err(|error| {
                if unverified_commit(&error).is_some() {
                    "workspace finalization was not verified; recover the exact retained draft receipt".to_owned()
                } else {
                    error.to_string()
                }
            })
    }

    fn validate_prepared_fea_workspace(
        &self,
        prepared: &PreparedFeaWorkspacePublication,
    ) -> Result<(), String> {
        if !prepared.check.publication_valid {
            return Err("source candidate did not pass checking; nothing was published".into());
        }
        if prepared.check.environment != crate::program_environment(self.compat_mode()) {
            return Err("the compiler environment changed after checking".into());
        }
        self.validate_prepared_fea_authority(prepared)
    }

    fn validate_prepared_fea_authority(
        &self,
        prepared: &PreparedFeaWorkspacePublication,
    ) -> Result<(), String> {
        if !Arc::ptr_eq(&prepared.provider, &runmat_filesystem::current_provider())
            || prepared.project_revision
                != self
                    .project_handoff
                    .as_ref()
                    .map(|handoff| handoff.project.revision())
        {
            return Err("the admitted project or provider changed after checking".into());
        }
        Ok(())
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use futures::executor::block_on;
    use runmat_filesystem::MemoryFsProvider;

    #[test]
    fn checked_streamed_capture_cannot_reach_legacy_publication() {
        let _lock = runmat_filesystem::provider_override_lock();
        let provider = Arc::new(MemoryFsProvider::with_current_dir("/project"));
        provider
            .write_project_path("/project/model.fea", b"model original {}\n")
            .unwrap();
        runmat_filesystem::with_provider_override(provider.clone(), || {
            let mut session = RunMatSession::with_options(false, false).unwrap();
            let path = LogicalSourcePath::new("model.fea").unwrap();
            let prepared = block_on(session.prepare_fea_workspace_publication_with_capture(
                vec![FeaWorkspaceEdit::Write {
                    path: path.clone(),
                    bytes: b"model updated {}\n".to_vec(),
                }],
                None,
                |provider, request, _| async move {
                    // The filesystem's streamed witness proves capture. Here
                    // exercise Core's compiler and transport fence with the
                    // same bounded snapshot interface, without an HTTP host.
                    let snapshot = provider.capture_workspace(request).await.unwrap();
                    Ok(Ok(StreamedWorkspaceSnapshot {
                        snapshot,
                        wire_selection: WorkspaceTransferScope {
                            root: "/mounted/project".into(),
                            excluded_subtrees: vec![
                                ".artifacts".into(),
                                ".git".into(),
                                "node_modules".into(),
                                "target".into(),
                            ],
                        },
                    }
                    .into()))
                },
            ))
            .unwrap()
            .unwrap_or_else(|_| panic!("prepare from streamed capture"));
            assert!(prepared.check().publication_valid);
            assert_eq!(prepared.request.root, Path::new("/project"));
            assert_eq!(prepared.original_sources[&path], "model original {}\n");
            assert!(block_on(session.publish_fea_workspace(&prepared))
                .unwrap_err()
                .contains("requires a retained receipt key"));
            assert!(block_on(
                session.stage_streamed_fea_workspace_publication(&prepared, &mut || Ok(()))
            )
            .err()
            .expect("memory test host cannot stage a streamed plan")
            .contains("no scoped workspace streaming authority"));
            assert_eq!(
                provider.read_project_path("/project/model.fea").unwrap(),
                b"model original {}\n"
            );
        });
    }
}
