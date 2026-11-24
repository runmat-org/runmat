use super::*;
use async_trait::async_trait;
use futures::executor::block_on;
use runmat_fea_source::FeaSourceChange;
use runmat_filesystem::{workspace::streaming::*, CapturedIo, FileHandle, SandboxFsProvider};
use runmat_runtime::analysis::LogicalSourcePath;
use std::sync::Mutex;

const BASE: WorkspaceRevision = WorkspaceRevision([13; 32]);

#[derive(Default)]
struct Observed {
    draft: Option<FeaChangeSetId>,
    manifests: usize,
    uploads: usize,
    finish: Option<WorkspacePublicationFinish>,
    lookups: usize,
    published: Option<WorkspacePublicationOutcome>,
    attempt: Option<WorkspacePublicationAttempt>,
    aborted: bool,
}

struct WorkspaceHost {
    root: PathBuf,
    interrupt_upload: bool,
    revoke_at_finish: bool,
    original_selection: CancellationSource,
    observed: Mutex<Observed>,
}

#[async_trait(?Send)]
impl CapturedIo for WorkspaceHost {
    fn open_workspace_transfer(
        &self,
        logical: WorkspaceTransferScope,
        wire: WorkspaceTransferScope,
        writable: bool,
    ) -> io::Result<Option<WorkspaceTransferAccess<'_>>> {
        assert_eq!(logical.root, "/");
        assert!(matches!(wire.root.as_str(), "/design" | "/other"));
        WorkspaceTransferAccess::new(self, logical, wire, writable).map(Some)
    }

    async fn capture_workspace(&self, _: WorkspaceCaptureRequest) -> io::Result<WorkspaceSnapshot> {
        panic!("checked drafts must not call remote inline capture")
    }

    async fn lookup_workspace_publication(
        &self,
        _: &WorkspacePublicationRequest,
    ) -> io::Result<Option<WorkspacePublicationOutcome>> {
        panic!("checked drafts must not call remote inline receipt lookup")
    }

    async fn publish_workspace(
        &self,
        _: WorkspacePublicationRequest,
        _: runmat_filesystem::workspace::WorkspaceBudget,
    ) -> io::Result<WorkspacePublicationOutcome> {
        panic!("checked drafts must not call remote inline publication")
    }

    async fn read_version(&self, _: &Path, _: &str, _: u64, _: &str) -> io::Result<Vec<u8>> {
        panic!("streamed draft must not substitute ordinary version reads")
    }

    async fn publish_output(&self, _: &Path, _: &[u8], _: Option<&str>) -> io::Result<String> {
        panic!("the draft must not publish the individual edited file")
    }

    async fn remove_output(&self, _: &Path, _: &str) -> io::Result<()> {
        panic!("the draft must not delete individual files")
    }
}

#[async_trait(?Send)]
impl WorkspaceTransfer for WorkspaceHost {
    async fn publication_attempt(
        &self,
        action: WorkspacePublicationAttemptAction,
        request: &WorkspacePublicationAttempt,
        _: WorkspaceTransferCheckpoint<'_>,
    ) -> io::Result<WorkspacePublicationAttemptStatus> {
        use WorkspacePublicationAttemptStatus::{Aborted, Indeterminate, Open};
        let mut observed = self.observed.lock().unwrap();
        let draft = observed.draft.unwrap();
        let marker = std::fs::read(attempt_path(&self.root, draft, "started"))?;
        let StartRecord::Publishing(started) =
            serde_json::from_slice(&marker).map_err(io::Error::other)?
        else {
            panic!("the attempt must be recorded before calling the authority");
        };
        assert_eq!(started.draft_digest, request.draft_digest.0);
        assert_eq!(started.selection.identity, request.authority);
        assert_eq!(started.selection.wire, request.start.selection);
        assert_eq!(request.start.expected_revision, BASE);
        match action {
            WorkspacePublicationAttemptAction::Bind => {
                assert!(
                    observed.attempt.replace(request.clone()).is_none(),
                    "must not bind or restage again"
                );
                Ok(Open)
            }
            WorkspacePublicationAttemptAction::Status => {
                assert_eq!(observed.attempt.as_ref(), Some(request));
                Ok(if observed.aborted {
                    Aborted
                } else if observed.finish.is_some() {
                    Indeterminate
                } else {
                    Open
                })
            }
            WorkspacePublicationAttemptAction::Abort => {
                assert_eq!(observed.attempt.as_ref(), Some(request));
                if observed.finish.is_some() {
                    return Ok(Indeterminate);
                }
                if observed.aborted {
                    return Ok(Aborted);
                }
                observed.aborted = true;
                Err(io::Error::new(
                    io::ErrorKind::ConnectionReset,
                    "fixture lost the abort reply",
                ))
            }
        }
    }

    async fn manifest(
        &self,
        request: &WorkspaceManifestRequest,
        _: WorkspaceTransferCheckpoint<'_>,
    ) -> io::Result<WorkspaceManifestOutcome> {
        assert_eq!(request.selection.root, "/design");
        assert!(request.cursor.is_none());
        self.observed.lock().unwrap().manifests += 1;
        Ok(WorkspaceManifestOutcome::Page {
            page: WorkspaceManifestPage {
                revision: BASE,
                entries: Vec::new(),
                next: None,
            },
        })
    }

    async fn read_file(
        &self,
        _: &WorkspaceContentReadRequest,
        _: WorkspaceContentIdentity,
        _: &mut dyn FileHandle,
        _: WorkspaceTransferCheckpoint<'_>,
    ) -> io::Result<()> {
        panic!("the original scope has no files")
    }

    async fn stage_file(
        &self,
        expected: WorkspaceContentIdentity,
        source: &mut dyn FileHandle,
        _: WorkspaceTransferCheckpoint<'_>,
    ) -> io::Result<StagedWorkspaceContent> {
        let mut observed = self.observed.lock().unwrap();
        let draft = observed.draft.unwrap();
        assert!(attempt_path(&self.root, draft, "started").is_file());
        assert!(!attempt_path(&self.root, draft, "sealed").exists());
        observed.uploads += 1;
        if self.interrupt_upload {
            return Err(io::Error::new(
                io::ErrorKind::Interrupted,
                "fixture stopped before sealing",
            ));
        }
        let mut bytes = Vec::new();
        io::Read::read_to_end(source, &mut bytes)?;
        assert_eq!(bytes, b"model edited {}\n");
        assert_eq!(expected.size, bytes.len() as u64);
        Ok(StagedWorkspaceContent {
            stage_id: "fixture-stage".into(),
            content: expected,
        })
    }

    async fn start_publication(
        &self,
        request: &WorkspacePublicationStart,
        _: WorkspaceTransferCheckpoint<'_>,
    ) -> io::Result<WorkspacePublicationAppendAck> {
        assert_eq!(request.id.0, self.observed.lock().unwrap().draft.unwrap().0);
        assert_eq!(request.expected_revision, BASE);
        assert_eq!(request.selection.root, "/design");
        Ok(WorkspacePublicationAppendAck { next: 0 })
    }

    async fn append_publication(
        &self,
        request: &WorkspacePublicationAppend,
        _: WorkspaceTransferCheckpoint<'_>,
    ) -> io::Result<WorkspacePublicationAppendAck> {
        assert_eq!(request.start, 0);
        assert!(
            matches!(&request.edits[..], [StagedWorkspaceEdit::Write { path, upload }]
            if path == "new.fea" && upload.stage_id == "fixture-stage")
        );
        request.validate().map_err(io::Error::other)
    }

    async fn finish_publication(
        &self,
        request: &WorkspacePublicationFinish,
        _: WorkspaceTransferCheckpoint<'_>,
    ) -> io::Result<WorkspacePublicationOutcome> {
        let mut observed = self.observed.lock().unwrap();
        let draft = observed.draft.unwrap();
        let record: SealedAttempt =
            serde_json::from_slice(&std::fs::read(attempt_path(&self.root, draft, "sealed"))?)
                .map_err(io::Error::other)?;
        assert_eq!(record.started.id, draft);
        assert_eq!(record.key.finish_request(), request);
        assert!(
            observed.finish.replace(*request).is_none(),
            "must never send a second finish"
        );
        observed.published = Some(WorkspacePublicationOutcome::Published {
            receipt: WorkspacePublicationReceipt {
                id: request.id,
                revision: WorkspaceRevision([14; 32]),
            },
        });
        if self.revoke_at_finish {
            self.original_selection.cancel(CancellationReason::Shutdown);
        }
        Err(io::Error::new(
            io::ErrorKind::ConnectionReset,
            "fixture lost the finish reply",
        ))
    }

    async fn lookup_publication(
        &self,
        request: &WorkspacePublicationFinish,
        _: WorkspaceTransferCheckpoint<'_>,
    ) -> io::Result<Option<WorkspacePublicationOutcome>> {
        let mut observed = self.observed.lock().unwrap();
        if let Some(finish) = observed.finish.as_ref() {
            assert_eq!(finish, request);
        } else {
            let draft = observed.draft.unwrap();
            let bytes = std::fs::read(attempt_path(&self.root, draft, "sealed"))?;
            let record: SealedAttempt = serde_json::from_slice(&bytes).map_err(io::Error::other)?;
            assert_eq!(record.key.finish_request(), request);
        }
        observed.lookups += 1;
        // The original caller cannot determine the result, even after an
        // immediate exact lookup. The subsequent process observes the receipt.
        Ok(if observed.lookups == 1 && !self.revoke_at_finish {
            None
        } else {
            observed.published.clone()
        })
    }
}

#[test]
fn streamed_draft_keeps_the_exact_receipt_across_restart_and_does_not_restage() {
    let _lock = runmat_filesystem::provider_override_lock();
    let review_request = |id| FeaChangeSetReviewRequest {
        id,
        change_index: 0,
        before_offset: 0,
        after_offset: 0,
    };
    for (interrupt_upload, interrupt_after_seal, revoke_at_finish) in [
        (true, false, false),
        (false, true, false),
        (false, false, false),
        (false, false, true),
    ] {
        let directory = tempfile::tempdir().unwrap();
        let host = Arc::new(WorkspaceHost {
            root: directory.path().to_owned(),
            interrupt_upload,
            revoke_at_finish,
            original_selection: CancellationSource::new(),
            observed: Mutex::default(),
        });
        let mount = |prefix: &str| -> Arc<dyn FsProvider> {
            Arc::new(
                SandboxFsProvider::new(directory.path().to_owned())
                    .unwrap()
                    .with_captured_io(host.clone())
                    .with_workspace_transfer_prefix(prefix.into())
                    .unwrap(),
            )
        };
        let provider = || mount("/design");
        let selected = provider();
        let id = runmat_filesystem::with_provider_override(selected.clone(), || {
            let mut session = RunMatSession::with_options(false, false).unwrap();
            let proposal = || FeaChangeSetRequest {
                base: None,
                changes: vec![FeaSourceChange::Write {
                    path: LogicalSourcePath::new("new.fea").unwrap(),
                    source: "model edited {}\n".into(),
                }],
            };
            assert!(block_on(session.stage_fea_changes(proposal()))
                .unwrap_err()
                .contains("selected streamed workspace"));
            assert!(host.observed.lock().unwrap().manifests == 0);
            let authority =
                SelectedFeaDraftAuthority::new(selected, [1; 32], host.original_selection.token())
                    .unwrap();
            session
                .install_selected_fea_draft_authority(authority)
                .unwrap();
            if !interrupt_upload && !interrupt_after_seal && !revoke_at_finish {
                let discarded = block_on(session.stage_fea_changes(proposal())).unwrap();
                let (_, _, stale_draft) =
                    block_on(session.load_admitted_change_set(discarded.id, &mut || Ok(())))
                        .unwrap();
                let expected =
                    StartedAttempt::from_stage(&stale_draft, stale_draft.streamed.clone().unwrap())
                        .unwrap();
                block_on(session.discard_fea_changes(discarded.id)).unwrap();
                let (provider, root, _) = session.change_set_scope();
                assert!(!path(directory.path(), discarded.id).exists());
                // A concurrent publisher holding the original proposal cannot
                // acquire its start slot even after the proposal file is removed.
                assert!(!block_on(create_attempt(
                    &provider,
                    &attempt_path(&root, discarded.id, "started"),
                    &expected,
                    &mut || Ok(()),
                ))
                .unwrap());
                assert!(block_on(recover_attempt(
                    &provider,
                    &root,
                    &stale_draft,
                    &expected,
                    &mut || Ok(()),
                ))
                .unwrap_err()
                .contains("discarded before publication"));
            }
            let draft = block_on(session.stage_fea_changes(proposal())).unwrap();
            assert!(draft.publication_valid);
            let inspected = block_on(session.inspect_fea_changes(draft.id)).unwrap();
            assert_eq!(inspected.id, draft.id);
            assert!(inspected.publication_valid);
            assert!(!attempt_path(directory.path(), draft.id, "started").exists());
            let manifests = host.observed.lock().unwrap().manifests;
            std::fs::write(directory.path().join("new.fea"), b"model live {}\n").unwrap();
            let review = block_on(session.review_fea_changes(review_request(draft.id))).unwrap();
            assert!(review.before.is_none());
            assert_eq!(review.after.unwrap().text, "model edited {}\n");
            assert_eq!(host.observed.lock().unwrap().manifests, manifests);
            host.observed.lock().unwrap().draft = Some(draft.id);
            let sealed = attempt_path(directory.path(), draft.id, "sealed");
            let selected = session.selected_fea_draft_authority.clone().unwrap();
            let outcome = if interrupt_after_seal {
                block_on(session.publish_fea_changes_in_streamed_workspace(
                    draft.id,
                    &selected,
                    &mut || {
                        if sealed.is_file() {
                            Err(io::Error::new(
                                io::ErrorKind::Interrupted,
                                "fixture stopped after sealing",
                            ))
                        } else {
                            Ok(())
                        }
                    },
                ))
            } else {
                block_on(session.publish_fea_changes(draft.id))
            };
            let error = outcome.unwrap_err();
            assert!(error.contains(if interrupt_upload {
                "before sealing"
            } else if interrupt_after_seal {
                "after sealing"
            } else {
                "finalization was not verified"
            }));
            draft.id
        });

        let restarted = provider();
        runmat_filesystem::with_provider_override(restarted.clone(), || {
            let mut session = RunMatSession::with_options(false, false).unwrap();
            assert!(block_on(session.publish_fea_changes(id))
                .unwrap_err()
                .contains("selected streamed workspace"));
            assert!(block_on(session.inspect_fea_changes(id))
                .unwrap_err()
                .contains("selected streamed workspace"));
            assert!(block_on(session.review_fea_changes(review_request(id)))
                .unwrap_err()
                .contains("selected streamed workspace"));
            assert!(block_on(session.discard_fea_changes(id))
                .unwrap_err()
                .contains("selected streamed workspace"));
            let fresh = CancellationSource::new();
            let other =
                SelectedFeaDraftAuthority::new(restarted.clone(), [2; 32], fresh.token()).unwrap();
            session.install_selected_fea_draft_authority(other).unwrap();
            assert!(block_on(session.publish_fea_changes(id))
                .unwrap_err()
                .contains("different streamed workspace authority"));
            assert!(block_on(session.inspect_fea_changes(id))
                .unwrap_err()
                .contains("different streamed workspace authority"));
            assert!(block_on(session.review_fea_changes(review_request(id)))
                .unwrap_err()
                .contains("different streamed workspace authority"));
            assert!(block_on(session.discard_fea_changes(id))
                .unwrap_err()
                .contains("different streamed workspace authority"));
            session.revoke_selected_fea_draft_authority();
            assert!(block_on(session.publish_fea_changes(id))
                .unwrap_err()
                .contains("no longer selected"));
            let authority =
                SelectedFeaDraftAuthority::new(restarted, [1; 32], fresh.token()).unwrap();
            session
                .install_selected_fea_draft_authority(authority)
                .unwrap();
            runmat_filesystem::with_provider_override(provider(), || {
                assert!(block_on(session.publish_fea_changes(id))
                    .unwrap_err()
                    .contains("no longer selected"));
            });
            let recovered = block_on(session.publish_fea_changes(id));
            if interrupt_upload {
                assert!(recovered.unwrap_err().contains("has not sealed"));
                assert!(block_on(session.discard_fea_changes(id))
                    .unwrap_err()
                    .contains("lost the abort reply"));
                assert!(
                    path(directory.path(), id).exists(),
                    "an unknown abort outcome must preserve the draft"
                );
                assert!(block_on(session.publish_fea_changes(id))
                    .unwrap_err()
                    .contains("was aborted"));
            } else if interrupt_after_seal {
                assert!(recovered.unwrap_err().contains("receipt is unresolved"));
                assert!(block_on(session.discard_fea_changes(id))
                    .unwrap_err()
                    .contains("receipt is unresolved"));
            } else {
                assert!(matches!(recovered.unwrap(),
                    FeaChangeSetPublication::Published { id: original, .. } if original == id));
                block_on(session.discard_fea_changes(id)).unwrap();
            }
            assert_eq!(
                path(directory.path(), id).exists(),
                interrupt_upload || interrupt_after_seal
            );
            assert!(attempt_path(directory.path(), id, "started").is_file());
            assert_eq!(
                attempt_path(directory.path(), id, "sealed").is_file(),
                !interrupt_upload
            );
        });
        if interrupt_upload {
            let wrong_mount = mount("/other");
            runmat_filesystem::with_provider_override(wrong_mount.clone(), || {
                let mut session = RunMatSession::with_options(false, false).unwrap();
                let generation = CancellationSource::new();
                let authority =
                    SelectedFeaDraftAuthority::new(wrong_mount, [1; 32], generation.token())
                        .unwrap();
                session
                    .install_selected_fea_draft_authority(authority)
                    .unwrap();
                assert!(block_on(session.review_fea_changes(review_request(id)))
                    .unwrap_err()
                    .contains("original workspace mount changed"));
                assert!(block_on(session.discard_fea_changes(id))
                    .unwrap_err()
                    .contains("original workspace mount changed"));
            });
            let original = provider();
            runmat_filesystem::with_provider_override(original.clone(), || {
                let mut session = RunMatSession::with_options(false, false).unwrap();
                let generation = CancellationSource::new();
                session
                    .install_selected_fea_draft_authority(
                        SelectedFeaDraftAuthority::new(original, [1; 32], generation.token())
                            .unwrap(),
                    )
                    .unwrap();
                block_on(session.discard_fea_changes(id)).unwrap();
                assert!(!path(directory.path(), id).exists());
                assert!(attempt_path(directory.path(), id, "started").exists());
            });
        }
        let facts = host.observed.lock().unwrap();
        assert_eq!(facts.uploads, 1);
        assert_eq!(
            facts.finish.is_some(),
            !interrupt_upload && !interrupt_after_seal
        );
        assert_eq!(
            facts.lookups,
            if interrupt_upload {
                0
            } else if interrupt_after_seal || revoke_at_finish {
                2
            } else {
                3
            }
        );
    }
}
