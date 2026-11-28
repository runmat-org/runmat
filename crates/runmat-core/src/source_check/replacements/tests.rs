use super::*;
use runmat_filesystem::{MemoryFsProvider, SelectedFsProvider};
use runmat_runtime::context::AnalyzerReplacement;
use std::{ops::Range, sync::Arc};

#[test]
fn source_edits_check_original_bytes_and_commit_as_one_file() {
    crate::source_check::admit_test_run_memory();
    let path = PathBuf::from("/study/values.m");
    let original = "x = 'é', y = 2\n";
    let memory = MemoryFsProvider::new();
    memory
        .write_project_path(&path, original.as_bytes())
        .unwrap();
    let sibling = Path::new("/study/untouched.m");
    memory.write_project_path(sibling, b"z = 3;\n").unwrap();
    let provider: Arc<dyn FsProvider> =
        Arc::new(SelectedFsProvider::new(Arc::new(memory.clone()), true, true).unwrap());
    assert_eq!(
        provider
            .workspace_access(Path::new("/study"), true, 1 << 30)
            .err()
            .expect("ordinary memory does not expose private scratch access")
            .kind(),
        io::ErrorKind::Unsupported
    );
    assert!(provider.local_workspace_authority().is_some());
    let comma = original.find(',').unwrap();
    let end = original.find('\n').unwrap();
    let start_of_utf8 = original.find('é').unwrap();
    let request = |ranges: Vec<Range<usize>>| AnalyzerSourceEdits {
        path: path.clone(),
        source_revision: Digest::sha256(original),
        edits: ranges
            .into_iter()
            .map(|range| AnalyzerReplacement {
                range,
                text: ";".into(),
            })
            .collect(),
    };
    futures::executor::block_on(async {
        let overlap = request(vec![comma..comma + 1, comma..comma]);
        // One empty edit range inside a UTF-8 character.
        #[allow(clippy::single_range_in_vec_init)]
        let mid_character = request(vec![start_of_utf8 + 1..start_of_utf8 + 1]);
        for invalid in [overlap, mid_character] {
            let error = apply_on(&provider, path.clone(), invalid, || Ok(()), || Ok(()))
                .await
                .unwrap_err();
            assert_eq!(
                error.identifier(),
                Some("RunMat:CodeAnalyzer:InvalidReplacement")
            );
            assert_eq!(
                memory.read_project_path(&path).unwrap(),
                original.as_bytes()
            );
        }
        let edits = || request(vec![end..end, comma..comma + 1]);
        apply_on(&provider, path.clone(), edits(), || Ok(()), || Ok(()))
            .await
            .unwrap();
        assert_eq!(
            memory.read_project_path(&path).unwrap(),
            "x = 'é'; y = 2;\n".as_bytes()
        );
        memory.write_project_path(&path, b"x = 'later';\n").unwrap();
        let error = apply_on(&provider, path.clone(), edits(), || Ok(()), || Ok(()))
            .await
            .unwrap_err();
        assert_eq!(error.identifier(), Some("RunMat:CodeAnalyzer:StaleSource"));
        assert_eq!(memory.read_project_path(&path).unwrap(), b"x = 'later';\n");
        assert_eq!(memory.read_project_path(sibling).unwrap(), b"z = 3;\n");
    });
}

#[test]
fn selected_local_source_fix_recovers_only_its_exact_receipt() {
    crate::source_check::admit_test_run_memory();
    use runmat_filesystem::workspace::WorkspacePublicationReceipt;
    use runmat_filesystem::{DirEntry, FileHandle, FsMetadata, FsPathNamespace, OpenFlags};
    use std::sync::Mutex;

    struct LocalHost {
        base: MemoryFsProvider,
        original: Mutex<Option<WorkspacePublicationRequest>>,
        exact_lookup: bool,
        allow_analysis_reads: bool,
    }

    fn unrelated_receipt() -> WorkspacePublicationOutcome {
        WorkspacePublicationOutcome::Published {
            receipt: WorkspacePublicationReceipt {
                id: WorkspacePublicationId::new(),
                revision: WorkspaceRevision([0; 32]),
            },
        }
    }

    #[async_trait::async_trait(?Send)]
    impl FsProvider for LocalHost {
        fn supports_local_async_workspace(&self) -> bool {
            true
        }
        fn path_namespace(&self) -> FsPathNamespace {
            self.base.path_namespace()
        }
        fn current_dir_override(&self) -> Option<PathBuf> {
            self.base.current_dir_override()
        }
        async fn capture_workspace(
            &self,
            request: WorkspaceCaptureRequest,
        ) -> io::Result<WorkspaceSnapshot> {
            self.base.capture_workspace(request).await
        }
        async fn publish_workspace(
            &self,
            request: WorkspacePublicationRequest,
            budget: runmat_filesystem::workspace::WorkspaceBudget,
        ) -> io::Result<WorkspacePublicationOutcome> {
            assert!(self
                .original
                .lock()
                .unwrap()
                .replace(request.clone())
                .is_none());
            self.base.publish_workspace(request, budget).await?;
            Ok(unrelated_receipt())
        }
        async fn lookup_workspace_publication(
            &self,
            request: &WorkspacePublicationRequest,
        ) -> io::Result<Option<WorkspacePublicationOutcome>> {
            assert_eq!(self.original.lock().unwrap().as_ref(), Some(request));
            if self.exact_lookup {
                self.base.lookup_workspace_publication(request).await
            } else {
                Ok(Some(unrelated_receipt()))
            }
        }
        fn open(&self, path: &Path, flags: &OpenFlags) -> io::Result<Box<dyn FileHandle>> {
            assert!(self.allow_analysis_reads, "source fixes do not open a file");
            assert!(
                !(flags.write
                    || flags.append
                    || flags.truncate
                    || flags.create
                    || flags.create_new),
                "host only permits reading analyzed sources"
            );
            self.base.open(path, flags)
        }
        async fn read(&self, path: &Path) -> io::Result<Vec<u8>> {
            assert!(
                self.allow_analysis_reads,
                "source fixes use the captured inventory"
            );
            self.base.read(path).await
        }
        async fn write(&self, _: &Path, _: &[u8]) -> io::Result<()> {
            unreachable!("source fixes do not write directly")
        }
        async fn remove_file(&self, _: &Path) -> io::Result<()> {
            unreachable!()
        }
        async fn metadata(&self, path: &Path) -> io::Result<FsMetadata> {
            self.base.metadata(path).await
        }
        async fn symlink_metadata(&self, path: &Path) -> io::Result<FsMetadata> {
            assert!(self.allow_analysis_reads);
            self.base.symlink_metadata(path).await
        }
        async fn read_dir(&self, path: &Path) -> io::Result<Vec<DirEntry>> {
            assert!(self.allow_analysis_reads);
            self.base.read_dir(path).await
        }
        async fn canonicalize(&self, path: &Path) -> io::Result<PathBuf> {
            assert!(self.allow_analysis_reads);
            self.base.canonicalize(path).await
        }
        async fn create_dir(&self, _: &Path) -> io::Result<()> {
            unreachable!()
        }
        async fn create_dir_all(&self, _: &Path) -> io::Result<()> {
            unreachable!()
        }
        async fn remove_dir(&self, _: &Path) -> io::Result<()> {
            unreachable!()
        }
        async fn remove_dir_all(&self, _: &Path) -> io::Result<()> {
            unreachable!()
        }
        async fn rename(&self, _: &Path, _: &Path) -> io::Result<()> {
            unreachable!()
        }
        async fn set_readonly(&self, _: &Path, _: bool) -> io::Result<()> {
            unreachable!()
        }
    }

    for exact_lookup in [true, false] {
        let path = PathBuf::from("/study/values.m");
        let base = MemoryFsProvider::new();
        base.write_project_path(&path, b"x = 1\n").unwrap();
        let host: Arc<dyn FsProvider> = Arc::new(LocalHost {
            base: base.clone(),
            original: Mutex::new(None),
            exact_lookup,
            allow_analysis_reads: false,
        });
        let request = AnalyzerSourceEdits {
            path: path.clone(),
            source_revision: Digest::sha256(b"x = 1\n"),
            edits: vec![AnalyzerReplacement {
                range: 5..5,
                text: ";".into(),
            }],
        };
        let result = futures::executor::block_on(apply_on(
            &host,
            path.clone(),
            request,
            || Ok(()),
            || Ok(()),
        ));
        if exact_lookup {
            result.expect("recover the exact same request after an invalid reply");
        } else {
            assert_eq!(
                result.unwrap_err().identifier(),
                Some("RunMat:CodeAnalyzer:FixPublicationUnconfirmed")
            );
        }
        assert_eq!(base.read_project_path(&path).unwrap(), b"x = 1;\n");
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        let _serial = runmat_filesystem::provider_override_lock();
        let base = MemoryFsProvider::with_current_dir("/study");
        let path = Path::new("/study/values.m");
        base.write_project_path(path, b"x = 1\n").unwrap();
        let host = Arc::new(LocalHost {
            base: base.clone(),
            original: Mutex::new(None),
            exact_lookup: false,
            allow_analysis_reads: true,
        });
        let _selected = runmat_filesystem::replace_provider(host.clone());
        let mut session =
            crate::RunMatSession::with_frozen_environment(false, false, Vec::new()).unwrap();
        let result = crate::execute_text_request_for_testing(
            &mut session,
            concat!(
                "report = codeIssues('/study/values.m', CodeAnalyzerConfiguration='factory');\n",
                "[updated, outcomes] = fix(report, 'NOPTS');",
            ),
        )
        .unwrap();
        let error = result.error.as_ref().expect("never return a stale report");
        assert_eq!(
            error.identifier.as_deref(),
            Some("RunMat:CodeAnalyzer:FixPublicationUnconfirmed")
        );
        assert!(error.message.contains("Run codeIssues again"));
        assert!(host.original.lock().unwrap().is_some());
        assert_eq!(base.read_project_path(path).unwrap(), b"x = 1;\n");
    }
}

/// A native workspace keeps its publication journal out of every capture; a
/// fix to a file outside it publishes.
#[cfg(not(target_arch = "wasm32"))]
#[test]
fn native_source_fix_publishes_beside_the_workspace_journal() {
    crate::source_check::admit_test_run_memory();
    let temp = tempfile::tempdir().unwrap();
    let live = temp.path().join("values.m");
    std::fs::write(&live, b"x = 1\n").unwrap();
    let provider: Arc<dyn FsProvider> =
        Arc::new(runmat_filesystem::SandboxFsProvider::new(temp.path().to_owned()).unwrap());
    let path = PathBuf::from("/values.m");
    let request = AnalyzerSourceEdits {
        path: path.clone(),
        source_revision: Digest::sha256(b"x = 1\n"),
        edits: vec![AnalyzerReplacement {
            range: 5..5,
            text: ";".into(),
        }],
    };
    futures::executor::block_on(apply_on(&provider, path, request, || Ok(()), || Ok(())))
        .expect("the fix publishes");
    assert_eq!(std::fs::read(live).unwrap(), b"x = 1;\n");
}

#[cfg(not(target_arch = "wasm32"))]
mod streamed {
    use super::*;
    use async_trait::async_trait;
    use runmat_filesystem::{
        workspace::{streaming::*, WorkspacePublicationReceipt},
        CapturedIo, FileHandle, SandboxFsProvider,
    };
    use std::sync::Mutex;

    const BASE: WorkspaceRevision = WorkspaceRevision([7; 32]);
    const SAVED: &[u8] = "x = 'é', y = 2\n".as_bytes();
    const EDITED: &[u8] = "x = 'é'; y = 2\n".as_bytes();

    #[derive(Default)]
    struct Host {
        calls: Mutex<Vec<&'static str>>,
        staged: Mutex<Option<Vec<u8>>>,
        visible: Mutex<Option<Vec<u8>>>,
        start: Mutex<Option<WorkspacePublicationStart>>,
        finish: Mutex<Option<WorkspacePublicationFinish>>,
    }

    fn content(bytes: &[u8]) -> WorkspaceContentIdentity {
        WorkspaceContentIdentity {
            size: bytes.len() as u64,
            sha256: WorkspaceContentDigest(*Digest::sha256(bytes).bytes()),
        }
    }

    #[async_trait(?Send)]
    impl CapturedIo for Host {
        fn open_workspace_transfer(
            &self,
            logical: WorkspaceTransferScope,
            wire: WorkspaceTransferScope,
            writable: bool,
        ) -> io::Result<Option<WorkspaceTransferAccess<'_>>> {
            assert!(writable);
            assert_eq!(logical.root, "/study");
            assert_eq!(wire.root, "/project/study");
            WorkspaceTransferAccess::new(self, logical, wire, writable).map(Some)
        }

        async fn capture_workspace(
            &self,
            _: WorkspaceCaptureRequest,
        ) -> io::Result<WorkspaceSnapshot> {
            panic!("remote inline capture is forbidden");
        }
        async fn publish_workspace(
            &self,
            _: WorkspacePublicationRequest,
            _: runmat_filesystem::workspace::WorkspaceBudget,
        ) -> io::Result<WorkspacePublicationOutcome> {
            panic!("remote inline publication is forbidden");
        }
        async fn read_version(&self, _: &Path, _: &str, _: u64, _: &str) -> io::Result<Vec<u8>> {
            panic!("fix must use the selected manifest's content grant");
        }
        async fn publish_output(&self, _: &Path, _: &[u8], _: Option<&str>) -> io::Result<String> {
            panic!("fix must commit through the original directory revision");
        }
        async fn remove_output(&self, _: &Path, _: &str) -> io::Result<()> {
            panic!("fix does not remove any files");
        }
    }

    #[async_trait(?Send)]
    impl WorkspaceTransfer for Host {
        async fn manifest(
            &self,
            request: &WorkspaceManifestRequest,
            check: WorkspaceTransferCheckpoint<'_>,
        ) -> io::Result<WorkspaceManifestOutcome> {
            check()?;
            assert_eq!(request.selection.root, "/project/study");
            self.calls.lock().unwrap().push("manifest");
            let (entry, next) = match &request.cursor {
                None => (
                    WorkspaceManifestEntry {
                        path: "big.bin".into(),
                        version: "not-downloaded".into(),
                        readonly: true,
                        content: WorkspaceContentIdentity {
                            size: 146 * 1024 * 1024,
                            sha256: WorkspaceContentDigest([3; 32]),
                        },
                    },
                    Some(WorkspaceManifestCursor {
                        revision: BASE,
                        token: "original-cursor".into(),
                    }),
                ),
                Some(cursor) => {
                    assert_eq!(cursor.revision, BASE);
                    assert_eq!(cursor.token, "original-cursor");
                    (
                        WorkspaceManifestEntry {
                            path: "values.m".into(),
                            version: "pinned-source".into(),
                            readonly: false,
                            content: content(SAVED),
                        },
                        None,
                    )
                }
            };
            Ok(WorkspaceManifestOutcome::Page {
                page: WorkspaceManifestPage {
                    revision: BASE,
                    entries: vec![entry],
                    next,
                },
            })
        }

        async fn read_file(
            &self,
            request: &WorkspaceContentReadRequest,
            expected: WorkspaceContentIdentity,
            destination: &mut dyn FileHandle,
            check: WorkspaceTransferCheckpoint<'_>,
        ) -> io::Result<()> {
            check()?;
            assert_eq!(request.selection.root, "/project/study");
            assert_eq!(request.revision, BASE);
            assert_eq!(request.path, "values.m");
            assert_eq!(request.version, "pinned-source");
            assert_eq!(expected, content(SAVED));
            self.calls.lock().unwrap().push("read");
            for chunk in SAVED.chunks(3) {
                check()?;
                std::io::Write::write_all(destination, chunk)?;
            }
            Ok(())
        }

        async fn stage_file(
            &self,
            expected: WorkspaceContentIdentity,
            source: &mut dyn FileHandle,
            check: WorkspaceTransferCheckpoint<'_>,
        ) -> io::Result<StagedWorkspaceContent> {
            check()?;
            self.calls.lock().unwrap().push("stage");
            let mut actual = vec![0; EDITED.len()];
            std::io::Read::read_exact(source, &mut actual)?;
            assert_eq!(std::io::Read::read(source, &mut [0; 1])?, 0);
            assert_eq!(actual.as_slice(), EDITED);
            assert_eq!(expected, content(&actual));
            assert!(self.staged.lock().unwrap().replace(actual).is_none());
            Ok(StagedWorkspaceContent {
                stage_id: "verified-stage".into(),
                content: expected,
            })
        }

        async fn start_publication(
            &self,
            start: &WorkspacePublicationStart,
            check: WorkspaceTransferCheckpoint<'_>,
        ) -> io::Result<WorkspacePublicationAppendAck> {
            check()?;
            assert_eq!(start.selection.root, "/project/study");
            assert_eq!(start.expected_revision, BASE);
            assert!(self.start.lock().unwrap().replace(start.clone()).is_none());
            self.calls.lock().unwrap().push("start");
            Ok(WorkspacePublicationAppendAck { next: 0 })
        }

        async fn append_publication(
            &self,
            page: &WorkspacePublicationAppend,
            check: WorkspaceTransferCheckpoint<'_>,
        ) -> io::Result<WorkspacePublicationAppendAck> {
            check()?;
            assert_eq!(page.start, 0);
            assert_eq!(
                page.edits.as_slice(),
                &[StagedWorkspaceEdit::Write {
                    path: "values.m".into(),
                    upload: StagedWorkspaceContent {
                        stage_id: "verified-stage".into(),
                        content: content(EDITED),
                    },
                }]
            );
            let start = self.start.lock().unwrap();
            let mut transcript =
                WorkspacePublicationTranscript::new(start.as_ref().unwrap()).unwrap();
            transcript.append(page).unwrap();
            assert!(self
                .finish
                .lock()
                .unwrap()
                .replace(transcript.finish())
                .is_none());
            assert!(self.visible.lock().unwrap().is_none());
            self.calls.lock().unwrap().push("append");
            Ok(WorkspacePublicationAppendAck { next: 1 })
        }

        async fn finish_publication(
            &self,
            finish: &WorkspacePublicationFinish,
            check: WorkspaceTransferCheckpoint<'_>,
        ) -> io::Result<WorkspacePublicationOutcome> {
            check()?;
            assert_eq!(self.finish.lock().unwrap().as_ref(), Some(finish));
            self.calls.lock().unwrap().push("finish");
            *self.visible.lock().unwrap() = self.staged.lock().unwrap().take();
            Err(io::Error::new(
                io::ErrorKind::ConnectionReset,
                "original finish reply was lost",
            ))
        }

        async fn lookup_publication(
            &self,
            finish: &WorkspacePublicationFinish,
            check: WorkspaceTransferCheckpoint<'_>,
        ) -> io::Result<Option<WorkspacePublicationOutcome>> {
            check()?;
            assert_eq!(self.finish.lock().unwrap().as_ref(), Some(finish));
            self.calls.lock().unwrap().push("lookup");
            Ok(Some(WorkspacePublicationOutcome::Published {
                receipt: WorkspacePublicationReceipt {
                    id: finish.id,
                    revision: WorkspaceRevision([8; 32]),
                },
            }))
        }
    }

    #[test]
    fn selected_source_fix_downloads_only_the_pinned_file_and_recovers_exact_finish() {
        crate::source_check::admit_test_run_memory();
        let temp = tempfile::tempdir().unwrap();
        std::fs::create_dir(temp.path().join("study")).unwrap();
        let live = temp.path().join("study/values.m");
        std::fs::write(&live, b"local file must not be used").unwrap();
        let file = PathBuf::from("/study/values.m");
        let edits = || {
            let comma = SAVED.iter().position(|byte| *byte == b',').unwrap();
            AnalyzerSourceEdits {
                path: file.clone(),
                source_revision: Digest::sha256(SAVED),
                edits: vec![AnalyzerReplacement {
                    range: comma..comma + 1,
                    text: ";".into(),
                }],
            }
        };
        let host = Arc::new(Host::default());
        let sandbox = || {
            SandboxFsProvider::new(temp.path().to_owned())
                .unwrap()
                .with_captured_io(host.clone())
        };
        let selected: Arc<dyn FsProvider> = Arc::new(
            SelectedFsProvider::new(
                Arc::new(
                    sandbox()
                        .with_workspace_transfer_prefix("/project".into())
                        .unwrap(),
                ),
                true,
                true,
            )
            .unwrap(),
        );
        futures::executor::block_on(async {
            // A remote owner without an admitted mount never calls its old
            // inline methods, even if it has implemented them.
            let unselected: Arc<dyn FsProvider> = Arc::new(sandbox());
            let error = apply_on(&unselected, file.clone(), edits(), || Ok(()), || Ok(()))
                .await
                .unwrap_err();
            assert_eq!(
                error.identifier(),
                Some("RunMat:CodeAnalyzer:FixWriteFailed")
            );
            assert!(host.calls.lock().unwrap().is_empty());
            let mut stale_request = edits();
            stale_request.source_revision = Digest::sha256("old source");
            let error = apply_on(&selected, file.clone(), stale_request, || Ok(()), || Ok(()))
                .await
                .unwrap_err();
            assert_eq!(error.identifier(), Some("RunMat:CodeAnalyzer:StaleSource"));
            assert_eq!(
                std::mem::take(&mut *host.calls.lock().unwrap()).as_slice(),
                &["manifest", "manifest", "read"]
            );
            apply_on(&selected, file.clone(), edits(), || Ok(()), || Ok(()))
                .await
                .unwrap();
        });
        assert_eq!(
            host.calls.lock().unwrap().as_slice(),
            &["manifest", "manifest", "read", "stage", "start", "append", "finish", "lookup"]
        );
        assert_eq!(host.visible.lock().unwrap().as_deref(), Some(EDITED));
        assert_eq!(std::fs::read(live).unwrap(), b"local file must not be used");
    }
}
