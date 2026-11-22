use super::*;
use runmat_filesystem::{MemoryFsProvider, SelectedFsProvider};
use runmat_runtime::context::AnalyzerReplacement;
use std::{ops::Range, sync::Arc};

#[test]
fn source_edits_check_original_bytes_and_commit_as_one_file() {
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
            .workspace_access(Path::new("/study"), true, MAX_BYTES)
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
