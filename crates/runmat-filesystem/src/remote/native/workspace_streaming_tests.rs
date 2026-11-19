use super::{NativeWorkspaceAuth, NativeWorkspaceCredential, RemoteFsProvider};
use crate::{
    workspace::{
        streaming::*, WorkspacePublicationId, WorkspacePublicationOutcome,
        WorkspacePublicationReceipt, WorkspaceRevision,
    },
    FsProvider, RemoteFsConfig,
};
use axum::{
    body::Bytes,
    extract::{Path, State},
    http::{header, HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
    Router,
};
use futures::executor::block_on;
use sha2::{Digest, Sha256};
use std::{
    io::{ErrorKind, Read, Seek, SeekFrom, Write},
    net::TcpListener,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
};

const FILE: &[u8] = b"abcdef";
const REVISION: WorkspaceRevision = WorkspaceRevision([1; 32]);
const ABSENT_REVISION: WorkspaceRevision = WorkspaceRevision([2; 32]);

fn identity(bytes: &[u8]) -> WorkspaceContentIdentity {
    WorkspaceContentIdentity {
        size: bytes.len() as u64,
        sha256: WorkspaceContentDigest(Sha256::digest(bytes).into()),
    }
}

#[derive(Clone)]
struct Harness {
    host: String,
    observed: Arc<Mutex<Vec<String>>>,
    staged: Arc<Mutex<Vec<u8>>>,
    edited: Arc<Mutex<Vec<String>>>,
    challenge_upload: Arc<AtomicBool>,
    rejected_control: Arc<Mutex<Option<Bytes>>>,
}

impl Harness {
    fn note(&self, event: impl Into<String>) {
        self.observed.lock().unwrap().push(event.into());
    }
}

async fn control(
    State(harness): State<Harness>,
    Path(operation): Path<String>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let bearer = headers[header::AUTHORIZATION].to_str().unwrap();
    assert!(matches!(
        bearer,
        "Bearer fixture-session" | "Bearer refreshed-fixture"
    ));
    assert_eq!(headers[header::CONTENT_TYPE], "application/cbor");
    if operation == "content/chunk" {
        let request: WorkspaceContentUploadChunk = wire::decode(&body).unwrap();
        if request.index == 1 && harness.challenge_upload.swap(false, Ordering::SeqCst) {
            assert_eq!(bearer, "Bearer fixture-session");
            assert_eq!(*harness.staged.lock().unwrap(), FILE[..2]);
            *harness.rejected_control.lock().unwrap() = Some(body);
            harness.note("content/chunk/authentication-challenge");
            return StatusCode::UNAUTHORIZED.into_response();
        }
        if let Some(original) = harness.rejected_control.lock().unwrap().take() {
            assert_eq!(bearer, "Bearer refreshed-fixture");
            assert_eq!(body, original);
        }
    }
    harness.note(operation.clone());
    fn reply(value: impl serde::Serialize) -> Response {
        (
            [(header::CONTENT_TYPE, "application/cbor")],
            wire::encode(&value).unwrap(),
        )
            .into_response()
    }
    match operation.as_str() {
        "manifest" => {
            let request: WorkspaceManifestRequest = wire::decode(&body).unwrap();
            if request.selection.root == "/absent" {
                return reply(WorkspaceManifestOutcome::MissingRoot {
                    revision: ABSENT_REVISION,
                });
            }
            assert!(matches!(
                request.selection.root.as_str(),
                "/design" | "/design/.artifacts"
            ));
            let mut entries = Vec::new();
            if request.selection.root == "/design/.artifacts" {
                entries.push(WorkspaceManifestEntry {
                    path: "old.m".into(),
                    version: "frontier-12".into(),
                    content: identity(FILE),
                    readonly: false,
                });
            }
            entries.push(WorkspaceManifestEntry {
                path: "selected.m".into(),
                version: "frontier-13".into(),
                content: identity(FILE),
                readonly: true,
            });
            reply(WorkspaceManifestOutcome::Page {
                page: WorkspaceManifestPage {
                    revision: REVISION,
                    entries,
                    next: None,
                },
            })
        }
        "content/read" => {
            let request: WorkspaceContentReadRequest = wire::decode(&body).unwrap();
            assert!(matches!(
                (request.path.as_str(), request.version.as_str()),
                ("selected.m", "frontier-13") | ("old.m", "frontier-12")
            ));
            assert_eq!(request.revision, REVISION);
            assert!(matches!(
                request.selection.root.as_str(),
                "/design" | "/design/.artifacts"
            ));
            reply(WorkspaceContentReadGrant {
                download_url: Some(format!("{}/object", harness.host)),
            })
        }
        "content/start" => {
            let request: WorkspaceContentUploadStart = wire::decode(&body).unwrap();
            assert_eq!(request.content, identity(FILE));
            harness.staged.lock().unwrap().clear();
            reply(WorkspaceContentUploadSession {
                session_id: "test-stage".into(),
                chunk_size_bytes: 2,
            })
        }
        "content/chunk" => {
            let request: WorkspaceContentUploadChunk = wire::decode(&body).unwrap();
            assert_eq!(request.session_id, "test-stage");
            assert_eq!(request.offset, request.index * 2);
            let offset = request.offset as usize;
            assert_eq!(request.content, identity(&FILE[offset..offset + 2]));
            reply(WorkspaceContentUploadTarget {
                index: request.index,
                upload_url: format!("{}/object", harness.host),
                headers: vec![WorkspaceContentUploadHeader {
                    name: "x-mock-signed-chunk".into(),
                    value: request.index.to_string(),
                }],
            })
        }
        "content/complete" => {
            let request: WorkspaceContentUploadComplete = wire::decode(&body).unwrap();
            assert_eq!(request.session_id, "test-stage");
            assert_eq!(request.chunk_count, 3);
            assert_eq!(*harness.staged.lock().unwrap(), FILE);
            reply(StagedWorkspaceContent {
                stage_id: "completed-test-stage".into(),
                content: identity(FILE),
            })
        }
        "content/abort" => {
            let request: WorkspaceContentUploadAbort = wire::decode(&body).unwrap();
            assert_eq!(request.session_id, "test-stage");
            harness.staged.lock().unwrap().clear();
            reply(())
        }
        "publication/start" => {
            let request: WorkspacePublicationStart = wire::decode(&body).unwrap();
            assert_eq!(request.expected_revision, REVISION);
            reply(WorkspacePublicationAppendAck { next: 0 })
        }
        "publication/append" => {
            let request: WorkspacePublicationAppend = wire::decode(&body).unwrap();
            assert!(
                matches!(&request.edits[0], StagedWorkspaceEdit::Write { upload, .. }
                if upload.stage_id == "completed-test-stage")
            );
            let mut paths = harness.edited.lock().unwrap();
            for edit in &request.edits {
                match edit {
                    StagedWorkspaceEdit::Write { path, .. } => paths.push(path.clone()),
                    StagedWorkspaceEdit::Remove { path } => paths.push(format!("remove:{path}")),
                    StagedWorkspaceEdit::Rename { .. } => panic!("fixture expects no renames"),
                }
            }
            reply(request.validate().unwrap())
        }
        "publication/finish" | "publication/lookup" => {
            let request: WorkspacePublicationFinish = wire::decode(&body).unwrap();
            let outcome = WorkspacePublicationOutcome::Published {
                receipt: WorkspacePublicationReceipt {
                    id: request.id,
                    revision: REVISION,
                },
            };
            if operation == "publication/lookup" {
                reply(Some(outcome))
            } else {
                reply(outcome)
            }
        }
        _ => StatusCode::NOT_FOUND.into_response(),
    }
}

async fn download(State(harness): State<Harness>, headers: HeaderMap) -> &'static [u8] {
    assert!(!headers.contains_key(header::AUTHORIZATION));
    harness.note("signed GET");
    FILE
}

async fn upload(State(harness): State<Harness>, headers: HeaderMap, body: Bytes) -> StatusCode {
    assert!(!headers.contains_key(header::AUTHORIZATION));
    let chunk: usize = headers["x-mock-signed-chunk"]
        .to_str()
        .unwrap()
        .parse()
        .unwrap();
    assert_eq!(body.len(), 2);
    assert_eq!(harness.staged.lock().unwrap().len(), chunk * 2);
    harness.staged.lock().unwrap().extend_from_slice(&body);
    harness.note("signed PUT");
    StatusCode::OK
}

fn spawn_streaming_server() -> (Harness, RemoteFsProvider, tokio::runtime::Runtime) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let host = format!("http://{}", listener.local_addr().unwrap());
    let harness = Harness {
        host: host.clone(),
        observed: Arc::default(),
        staged: Arc::default(),
        edited: Arc::default(),
        challenge_upload: Arc::default(),
        rejected_control: Arc::default(),
    };
    let server = Router::new()
        .route(
            "/v1/projects/witness/collaboration/workspace/*operation",
            post(control),
        )
        .route("/object", get(download).put(upload))
        .with_state(harness.clone());
    let rt = tokio::runtime::Runtime::new().unwrap();
    rt.spawn(async move {
        axum::serve(tokio::net::TcpListener::from_std(listener).unwrap(), server)
            .await
            .unwrap();
    });
    let provider = RemoteFsProvider::new(RemoteFsConfig {
        base_url: format!("{host}/v1/projects/witness"),
        auth_token: Some("fixture-session".into()),
        ..RemoteFsConfig::default()
    })
    .unwrap();
    (harness, provider, rt)
}

#[test]
fn workspace_streaming_uses_pinned_content_and_invisible_staging() {
    #[derive(Default)]
    struct FixtureAuth(AtomicBool);

    #[async_trait::async_trait(?Send)]
    impl NativeWorkspaceAuth for FixtureAuth {
        fn credential(&self) -> std::io::Result<NativeWorkspaceCredential> {
            let refreshed = self.0.load(Ordering::SeqCst);
            Ok(NativeWorkspaceCredential {
                token: if refreshed {
                    "refreshed-fixture"
                } else {
                    "fixture-session"
                }
                .into(),
                generation: if refreshed { 2 } else { 1 },
            })
        }

        async fn refresh(&self, rejected_generation: u64) -> std::io::Result<Option<String>> {
            assert_eq!(rejected_generation, 1);
            assert!(!self.0.swap(true, Ordering::SeqCst));
            Ok(Some("refreshed-fixture".into()))
        }
    }

    let (harness, provider, rt) = spawn_streaming_server();
    harness.challenge_upload.store(true, Ordering::SeqCst);
    let auth = Arc::new(FixtureAuth::default());
    let provider = provider.with_workspace_auth(auth.clone());
    let transfer = provider.workspace_transfer().unwrap();
    rt.block_on(async {
        let absent = WorkspaceTransferScope {
            root: "/absent".into(),
            excluded_subtrees: vec![],
        };
        let outcome = transfer
            .manifest(
                &WorkspaceManifestRequest {
                    selection: absent.clone(),
                    cursor: None,
                },
                &mut || Ok(()),
            )
            .await
            .unwrap();
        assert_eq!(
            outcome,
            WorkspaceManifestOutcome::MissingRoot {
                revision: ABSENT_REVISION,
            }
        );
        let invalid = transfer
            .manifest(
                &WorkspaceManifestRequest {
                    selection: absent,
                    cursor: Some(WorkspaceManifestCursor {
                        revision: REVISION,
                        token: "prior-pin".into(),
                    }),
                },
                &mut || Ok(()),
            )
            .await
            .unwrap_err();
        assert_eq!(invalid.kind(), ErrorKind::InvalidData);
        let selection = WorkspaceTransferScope {
            root: "/design".into(),
            excluded_subtrees: vec![],
        };
        let WorkspaceManifestOutcome::Page { page } = transfer
            .manifest(
                &WorkspaceManifestRequest {
                    selection: selection.clone(),
                    cursor: None,
                },
                &mut || Ok(()),
            )
            .await
            .unwrap()
        else {
            panic!("expected selected page")
        };
        let entry = page.entries.first().unwrap();
        let mut output = tempfile::tempfile().unwrap();
        let read = WorkspaceContentReadRequest {
            selection: selection.clone(),
            revision: page.revision,
            path: entry.path.clone(),
            version: entry.version.clone(),
        };
        transfer
            .read_file(&read, entry.content, &mut output, &mut || Ok(()))
            .await
            .unwrap();
        output.seek(SeekFrom::Start(0)).unwrap();
        let mut contents = Vec::new();
        output.read_to_end(&mut contents).unwrap();
        assert_eq!(contents, FILE);

        let mut input = tempfile::tempfile().unwrap();
        input.write_all(FILE).unwrap();
        input.seek(SeekFrom::Start(0)).unwrap();
        let mut checkpoints = 0;
        let canceled = transfer
            .stage_file(entry.content, &mut input, &mut || {
                checkpoints += 1;
                if checkpoints == 3 {
                    Err(std::io::Error::from(ErrorKind::Interrupted))
                } else {
                    Ok(())
                }
            })
            .await
            .unwrap_err();
        assert_eq!(canceled.kind(), ErrorKind::Interrupted);
        assert!(harness.staged.lock().unwrap().is_empty());

        let mut staging = tempfile::tempfile().unwrap();
        staging.write_all(FILE).unwrap();
        staging.seek(SeekFrom::Start(0)).unwrap();
        let receipt = transfer
            .stage_file(entry.content, &mut staging, &mut || Ok(()))
            .await
            .unwrap();
        let start = WorkspacePublicationStart {
            id: WorkspacePublicationId([42; 16]),
            selection,
            expected_revision: page.revision,
        };
        let mut transcript = WorkspacePublicationTranscript::new(&start).unwrap();
        let ack = transfer
            .start_publication(&start, &mut || Ok(()))
            .await
            .unwrap();
        let append = WorkspacePublicationAppend {
            id: start.id,
            start: ack.next,
            edits: vec![StagedWorkspaceEdit::Write {
                path: entry.path.clone(),
                upload: receipt,
            }],
        };
        assert_eq!(
            transcript.append(&append).unwrap(),
            transfer
                .append_publication(&append, &mut || Ok(()))
                .await
                .unwrap()
        );
        let finish = transcript.finish();
        assert_eq!(
            Some(
                transfer
                    .finish_publication(&finish, &mut || Ok(()))
                    .await
                    .unwrap()
            ),
            transfer
                .lookup_publication(&finish, &mut || Ok(()))
                .await
                .unwrap()
        );
    });
    assert!(auth.0.load(Ordering::SeqCst));
    assert_eq!(
        *harness.observed.lock().unwrap(),
        [
            "manifest",
            "manifest",
            "manifest",
            "content/read",
            "signed GET",
            "content/start",
            "content/abort",
            "content/start",
            "content/chunk",
            "signed PUT",
            "content/chunk/authentication-challenge",
            "content/chunk",
            "signed PUT",
            "content/chunk",
            "signed PUT",
            "content/complete",
            "publication/start",
            "publication/append",
            "publication/finish",
            "publication/lookup",
        ]
    );
}

struct CapturedMount {
    provider: RemoteFsProvider,
    misroute: bool,
}

#[async_trait::async_trait(?Send)]
impl crate::CapturedIo for CapturedMount {
    fn open_workspace_transfer(
        &self,
        logical: WorkspaceTransferScope,
        mut wire: WorkspaceTransferScope,
        writable: bool,
    ) -> std::io::Result<Option<WorkspaceTransferAccess<'_>>> {
        if self.misroute {
            wire.root = "/other-project-scope".into();
        }
        WorkspaceTransferAccess::new(
            self.provider.workspace_transfer().unwrap(),
            logical,
            wire,
            writable,
        )
        .map(Some)
    }

    async fn read_version(
        &self,
        _: &std::path::Path,
        _: &str,
        _: u64,
        _: &str,
    ) -> std::io::Result<Vec<u8>> {
        panic!("staging must read the exact manifest content grant")
    }
    async fn publish_output(
        &self,
        _: &std::path::Path,
        _: &[u8],
        _: Option<&str>,
    ) -> std::io::Result<String> {
        panic!("staging must not publish individual files")
    }
    async fn remove_output(&self, _: &std::path::Path, _: &str) -> std::io::Result<()> {
        panic!("staging must not remove individual files")
    }
    async fn capture_workspace(
        &self,
        _: crate::workspace::WorkspaceCaptureRequest,
    ) -> std::io::Result<crate::workspace::WorkspaceSnapshot> {
        panic!("remote staged capture must not use the inline route")
    }
}

#[test]
fn scoped_workspace_streaming_publishes_only_the_staged_artifact_changes() {
    use crate::workspace_access::WorkspaceTransaction;
    let (harness, provider, _rt) = spawn_streaming_server();
    let sandbox_dir = tempfile::tempdir().unwrap();
    let mount = |misroute| {
        crate::SandboxFsProvider::new(sandbox_dir.path().to_path_buf())
            .unwrap()
            .with_captured_io(Arc::new(CapturedMount {
                provider: provider.clone(),
                misroute,
            }))
            .with_workspace_transfer_prefix("/design".into())
            .unwrap()
    };
    let admitted = WorkspaceTransferScope {
        root: "/.artifacts".into(),
        excluded_subtrees: vec![],
    };
    assert_eq!(
        mount(true)
            .open_workspace_transfer(admitted.clone(), true)
            .err()
            .unwrap()
            .kind(),
        ErrorKind::PermissionDenied,
    );
    let underlying: Arc<dyn FsProvider> = Arc::new(mount(false));
    let read_only = crate::SelectedFsProvider::new(underlying.clone(), true, false).unwrap();
    assert_eq!(
        read_only
            .open_workspace_transfer(admitted, true)
            .err()
            .unwrap()
            .kind(),
        ErrorKind::PermissionDenied,
    );
    assert!(read_only.workspace_transfer().is_none());
    assert!(harness.observed.lock().unwrap().is_empty());
    let selected: Arc<dyn FsProvider> =
        Arc::new(crate::SelectedFsProvider::new(underlying, true, true).unwrap());
    block_on(async {
        let transaction = WorkspaceTransaction::capture(
            selected,
            ".artifacts".into(),
            true,
            1 << 20,
            &mut || Ok(()),
        )
        .await
        .unwrap();
        let owned_view = transaction.view();
        let scope = owned_view
            .workspace_access(std::path::Path::new(".artifacts"), true, 1 << 20)
            .unwrap();
        let captured = std::path::Path::new("selected.m");
        assert_eq!(scope.read(captured, 64).unwrap(), FILE);
        assert!(scope.metadata(captured).unwrap().is_readonly());
        // Running the ordinary synchronous artifact operation creates a
        // private journal and a new file, neither yet visible on the server.
        scope
            .atomic_create_new(std::path::Path::new("new-result.m"), FILE, 64)
            .unwrap();
        scope.remove_file(std::path::Path::new("old.m")).unwrap();
        drop(scope);
        assert!(harness.edited.lock().unwrap().is_empty());
        assert!(harness.staged.lock().unwrap().is_empty());
        assert!(matches!(
            transaction.commit(&mut || Ok(())).await.unwrap(),
            Some(WorkspacePublicationOutcome::Published { .. })
        ));
    });
    assert_eq!(
        *harness.edited.lock().unwrap(),
        ["new-result.m", "remove:old.m"]
    );
    assert!(!sandbox_dir.path().join(".artifacts").exists());
}
