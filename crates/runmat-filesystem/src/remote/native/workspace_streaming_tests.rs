use super::RemoteFsProvider;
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
    sync::{Arc, Mutex},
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
    assert_eq!(headers[header::AUTHORIZATION], "Bearer fixture-session");
    assert_eq!(headers[header::CONTENT_TYPE], "application/cbor");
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
            assert_eq!(request.selection.root, "/design");
            reply(WorkspaceManifestOutcome::Page {
                page: WorkspaceManifestPage {
                    revision: REVISION,
                    entries: vec![WorkspaceManifestEntry {
                        path: "selected.m".into(),
                        version: "frontier-13".into(),
                        content: identity(FILE),
                        readonly: true,
                    }],
                    next: None,
                },
            })
        }
        "content/read" => {
            let request: WorkspaceContentReadRequest = wire::decode(&body).unwrap();
            assert_eq!(request.path, "selected.m");
            assert_eq!(request.version, "frontier-13");
            assert_eq!(request.revision, REVISION);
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

#[test]
fn workspace_streaming_uses_pinned_content_and_invisible_staging() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let host = format!("http://{}", listener.local_addr().unwrap());
    let harness = Harness {
        host: host.clone(),
        observed: Arc::default(),
        staged: Arc::default(),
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
    let transfer = provider.workspace_transfer().unwrap();
    block_on(async {
        let absent = WorkspaceTransferScope {
            root: "/absent".into(),
            excluded_subtrees: vec![],
        };
        let outcome = transfer
            .manifest(&WorkspaceManifestRequest {
                selection: absent.clone(),
                cursor: None,
            })
            .await
            .unwrap();
        assert_eq!(
            outcome,
            WorkspaceManifestOutcome::MissingRoot {
                revision: ABSENT_REVISION,
            }
        );
        let invalid = transfer
            .manifest(&WorkspaceManifestRequest {
                selection: absent,
                cursor: Some(WorkspaceManifestCursor {
                    revision: REVISION,
                    token: "prior-pin".into(),
                }),
            })
            .await
            .unwrap_err();
        assert_eq!(invalid.kind(), ErrorKind::InvalidData);
        let selection = WorkspaceTransferScope {
            root: "/design".into(),
            excluded_subtrees: vec![],
        };
        let WorkspaceManifestOutcome::Page { page } = transfer
            .manifest(&WorkspaceManifestRequest {
                selection: selection.clone(),
                cursor: None,
            })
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
                if checkpoints == 2 {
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
        let ack = transfer.start_publication(&start).await.unwrap();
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
            transfer.append_publication(&append).await.unwrap()
        );
        let finish = transcript.finish();
        assert_eq!(
            Some(transfer.finish_publication(&finish).await.unwrap()),
            transfer.lookup_publication(&finish).await.unwrap()
        );
    });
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
