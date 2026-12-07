use super::{NativeWorkspaceAuth, NativeWorkspaceCredential, RemoteFsProvider};
use crate::{
    pinned::{InputSnapshotReference, PinnedFsProvider},
    workspace::{
        streaming::*, WorkspacePublicationId, WorkspacePublicationOutcome,
        WorkspacePublicationReceipt, WorkspaceRevision,
    },
    FsProvider, RemoteFsConfig,
};
use axum::{
    body::Bytes,
    extract::{Path, Query, State},
    http::{header, HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use futures::executor::block_on;
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    io::{ErrorKind, Read, Seek, SeekFrom, Write},
    net::TcpListener,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
};

const FILE: &[u8] = b"abcdef";
const LARGE_PINNED: u64 = (1 << 32) + MAX_WORKSPACE_HOST_PART_BYTES as u64 + 5;
const REVISION: WorkspaceRevision = WorkspaceRevision([1; 32]);
const ABSENT_REVISION: WorkspaceRevision = WorkspaceRevision([2; 32]);
const INPUT_SNAPSHOT: &str = "snap_00000000000000000000000000000001";
const INPUT_VERSION: &str = "fsv_00000000000000000000000000000002";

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
    lose_finish_reply: Arc<AtomicBool>,
    finish_requests: Arc<Mutex<Vec<(String, WorkspacePublicationFinish)>>>,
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
            if request.selection.root == "/journaled/.artifacts" {
                // A previous run's results beside journals other scopes wrote.
                let entry = |path: &str, version: &str| WorkspaceManifestEntry {
                    path: path.into(),
                    version: version.into(),
                    content: identity(FILE),
                    readonly: false,
                };
                return reply(WorkspaceManifestOutcome::Page {
                    page: WorkspaceManifestPage {
                        revision: REVISION,
                        entries: vec![
                            entry(
                                ".artifacts/workspace-publications/pending.json",
                                "journal-1",
                            ),
                            entry(
                                ".artifacts/workspace-publications/records/stale/request.json",
                                "journal-2",
                            ),
                            entry("runs/previous.json", "frontier-12"),
                            entry(
                                "studies/.artifacts/workspace-publications/pending.json",
                                "journal-3",
                            ),
                        ],
                        next: None,
                    },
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
            if request.selection.root == "/journaled/.artifacts" {
                assert_eq!(
                    (request.path.as_str(), request.version.as_str()),
                    ("runs/previous.json", "frontier-12"),
                    "a captured journal is never read into a stage",
                );
                return reply(WorkspaceContentReadGrant {
                    download_url: Some(format!("{}/object", harness.host)),
                });
            }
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
            let mut paths = harness.edited.lock().unwrap();
            for edit in &request.edits {
                match edit {
                    StagedWorkspaceEdit::Write { path, upload } => {
                        assert_eq!(upload.stage_id, "completed-test-stage");
                        paths.push(path.clone());
                    }
                    StagedWorkspaceEdit::Remove { path } => paths.push(format!("remove:{path}")),
                    StagedWorkspaceEdit::Rename { from, to } => {
                        paths.push(format!("rename:{from}->{to}"));
                    }
                }
            }
            reply(request.validate().unwrap())
        }
        "publication/finish" | "publication/lookup" => {
            let request: WorkspacePublicationFinish = wire::decode(&body).unwrap();
            let has_finish = {
                let mut requests = harness.finish_requests.lock().unwrap();
                let recorded = requests.iter().any(|(operation, original)| {
                    operation == "publication/finish" && original == &request
                });
                requests.push((operation.clone(), request));
                recorded
            };
            if operation == "publication/lookup" && !has_finish {
                return reply(None::<WorkspacePublicationOutcome>);
            }
            if operation == "publication/finish"
                && harness.lose_finish_reply.swap(false, Ordering::SeqCst)
            {
                return StatusCode::SERVICE_UNAVAILABLE.into_response();
            }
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

async fn pinned_inventory(
    State(harness): State<Harness>,
    Path(operation): Path<String>,
    headers: HeaderMap,
    Json(request): Json<serde_json::Value>,
) -> Response {
    use serde_json::{json, Value};
    assert_eq!(request["snapshotId"], INPUT_SNAPSHOT);
    assert_eq!(headers[header::ACCEPT], "application/json");
    if headers[header::AUTHORIZATION] == "Bearer fixture-session" {
        // This is the only 401 replay. A second request must preserve the
        // original JSON and use the host-broker generation.
        assert_eq!(operation, "lookup");
        assert_eq!(
            request,
            json!({"snapshotId": INPUT_SNAPSHOT, "path": "/design"})
        );
        harness.note("input authentication challenge");
        return StatusCode::UNAUTHORIZED.into_response();
    }
    assert_eq!(headers[header::AUTHORIZATION], "Bearer refreshed-fixture");
    let directory = |path| {
        json!({
            "path": path, "kind": "dir", "size": 0, "versionId": null, "document": null,
        })
    };
    let file = |path| {
        json!({
            "path": path, "kind": "file", "size": FILE.len(), "versionId": INPUT_VERSION,
            "document": {
                "entryId": "45b5c987-0551-45d2-a798-3cbce7d6de99",
                "frontier": {"epoch": "9068fa35-fc24-4b7f-b0ab-ddd6453a418b", "sequence": 42},
            },
        })
    };
    let value = match operation.as_str() {
        "lookup" => {
            let path = request["path"].as_str().unwrap();
            harness.note(format!("input lookup {path}"));
            if path == "/design/malformed.m" {
                return Json(json!({"snapshotId": INPUT_SNAPSHOT})).into_response();
            }
            let entry = match path {
                "/design" => directory(path),
                "/design/main.m" | "/design/short.m" | "/design/grant.m" => file(path),
                "/design/large.bin" => {
                    let mut entry = file(path);
                    entry["size"] = json!(LARGE_PINNED);
                    entry
                }
                "/design/missing.m" => Value::Null,
                "/design/wrong.m" => file("/design/rebound.m"),
                "/design/bad-frontier.m" => {
                    let mut entry = file(path);
                    entry["document"]["frontier"]["epoch"] = json!("not-a-uuid");
                    entry
                }
                _ => panic!("unexpected input lookup: {path}"),
            };
            json!({"snapshotId": INPUT_SNAPSHOT, "entry": entry})
        }
        "page" => {
            let parent = request["parent"].as_str().unwrap();
            assert!(request.as_object().unwrap().contains_key("after"));
            let after = request["after"].as_str();
            harness.note(format!("input page {parent} {after:?}"));
            let (entries, next) = match (parent, after) {
                ("/design", None) => (vec![file("/design/main.m")], Some("/design/main.m")),
                ("/design", Some("/design/main.m")) => (vec![directory("/design/subdir")], None),
                ("/bad", None) => (vec![file("/bad/nested/file.m")], None),
                _ => panic!("unexpected input page"),
            };
            json!({"snapshotId": INPUT_SNAPSHOT, "entries": entries, "next": next})
        }
        _ => return StatusCode::NOT_FOUND.into_response(),
    };
    Json(value).into_response()
}

async fn pinned_range(
    State(harness): State<Harness>,
    headers: HeaderMap,
    Query(query): Query<HashMap<String, String>>,
) -> Response {
    assert_eq!(headers[header::AUTHORIZATION], "Bearer refreshed-fixture");
    assert_eq!(query["snapshotId"], INPUT_SNAPSHOT);
    assert_eq!(query["versionId"], INPUT_VERSION);
    let path = query["path"].as_str();
    if let Some(inline) = query.get("inline") {
        assert_eq!(inline, "true");
        assert_eq!(headers[header::ACCEPT], "application/octet-stream");
        let size = if path == "/design/large.bin" {
            LARGE_PINNED
        } else {
            FILE.len() as u64
        };
        assert_eq!(query["expectedSize"], size.to_string());
        let offset: u64 = query["offset"].parse().unwrap();
        let length: usize = query["length"].parse().unwrap();
        assert!(length <= MAX_WORKSPACE_HOST_PART_BYTES);
        assert!(offset + length as u64 <= size);
        harness.note(format!("exact binary range {path} {offset} {length}"));
        return match path {
            "/design/large.bin" => (0..length)
                .map(|at| range_byte(offset + at as u64))
                .collect::<Vec<_>>()
                .into_response(),
            "/design/main.m" => FILE[offset as usize..offset as usize + length]
                .to_vec()
                .into_response(),
            "/design/short.m" => (&FILE[..1]).into_response(),
            "/design/grant.m" => {
                Json(serde_json::json!({"downloadUrl": format!("{}/object", harness.host)}))
                    .into_response()
            }
            _ => panic!("unexpected bounded version read: {path}"),
        };
    }
    assert_eq!(query["offset"], "0");
    assert_eq!(query["length"], FILE.len().to_string());
    harness.note(format!("exact version read {path}"));
    match path {
        "/design/main.m" => FILE.into_response(),
        "/design/short.m" => (&FILE[..1]).into_response(),
        _ => panic!("unexpected exact version read: {path}"),
    }
}

fn range_byte(offset: u64) -> u8 {
    (offset % 251) as u8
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
        lose_finish_reply: Arc::default(),
        finish_requests: Arc::default(),
    };
    let server = Router::new()
        .route(
            "/v1/projects/witness/collaboration/workspace/*operation",
            post(control),
        )
        .route(
            "/v1/projects/witness/collaboration/run-inputs/:operation",
            post(pinned_inventory),
        )
        .route("/v1/projects/witness/fs/read", get(pinned_range))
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

#[test]
fn native_pinned_input_inventory_uses_exact_snapshot_and_versions() {
    let (harness, provider, rt) = spawn_streaming_server();
    let reference = InputSnapshotReference {
        snapshot_id: INPUT_SNAPSHOT.to_owned(),
    };
    let Err(unselected) =
        PinnedFsProvider::from_snapshot(Arc::new(provider.clone()), reference.clone())
    else {
        panic!("ordinary remote connections have no pinned inventory");
    };
    assert_eq!(unselected.kind(), ErrorKind::Unsupported);
    assert!(harness.observed.lock().unwrap().is_empty());
    let provider = Arc::new(
        provider
            .with_workspace_auth(Arc::new(FixtureAuth::default()))
            .with_pinned_input_inventory()
            .clone(),
    );
    let pinned = PinnedFsProvider::from_snapshot(provider.clone(), reference).unwrap();
    let authority = provider.pinned_input_inventory().unwrap();
    rt.block_on(async {
        use std::path::Path;
        let entries = pinned.read_dir(Path::new("/design")).await.unwrap();
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].file_name(), "main.m");
        assert!(!entries[0].is_dir());
        assert_eq!(entries[1].file_name(), "subdir");
        assert!(entries[1].is_dir());
        assert_eq!(
            pinned.read(Path::new("/design/main.m")).await.unwrap(),
            FILE
        );
        assert_eq!(
            pinned
                .read(Path::new("/design/short.m"))
                .await
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidData
        );
        assert_eq!(
            pinned
                .read(Path::new("/design/missing.m"))
                .await
                .unwrap_err()
                .kind(),
            ErrorKind::NotFound
        );
        assert_eq!(
            authority
                .lookup(INPUT_SNAPSHOT, "/design/wrong.m")
                .await
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidData
        );
        assert_eq!(
            authority
                .lookup(INPUT_SNAPSHOT, "/design/malformed.m")
                .await
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidData
        );
        assert_eq!(
            authority
                .lookup(INPUT_SNAPSHOT, "/design/bad-frontier.m")
                .await
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidData
        );
        assert_eq!(
            authority
                .children(INPUT_SNAPSHOT, "/bad", None)
                .await
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidData
        );
        let flags = crate::OpenFlags {
            read: true,
            ..Default::default()
        };
        let mut large = pinned
            .open_async(Path::new("/design/large.bin"), &flags)
            .await
            .unwrap();
        let meta = large.metadata_async().await.unwrap();
        assert_eq!(meta.len(), LARGE_PINNED);
        assert!(meta.is_readonly());
        assert_eq!(
            harness.observed.lock().unwrap().last().unwrap(),
            "input lookup /design/large.bin"
        );
        assert_eq!(large.seek(SeekFrom::End(-3)).unwrap(), LARGE_PINNED - 3);
        let mut tail = [0; 3];
        large.read_exact(&mut tail).unwrap();
        assert_eq!(
            tail,
            [
                range_byte(LARGE_PINNED - 3),
                range_byte(LARGE_PINNED - 2),
                range_byte(LARGE_PINNED - 1)
            ]
        );
        assert_eq!(large.read(&mut tail).unwrap(), 0);
        large.seek(SeekFrom::Start(2)).unwrap();
        assert_eq!(large.read_async(&mut tail[..2]).await.unwrap(), 2);
        assert_eq!(tail[..2], [range_byte(2), range_byte(3)]);
        large.seek(SeekFrom::Start(1)).unwrap();
        large.read_exact(&mut tail[..1]).unwrap();
        assert_eq!(tail[0], range_byte(1));
        assert_eq!(
            large.write(b"x").unwrap_err().kind(),
            ErrorKind::PermissionDenied
        );
        assert_eq!(
            provider
                .read_version_range(
                    Path::new("/design/large.bin"),
                    INPUT_VERSION,
                    LARGE_PINNED,
                    INPUT_SNAPSHOT,
                    0,
                    MAX_WORKSPACE_HOST_PART_BYTES + 1,
                )
                .await
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput,
        );
        let mut small = pinned
            .open_async(Path::new("/design/main.m"), &flags)
            .await
            .unwrap();
        let mut content = [0; FILE.len()];
        small.read_exact(&mut content).unwrap();
        assert_eq!(content.as_slice(), FILE);
        for path in ["/design/short.m", "/design/grant.m"] {
            let mut handle = pinned.open_async(Path::new(path), &flags).await.unwrap();
            assert_eq!(
                handle.read_async(&mut content).await.unwrap_err().kind(),
                ErrorKind::InvalidData
            );
            assert_eq!(handle.stream_position().unwrap(), 0);
        }
    });
    assert_eq!(
        *harness.observed.lock().unwrap(),
        [
            "input authentication challenge",
            "input lookup /design",
            "input page /design None",
            "input page /design Some(\"/design/main.m\")",
            "input lookup /design/main.m",
            "exact version read /design/main.m",
            "input lookup /design/short.m",
            "exact version read /design/short.m",
            "input lookup /design/missing.m",
            "input lookup /design/wrong.m",
            "input lookup /design/malformed.m",
            "input lookup /design/bad-frontier.m",
            "input page /bad None",
            "input lookup /design/large.bin",
            &format!(
                "exact binary range /design/large.bin {} 5",
                LARGE_PINNED - 5
            ),
            &format!("exact binary range /design/large.bin 0 {MAX_WORKSPACE_HOST_PART_BYTES}"),
            "input lookup /design/main.m",
            "exact binary range /design/main.m 0 6",
            "input lookup /design/short.m",
            "exact binary range /design/short.m 0 6",
            "input lookup /design/grant.m",
            "exact binary range /design/grant.m 0 6",
        ]
    );
}

#[test]
fn workspace_streaming_uses_pinned_content_and_invisible_staging() {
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
fn streamed_read_view_keeps_its_snapshot_after_the_capture_returns() {
    // A synchronous reader (an FEA run reopened on a cloud project) gets only
    // the view back; the capture that staged it has already ended.
    let (_harness, provider, _rt) = spawn_streaming_server();
    let sandbox_dir = tempfile::tempdir().unwrap();
    let mount: Arc<dyn FsProvider> = Arc::new(
        crate::SandboxFsProvider::new(sandbox_dir.path().to_path_buf())
            .unwrap()
            .with_captured_io(Arc::new(CapturedMount {
                provider: provider.clone(),
                misroute: false,
            }))
            .with_workspace_transfer_prefix("/design".into())
            .unwrap(),
    );
    let selected: Arc<dyn FsProvider> =
        Arc::new(crate::SelectedFsProvider::new(mount, true, false).unwrap());
    let view = crate::workspace_access::WorkspaceTransaction::capture_read_view_blocking(
        selected,
        ".artifacts".into(),
        1 << 20,
    )
    .unwrap();
    let root = std::path::Path::new(".artifacts");
    let captured = std::path::Path::new("selected.m");
    let scope = view.workspace_access(root, false, 1 << 20).unwrap();
    assert_eq!(scope.read(captured, 64).unwrap(), FILE);
    // The scope alone keeps the staged snapshot readable.
    drop(view);
    assert_eq!(scope.read(captured, 64).unwrap(), FILE);
    assert_eq!(scope.read(std::path::Path::new("old.m"), 64).unwrap(), FILE);
}

#[test]
fn scoped_workspace_streaming_publishes_only_the_staged_artifact_changes() {
    use crate::workspace_access::{SealedWorkspaceCommitKey, WorkspaceTransaction};
    use std::{
        cell::{Cell, RefCell},
        future::ready,
    };
    let (harness, provider, _rt) = spawn_streaming_server();
    let sandbox_dir = tempfile::tempdir().unwrap();
    let mount = |misroute, prefix: &str| {
        crate::SandboxFsProvider::new(sandbox_dir.path().to_path_buf())
            .unwrap()
            .with_captured_io(Arc::new(CapturedMount {
                provider: provider.clone(),
                misroute,
            }))
            .with_workspace_transfer_prefix(prefix.into())
            .unwrap()
    };
    let admitted = WorkspaceTransferScope {
        root: "/.artifacts".into(),
        excluded_subtrees: vec![],
    };
    assert_eq!(
        mount(true, "/design")
            .open_workspace_transfer(admitted.clone(), true)
            .err()
            .unwrap()
            .kind(),
        ErrorKind::PermissionDenied,
    );
    let underlying: Arc<dyn FsProvider> = Arc::new(mount(false, "/design"));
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
        let request = crate::workspace::WorkspaceCaptureRequest {
            root: "/.artifacts".into(),
            excluded_subtrees: vec!["generated".into()],
            max_files: 2,
            max_bytes: (2 * FILE.len()) as u64,
        };
        // The authenticated provider still owns selected workspace transfer.
        // It cannot use the aggregate callbacks meant for in-process stores.
        assert!(provider.supports_workspace_transactions());
        assert!(!provider.supports_local_async_workspace());
        let inline = crate::workspace::WorkspacePublicationRequest {
            id: WorkspacePublicationId([99; 16]),
            root: request.root.clone(),
            excluded_subtrees: request.excluded_subtrees.clone(),
            expected_revision: REVISION,
            edits: vec![crate::workspace::WorkspaceEdit::Write {
                path: "results.bin".into(),
                bytes: FILE.to_vec(),
            }],
        };
        assert_eq!(
            provider
                .capture_workspace(request.clone())
                .await
                .unwrap_err()
                .kind(),
            ErrorKind::Unsupported
        );
        assert_eq!(
            provider
                .lookup_workspace_publication(&inline)
                .await
                .unwrap_err()
                .kind(),
            ErrorKind::Unsupported
        );
        assert_eq!(
            provider
                .publish_workspace(
                    inline,
                    crate::workspace::WorkspaceBudget::admitted(1 << 30, 0).unwrap()
                )
                .await
                .unwrap_err()
                .kind(),
            ErrorKind::Unsupported
        );
        assert!(harness.observed.lock().unwrap().is_empty());
        let stale = WorkspaceTransaction::capture_streamed_snapshot(
            &selected,
            request.clone(),
            Some(ABSENT_REVISION),
            &mut || Ok(()),
        )
        .await
        .unwrap();
        assert_eq!(stale.unwrap_err(), REVISION);
        assert_eq!(*harness.observed.lock().unwrap(), ["manifest"]);
        let limit = WorkspaceTransaction::capture_streamed_snapshot(
            &selected,
            crate::workspace::WorkspaceCaptureRequest {
                max_bytes: request.max_bytes - 1,
                ..request.clone()
            },
            None,
            &mut || Ok(()),
        )
        .await
        .unwrap_err();
        assert!(limit.to_string().contains("byte limit"));
        assert_eq!(*harness.observed.lock().unwrap(), ["manifest", "manifest"]);
        let captured = WorkspaceTransaction::capture_streamed_snapshot(
            &selected,
            request.clone(),
            Some(REVISION),
            &mut || Ok(()),
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(captured.snapshot.root, request.root);
        assert_eq!(
            captured.snapshot.excluded_subtrees,
            request.excluded_subtrees
        );
        assert_eq!(captured.snapshot.revision, REVISION);
        assert_eq!(captured.wire_selection.root, "/design/.artifacts");
        assert_eq!(captured.wire_selection.excluded_subtrees, ["generated"]);
        let files = captured.snapshot.files;
        assert_eq!(files.len(), 2);
        assert_eq!(files[0].path, std::path::Path::new("old.m"));
        assert_eq!(files[0].version, "frontier-12");
        assert!(!files[0].readonly);
        assert_eq!(files[1].path, std::path::Path::new("selected.m"));
        assert_eq!(files[1].version, "frontier-13");
        assert!(files[1].readonly);
        assert!(files.iter().all(|file| file.bytes == FILE));
        let transaction = WorkspaceTransaction::capture(
            selected.clone(),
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
        harness.lose_finish_reply.store(true, Ordering::SeqCst);
        assert!(matches!(
            transaction.commit(&mut || Ok(())).await.unwrap(),
            Some(WorkspacePublicationOutcome::Published { .. })
        ));
        {
            let requests = harness.finish_requests.lock().unwrap();
            assert_eq!(requests.len(), 2);
            assert_eq!(requests[0].0, "publication/finish");
            assert_eq!(requests[1].0, "publication/lookup");
            assert_eq!(requests[0].1, requests[1].1);
        }
    });
    assert_eq!(
        *harness.edited.lock().unwrap(),
        ["new-result.m", "remove:old.m"]
    );
    assert!(!sandbox_dir.path().join(".artifacts").exists());
    harness.staged.lock().unwrap().clear();
    block_on(async {
        let authority = [7; 32];
        let stage = |provider: Arc<dyn FsProvider>| async move {
            let transaction = WorkspaceTransaction::capture(
                provider,
                ".artifacts".into(),
                true,
                1 << 20,
                &mut || Ok(()),
            )
            .await
            .unwrap();
            let view = transaction.view();
            let scope = view
                .workspace_access(std::path::Path::new(".artifacts"), true, 1 << 20)
                .unwrap();
            scope
                .atomic_create_new(std::path::Path::new("unverified-result.m"), FILE, 64)
                .unwrap();
            transaction
        };
        let before_finish = harness.finish_requests.lock().unwrap().len();
        let failed = stage(selected.clone())
            .await
            .commit_with_before_finish(authority, &mut || Ok(()), &mut || Ok(()), |_| {
                ready(Err(std::io::Error::other("receipt store failed")))
            })
            .await
            .unwrap_err();
        assert_eq!(failed.to_string(), "receipt store failed");
        assert!(crate::workspace::unverified_commit(&failed).is_none());
        assert_eq!(harness.finish_requests.lock().unwrap().len(), before_finish);

        let live = Cell::new(true);
        let unknown = RefCell::new(None);
        let stale = stage(selected.clone())
            .await
            .commit_with_before_finish(
                authority,
                &mut || {
                    if live.get() {
                        Ok(())
                    } else {
                        Err(ErrorKind::PermissionDenied.into())
                    }
                },
                &mut || Ok(()),
                |key| {
                    assert!(unknown.replace(Some(key)).is_none());
                    live.set(false);
                    ready(Ok(()))
                },
            )
            .await
            .unwrap_err();
        assert_eq!(stale.kind(), ErrorKind::PermissionDenied);
        assert!(crate::workspace::unverified_commit(&stale).is_none());
        assert_eq!(harness.finish_requests.lock().unwrap().len(), before_finish);

        let retained = RefCell::new(None);
        harness.lose_finish_reply.store(true, Ordering::SeqCst);
        let failure = stage(selected)
            .await
            .commit_with_before_finish(
                authority,
                &mut || Ok(()),
                &mut || Err(std::io::Error::from(ErrorKind::PermissionDenied)),
                |key| {
                    assert_eq!(harness.finish_requests.lock().unwrap().len(), before_finish);
                    assert_eq!(
                        harness.observed.lock().unwrap().last().unwrap(),
                        "publication/append"
                    );
                    assert_eq!(key.logical_selection().root, "/.artifacts");
                    assert_eq!(key.wire_selection().root, "/design/.artifacts");
                    assert!(retained
                        .replace(Some(serde_json::to_vec(&key).unwrap()))
                        .is_none());
                    ready(Ok(()))
                },
            )
            .await
            .unwrap_err();
        let uncertain = crate::workspace::unverified_commit(&failure).unwrap();
        assert_eq!(
            &harness.finish_requests.lock().unwrap()[before_finish..],
            &[("publication/finish".to_owned(), uncertain.finish)],
            "a retired selection cannot query its receipt",
        );
        let key: SealedWorkspaceCommitKey =
            serde_json::from_slice(&retained.into_inner().unwrap()).unwrap();
        assert_eq!(*key.finish_request(), uncertain.finish);
        let selected_at = |prefix| -> Arc<dyn FsProvider> {
            Arc::new(
                crate::SelectedFsProvider::new(Arc::new(mount(false, prefix)), true, true).unwrap(),
            )
        };
        let remounted = selected_at("/design");
        let other_scope = selected_at("/different-owner-path");
        let mut wrong_finish = uncertain.finish;
        wrong_finish.fingerprint.0[0] ^= 1;
        let count = harness.observed.lock().unwrap().len();
        for (provider, identity, finish, reason) in [
            (
                &remounted,
                [8; 32],
                uncertain.finish,
                ErrorKind::PermissionDenied,
            ),
            (
                &other_scope,
                authority,
                uncertain.finish,
                ErrorKind::PermissionDenied,
            ),
            (&remounted, authority, wrong_finish, ErrorKind::InvalidData),
        ] {
            assert_eq!(
                key.lookup_with_attested_authority(provider, identity, &finish, &mut || Ok(()))
                    .await
                    .unwrap_err()
                    .kind(),
                reason,
            );
        }
        assert_eq!(
            key.lookup_with_attested_authority(
                &remounted,
                authority,
                &uncertain.finish,
                &mut || Err(ErrorKind::PermissionDenied.into())
            )
            .await
            .unwrap_err()
            .kind(),
            ErrorKind::PermissionDenied,
        );
        assert_eq!(harness.observed.lock().unwrap().len(), count);
        let unknown = unknown.into_inner().unwrap();
        assert_eq!(
            unknown
                .lookup_with_attested_authority(
                    &remounted,
                    authority,
                    unknown.finish_request(),
                    &mut || Ok(())
                )
                .await
                .unwrap(),
            None,
        );
        assert!(matches!(
            key.lookup_with_attested_authority(
                &remounted, authority, &uncertain.finish, &mut || Ok(())
            ).await.unwrap(),
            Some(WorkspacePublicationOutcome::Published { receipt }) if receipt.id == uncertain.finish.id
        ));
        assert_eq!(
            &harness.observed.lock().unwrap()[count..],
            ["publication/lookup", "publication/lookup"],
            "recovery may not stage, append, or finish again",
        );
    });
}

#[test]
fn streamed_results_publish_beside_journals_already_in_the_workspace() {
    use crate::workspace_access::WorkspaceTransaction;
    let (harness, provider, _rt) = spawn_streaming_server();
    let sandbox_dir = tempfile::tempdir().unwrap();
    let mount = crate::SandboxFsProvider::new(sandbox_dir.path().to_path_buf())
        .unwrap()
        .with_captured_io(Arc::new(CapturedMount {
            provider,
            misroute: false,
        }))
        .with_workspace_transfer_prefix("/journaled".into())
        .unwrap();
    let selected: Arc<dyn FsProvider> =
        Arc::new(crate::SelectedFsProvider::new(Arc::new(mount), true, true).unwrap());
    block_on(async {
        // The result store's scope is `.artifacts`. The workspace already
        // holds that scope's journal, a nested study journal and a previous
        // run's results, as a project copied from another workspace can.
        let transaction = WorkspaceTransaction::capture(
            selected,
            ".artifacts".into(),
            true,
            1 << 20,
            &mut || Ok(()),
        )
        .await
        .unwrap();
        let view = transaction.view();
        let scope = view
            .workspace_access(std::path::Path::new(".artifacts"), true, 1 << 20)
            .unwrap();
        assert_eq!(
            scope
                .read(std::path::Path::new("runs/previous.json"), 64)
                .unwrap(),
            FILE
        );
        scope
            .create_dir_all(std::path::Path::new("publications/next"))
            .unwrap();
        scope
            .atomic_create_new(
                std::path::Path::new("publications/next/manifest.json"),
                FILE,
                64,
            )
            .unwrap();
        drop(scope);
        assert!(matches!(
            transaction.commit(&mut || Ok(())).await.unwrap(),
            Some(WorkspacePublicationOutcome::Published { .. })
        ));
    });
    // Only the new result is published. The previous results stay, and the
    // journals are neither rewritten nor removed.
    assert_eq!(
        *harness.edited.lock().unwrap(),
        ["publications/next/manifest.json"]
    );
}

#[test]
fn checked_streamed_edits_keep_rename_and_recover_the_original_finish() {
    use crate::{
        workspace::{WorkspaceCaptureRequest, WorkspaceEdit, WorkspacePublicationRequest},
        workspace_access::{StreamedWorkspaceReceiptKey, WorkspaceTransaction},
    };

    let (harness, provider, _rt) = spawn_streaming_server();
    let provider: Arc<dyn FsProvider> = Arc::new(provider);
    block_on(async {
        let captured = WorkspaceTransaction::capture_streamed_snapshot(
            &provider,
            WorkspaceCaptureRequest {
                root: "/design/.artifacts".into(),
                excluded_subtrees: vec!["generated".into()],
                max_files: 2,
                max_bytes: (2 * FILE.len()) as u64,
            },
            Some(REVISION),
            &mut || Ok(()),
        )
        .await
        .unwrap()
        .unwrap();
        let start = WorkspacePublicationStart {
            id: WorkspacePublicationId([51; 16]),
            selection: captured.wire_selection,
            expected_revision: captured.snapshot.revision,
        };
        let checked = WorkspacePublicationRequest {
            id: start.id,
            root: captured.snapshot.root,
            excluded_subtrees: captured.snapshot.excluded_subtrees,
            expected_revision: start.expected_revision,
            edits: vec![
                WorkspaceEdit::Rename {
                    from: "old.m".into(),
                    to: "moved.m".into(),
                },
                WorkspaceEdit::Write {
                    path: "new.m".into(),
                    bytes: FILE.to_vec(),
                },
            ],
        };
        let old_calls = harness.observed.lock().unwrap().len();
        let mut outside = checked.clone();
        outside.edits.push(WorkspaceEdit::Remove {
            path: "generated/excluded.m".into(),
        });
        let error = WorkspaceTransaction::stage_streamed_edits(
            &provider,
            &outside,
            &start.selection,
            crate::workspace::WorkspaceBudget::admitted(1 << 30, 0).unwrap(),
            &mut || Ok(()),
        )
        .await
        .err()
        .expect("excluded edit must be refused before staging");
        assert_eq!(error.kind(), ErrorKind::PermissionDenied);
        assert_eq!(harness.observed.lock().unwrap().len(), old_calls);
        let mut moved_wire = start.selection.clone();
        moved_wire.root = "/other-scope".into();
        let error = WorkspaceTransaction::stage_streamed_edits(
            &provider,
            &checked,
            &moved_wire,
            crate::workspace::WorkspaceBudget::admitted(1 << 30, 0).unwrap(),
            &mut || Ok(()),
        )
        .await
        .err()
        .expect("checked mount must not be redirected");
        assert_eq!(error.kind(), ErrorKind::PermissionDenied);
        assert_eq!(harness.observed.lock().unwrap().len(), old_calls);

        let staged = WorkspaceTransaction::stage_streamed_edits(
            &provider,
            &checked,
            &start.selection,
            crate::workspace::WorkspaceBudget::admitted(1 << 30, 0).unwrap(),
            &mut || Ok(()),
        )
        .await
        .unwrap();
        assert_eq!(
            *harness.edited.lock().unwrap(),
            ["rename:old.m->moved.m", "new.m"]
        );
        assert!(harness.finish_requests.lock().unwrap().is_empty());
        let mut expected = WorkspacePublicationTranscript::new(&start).unwrap();
        expected
            .append(&WorkspacePublicationAppend {
                id: start.id,
                start: 0,
                edits: vec![
                    StagedWorkspaceEdit::Rename {
                        from: "old.m".into(),
                        to: "moved.m".into(),
                    },
                    StagedWorkspaceEdit::Write {
                        path: "new.m".into(),
                        upload: StagedWorkspaceContent {
                            stage_id: "completed-test-stage".into(),
                            content: identity(FILE),
                        },
                    },
                ],
            })
            .unwrap();
        let expected = expected.finish();
        assert_eq!(*staged.receipt_key().finish_request(), expected);
        let durable: StreamedWorkspaceReceiptKey =
            serde_json::from_slice(&serde_json::to_vec(staged.receipt_key()).unwrap()).unwrap();
        assert!(durable.matches_request(&checked).unwrap());
        let mut changed = checked.clone();
        changed.edits.swap(0, 1);
        assert!(!durable.matches_request(&changed).unwrap());
        assert_eq!(
            staged
                .finish(&mut || Err(std::io::Error::from(ErrorKind::Interrupted)))
                .await
                .unwrap_err()
                .kind(),
            ErrorKind::Interrupted,
        );
        assert!(harness.finish_requests.lock().unwrap().is_empty());
        harness.lose_finish_reply.store(true, Ordering::SeqCst);
        let published = staged.finish(&mut || Ok(())).await.unwrap();
        assert!(matches!(
            &published,
            WorkspacePublicationOutcome::Published { .. }
        ));
        assert_eq!(
            durable
                .lookup(&provider, &checked, &mut || Ok(()))
                .await
                .unwrap(),
            Some(published)
        );
        assert_eq!(
            *harness.finish_requests.lock().unwrap(),
            [
                ("publication/finish".to_owned(), expected),
                ("publication/lookup".to_owned(), expected),
                ("publication/lookup".to_owned(), expected),
            ]
        );
    });
}
