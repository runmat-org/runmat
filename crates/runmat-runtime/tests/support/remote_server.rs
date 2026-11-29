//! In-process fake of the RunMat server workspace API, shared by the
//! filesystem provider and remote location tests.
use axum::extract::{Query, State};
use axum::http::StatusCode;
use axum::routing::{delete, get, post, put};
use axum::{Json, Router};
use serde::Deserialize;
use std::collections::HashMap;
use std::ffi::OsString;
use std::net::TcpListener as StdTcpListener;
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Mutex};
use tempfile::tempdir;
use tempfile::TempDir;
use tokio::net::TcpListener as TokioTcpListener;
use tokio::runtime::Runtime;

pub(super) struct RemoteTestServer {
    addr: String,
    _temp: TempDir,
    runtime: Runtime,
}

impl RemoteTestServer {
    pub fn spawn() -> Self {
        Self::serve(|fs| fs)
    }

    /// The workspace API under `/v1/projects/{project_id}`, plus the
    /// project lookup `/v1/orgs/resolve/{org}/projects/{project}`, which
    /// knows one project.
    #[allow(dead_code)]
    pub fn spawn_project(
        org: &'static str,
        project: &'static str,
        project_id: &'static str,
    ) -> Self {
        Self::serve(move |fs| Self::project_router(fs, org, project, project_id))
    }

    fn project_router(
        fs: Router,
        org: &'static str,
        project: &'static str,
        project_id: &'static str,
    ) -> Router {
        Router::new()
            .nest(&format!("/v1/projects/{project_id}"), fs)
            .route(
                "/v1/orgs/resolve/:org/projects/:project",
                get(
                    move |axum::extract::Path((o, p)): axum::extract::Path<(String, String)>| async move {
                        if o == org && p == project {
                            Ok(Json(serde_json::json!({ "id": project_id, "slug": project })))
                        } else {
                            Err(StatusCode::NOT_FOUND)
                        }
                    },
                ),
            )
    }

    /// The project server on a fixed address, answering cross-origin
    /// requests from any page (CORS), for browser tests.
    #[allow(dead_code)]
    pub fn spawn_project_for_browsers(
        bind: &str,
        org: &'static str,
        project: &'static str,
        project_id: &'static str,
    ) -> Self {
        Self::serve_on(bind, true, move |fs| {
            Self::project_router(fs, org, project, project_id)
        })
    }

    fn serve(wrap: impl FnOnce(Router) -> Router) -> Self {
        Self::serve_on("127.0.0.1:0", false, wrap)
    }

    fn serve_on(bind: &str, cors: bool, wrap: impl FnOnce(Router) -> Router) -> Self {
        let temp = tempdir().expect("tempdir");
        let std_listener = StdTcpListener::bind(bind).unwrap();
        std_listener.set_nonblocking(true).expect("nonblocking");
        let addr = std_listener.local_addr().unwrap();
        let harness = Harness::new(temp.path().to_path_buf(), format!("http://{addr}"));
        let fs_router = Router::new()
            .route("/fs/metadata", get(metadata_handler))
            .route("/fs/canonicalize", get(canonicalize_handler))
            .route("/fs/dir", get(read_dir_handler).delete(delete_dir_handler))
            .route("/fs/read", get(read_handler))
            .route("/fs/write", put(write_handler))
            .route("/fs/mkdir", post(mkdir_handler))
            .route("/fs/file", delete(delete_file_handler))
            .route("/fs/rename", post(rename_handler))
            .route("/fs/upload-session/start", post(session_start_handler))
            .route("/fs/upload-session/chunks", post(session_chunks_handler))
            .route(
                "/fs/upload-session/complete",
                post(session_complete_handler),
            )
            .with_state(harness.clone());
        // Chunk targets are absolute URLs outside the workspace API, as the
        // server's presigned blob URLs are.
        let mut router = wrap(fs_router).merge(
            Router::new()
                .route("/upload-blob/:session/:index", put(blob_handler))
                .with_state(harness),
        );
        if cors {
            router = router.layer(axum::middleware::from_fn(allow_any_origin));
        }
        let runtime = Runtime::new().expect("runtime");
        runtime.spawn(async move {
            let listener = TokioTcpListener::from_std(std_listener).unwrap();
            axum::serve(listener, router.into_make_service())
                .await
                .unwrap();
        });
        Self {
            addr: format!("http://{}", addr),
            _temp: temp,
            runtime,
        }
    }

    pub fn base_url(&self) -> String {
        self.addr.clone()
    }

    pub fn shutdown(self) {
        self.runtime.shutdown_background();
    }
}

/// Answer preflight requests and allow every origin, method and header, as
/// a server deployed for browser clients does.
async fn allow_any_origin(
    request: axum::extract::Request,
    next: axum::middleware::Next,
) -> axum::response::Response {
    use axum::http::{header, HeaderValue, Method};
    let mut response = if request.method() == Method::OPTIONS {
        axum::response::Response::new(axum::body::Body::empty())
    } else {
        next.run(request).await
    };
    let headers = response.headers_mut();
    let any = HeaderValue::from_static("*");
    headers.insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, any.clone());
    headers.insert(header::ACCESS_CONTROL_ALLOW_HEADERS, any.clone());
    headers.insert(header::ACCESS_CONTROL_EXPOSE_HEADERS, any);
    headers.insert(
        header::ACCESS_CONTROL_ALLOW_METHODS,
        HeaderValue::from_static("GET, PUT, POST, DELETE, HEAD, OPTIONS"),
    );
    response
}

type SessionChunks = HashMap<(String, usize), Vec<u8>>;

#[derive(Clone)]
struct Harness {
    root: Arc<PathBuf>,
    addr: Arc<String>,
    // Upload-session chunks by (session, chunk index); nothing is visible
    // in the workspace until complete.
    chunks: Arc<Mutex<SessionChunks>>,
}

impl Harness {
    fn new(root: PathBuf, addr: String) -> Self {
        let root = std::fs::canonicalize(&root).unwrap_or(root);
        Self {
            root: Arc::new(root),
            addr: Arc::new(addr),
            chunks: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    fn resolve(&self, remote: &str) -> PathBuf {
        let mut segments: Vec<OsString> = Vec::new();
        let portable_path = remote.replace('\\', "/");
        for component in Path::new(&portable_path).components() {
            match component {
                Component::Prefix(_) | Component::RootDir | Component::CurDir => {}
                Component::ParentDir => {
                    segments.pop();
                }
                Component::Normal(segment) => segments.push(segment.to_os_string()),
            }
        }
        let mut target = (*self.root).clone();
        for segment in segments {
            target.push(segment);
        }
        target
    }

    fn virtualize(&self, real: &Path) -> String {
        let relative = real.strip_prefix(&*self.root).unwrap_or(Path::new(""));
        if relative.as_os_str().is_empty() {
            "/".to_string()
        } else {
            format!("/{}", relative.to_string_lossy().replace('\\', "/"))
        }
    }
}

#[test]
fn test_server_paths_remain_inside_the_temporary_root() {
    let temp = tempdir().expect("tempdir");
    let harness = Harness::new(temp.path().to_path_buf(), String::new());
    assert_eq!(
        harness.resolve("/reports/../../outside.txt"),
        harness.root.join("outside.txt")
    );
    assert_eq!(
        harness.resolve("reports\\nested\\..\\result.txt"),
        harness.root.join("reports").join("result.txt")
    );
}

#[derive(Deserialize)]
struct PathParams {
    path: String,
    offset: Option<u64>,
    length: Option<usize>,
    truncate: Option<String>,
    recursive: Option<String>,
}

#[derive(Deserialize)]
struct MkdirRequest {
    path: String,
    recursive: bool,
}

#[derive(Deserialize)]
struct RenameRequest {
    from: String,
    to: String,
}

async fn metadata_handler(
    State(harness): State<Harness>,
    Query(params): Query<PathParams>,
) -> Result<Json<serde_json::Value>, StatusCode> {
    let real = harness.resolve(&params.path);
    let stats = std::fs::metadata(&real).map_err(|_| StatusCode::NOT_FOUND)?;
    // Files carry a content hash, as the server's metadata does.
    let hash = (!stats.is_dir())
        .then(|| std::fs::read(&real).ok())
        .flatten()
        .map(|bytes| {
            use std::hash::{Hash, Hasher};
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            bytes.hash(&mut hasher);
            format!("{:016x}", hasher.finish())
        });
    Ok(Json(serde_json::json!({
        "fileType": if stats.is_dir() { "dir" } else { "file" },
        "len": stats.len(),
        "hash": hash,
        "modified": stats.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map(|d| d.as_secs()),
        "readonly": stats.permissions().readonly()
    })))
}

async fn read_dir_handler(
    State(harness): State<Harness>,
    Query(params): Query<PathParams>,
) -> Result<Json<Vec<serde_json::Value>>, StatusCode> {
    let read_dir =
        std::fs::read_dir(harness.resolve(&params.path)).map_err(|_| StatusCode::NOT_FOUND)?;
    let mut entries = Vec::new();
    for entry in read_dir {
        let entry = entry.map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;
        let path = entry.path();
        let stats = entry
            .metadata()
            .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;
        entries.push(serde_json::json!({
            "path": harness.virtualize(&path),
            "fileName": entry.file_name().to_string_lossy(),
            "fileType": if stats.is_dir() { "dir" } else { "file" }
        }));
    }
    Ok(Json(entries))
}

async fn canonicalize_handler(
    State(harness): State<Harness>,
    Query(params): Query<PathParams>,
) -> Result<Json<serde_json::Value>, StatusCode> {
    let path =
        std::fs::canonicalize(harness.resolve(&params.path)).map_err(|_| StatusCode::NOT_FOUND)?;
    Ok(Json(serde_json::json!({
        "path": harness.virtualize(&path)
    })))
}

async fn read_handler(
    State(harness): State<Harness>,
    Query(params): Query<PathParams>,
) -> (axum::http::HeaderMap, Vec<u8>) {
    let mut data = std::fs::read(harness.resolve(&params.path)).unwrap();
    let offset = params.offset.unwrap_or(0) as usize;
    let length = params.length.unwrap_or(data.len().saturating_sub(offset));
    let end = std::cmp::min(offset + length, data.len());
    data = data[offset..end].to_vec();
    (axum::http::HeaderMap::new(), data)
}

async fn write_handler(
    State(harness): State<Harness>,
    Query(params): Query<PathParams>,
    body: axum::body::Bytes,
) -> StatusCode {
    let target = harness.resolve(&params.path);
    if let Some(parent) = target.parent() {
        std::fs::create_dir_all(parent).unwrap();
    }
    let truncate = params.truncate.as_deref() == Some("true");
    let mut data = if truncate || !target.exists() {
        Vec::new()
    } else {
        std::fs::read(&target).unwrap()
    };
    let offset = params.offset.unwrap_or(0) as usize;
    let required = offset + body.len();
    if required > data.len() {
        data.resize(required, 0);
    }
    data[offset..offset + body.len()].copy_from_slice(&body);
    std::fs::write(target, data).unwrap();
    StatusCode::NO_CONTENT
}

async fn mkdir_handler(
    State(harness): State<Harness>,
    Json(payload): Json<MkdirRequest>,
) -> StatusCode {
    let target = harness.resolve(&payload.path);
    if payload.recursive {
        std::fs::create_dir_all(target).unwrap();
    } else {
        std::fs::create_dir(target).unwrap();
    }
    StatusCode::NO_CONTENT
}

async fn delete_dir_handler(
    State(harness): State<Harness>,
    Query(params): Query<PathParams>,
) -> StatusCode {
    let target = harness.resolve(&params.path);
    let recursive = params.recursive.as_deref() == Some("true");
    let result = if recursive {
        std::fs::remove_dir_all(target)
    } else {
        std::fs::remove_dir(target)
    };
    match result {
        Ok(()) => StatusCode::NO_CONTENT,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => StatusCode::NOT_FOUND,
        Err(_) => StatusCode::INTERNAL_SERVER_ERROR,
    }
}

async fn delete_file_handler(
    State(harness): State<Harness>,
    Query(params): Query<PathParams>,
) -> StatusCode {
    let target = harness.resolve(&params.path);
    let _ = std::fs::remove_file(target);
    StatusCode::NO_CONTENT
}

async fn rename_handler(
    State(harness): State<Harness>,
    Json(payload): Json<RenameRequest>,
) -> StatusCode {
    let source = harness.resolve(&payload.from);
    let target = harness.resolve(&payload.to);
    if !source.exists() {
        return StatusCode::NOT_FOUND;
    }
    if let Some(parent) = target.parent() {
        if std::fs::create_dir_all(parent).is_err() {
            return StatusCode::INTERNAL_SERVER_ERROR;
        }
    }
    match std::fs::rename(source, target) {
        Ok(()) => StatusCode::NO_CONTENT,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => StatusCode::NOT_FOUND,
        Err(_) => StatusCode::INTERNAL_SERVER_ERROR,
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct SessionStartRequest {
    path: String,
}

async fn session_start_handler(
    State(harness): State<Harness>,
    Json(payload): Json<SessionStartRequest>,
) -> Json<serde_json::Value> {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let _ = harness.resolve(&payload.path);
    Json(serde_json::json!({
        "sessionId": format!("s{nanos}"),
        "blobKey": format!("blob-{nanos}"),
        "chunkSizeBytes": 1024 * 1024,
    }))
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ChunkDescriptor {
    chunk_index: usize,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct SessionChunksRequest {
    session_id: String,
    chunks: Vec<ChunkDescriptor>,
}

async fn session_chunks_handler(
    State(harness): State<Harness>,
    Json(payload): Json<SessionChunksRequest>,
) -> Json<serde_json::Value> {
    let targets: Vec<serde_json::Value> = payload
        .chunks
        .iter()
        .map(|chunk| {
            serde_json::json!({
                "chunkIndex": chunk.chunk_index,
                "method": "PUT",
                "uploadUrl": format!(
                    "{}/upload-blob/{}/{}",
                    harness.addr, payload.session_id, chunk.chunk_index
                ),
                "headers": {},
            })
        })
        .collect();
    Json(serde_json::json!({ "targets": targets }))
}

async fn blob_handler(
    State(harness): State<Harness>,
    axum::extract::Path((session, index)): axum::extract::Path<(String, usize)>,
    body: axum::body::Bytes,
) -> StatusCode {
    harness
        .chunks
        .lock()
        .unwrap()
        .insert((session, index), body.to_vec());
    StatusCode::OK
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct SessionCompleteRequest {
    path: String,
    session_id: String,
    chunk_count: usize,
}

async fn session_complete_handler(
    State(harness): State<Harness>,
    Json(payload): Json<SessionCompleteRequest>,
) -> Result<Json<serde_json::Value>, StatusCode> {
    let mut chunks = harness.chunks.lock().unwrap();
    let mut data = Vec::new();
    for index in 0..payload.chunk_count {
        let chunk = chunks
            .remove(&(payload.session_id.clone(), index))
            .ok_or(StatusCode::CONFLICT)?;
        data.extend_from_slice(&chunk);
    }
    let target = harness.resolve(&payload.path);
    if let Some(parent) = target.parent() {
        std::fs::create_dir_all(parent).unwrap();
    }
    std::fs::write(target, data).unwrap();
    Ok(Json(serde_json::json!({ "version_id": "v1" })))
}
