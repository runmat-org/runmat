//! In-process fake of the RunMat server workspace API, shared by the
//! filesystem provider and remote location tests.
use axum::extract::{Query, State};
use axum::http::StatusCode;
use axum::routing::{delete, get, post, put};
use axum::{Json, Router};
use serde::Deserialize;
use std::ffi::OsString;
use std::net::TcpListener as StdTcpListener;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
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
        Self::serve(move |fs| {
            Router::new()
                .nest(&format!("/v1/projects/{project_id}"), fs)
                .route(
                    "/v1/orgs/resolve/:org/projects/:project",
                    get(
                        move |axum::extract::Path((o, p)): axum::extract::Path<(
                            String,
                            String,
                        )>| async move {
                            if o == org && p == project {
                                Ok(Json(
                                    serde_json::json!({ "id": project_id, "slug": project }),
                                ))
                            } else {
                                Err(StatusCode::NOT_FOUND)
                            }
                        },
                    ),
                )
        })
    }

    fn serve(wrap: impl FnOnce(Router) -> Router) -> Self {
        let temp = tempdir().expect("tempdir");
        let harness = Harness::new(temp.path().to_path_buf());
        let fs_router = Router::new()
            .route("/fs/metadata", get(metadata_handler))
            .route("/fs/canonicalize", get(canonicalize_handler))
            .route("/fs/dir", get(read_dir_handler).delete(delete_dir_handler))
            .route("/fs/read", get(read_handler))
            .route("/fs/write", put(write_handler))
            .route("/fs/mkdir", post(mkdir_handler))
            .route("/fs/file", delete(delete_file_handler))
            .route("/fs/rename", post(rename_handler))
            .with_state(harness);
        let router = wrap(fs_router);
        let std_listener = StdTcpListener::bind("127.0.0.1:0").unwrap();
        std_listener.set_nonblocking(true).expect("nonblocking");
        let addr = std_listener.local_addr().unwrap();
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

#[derive(Clone)]
struct Harness {
    root: Arc<PathBuf>,
}

impl Harness {
    fn new(root: PathBuf) -> Self {
        let root = std::fs::canonicalize(&root).unwrap_or(root);
        Self {
            root: Arc::new(root),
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
    let harness = Harness::new(temp.path().to_path_buf());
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
    let stats =
        std::fs::metadata(harness.resolve(&params.path)).map_err(|_| StatusCode::NOT_FOUND)?;
    Ok(Json(serde_json::json!({
        "fileType": if stats.is_dir() { "dir" } else { "file" },
        "len": stats.len(),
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
