//! `runmat-server://org/project/path`: a file in a RunMat server project.
//!
//! The org and project are slugs (or ids). The provider resolves them once
//! with `GET /v1/orgs/resolve/{org}/projects/{project}` and then serves the
//! project's files through the RunMat workspace client
//! ([`crate::RemoteFsProvider`]), the same client the CLI's `runmat fs`
//! commands use. The server is `RUNMAT_SERVER_URL` (default
//! `https://api.runmat.com`) and the credential is `RUNMAT_API_KEY`; a host
//! that holds a signed-in session sets both with
//! [`super::credentials::set_remote_setting`].

use std::io;
use std::path::{Path, PathBuf};

use async_trait::async_trait;

use super::credentials::setting;
use super::RemoteLocation;
use crate::{
    DirEntry, FileHandle, FsMetadata, FsProvider, OpenFlags, RemoteFsConfig, RemoteFsProvider,
};

const DEFAULT_SERVER_URL: &str = "https://api.runmat.com";

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ProjectKey {
    server_url: String,
    token: Option<String>,
    /// `org/project` as written in the location.
    authority: String,
}

impl ProjectKey {
    pub fn resolve(location: &RemoteLocation) -> io::Result<Self> {
        let server_url = setting("RUNMAT_SERVER_URL")
            .unwrap_or_else(|| DEFAULT_SERVER_URL.to_string())
            .trim_end_matches('/')
            .to_string();
        Ok(Self {
            server_url,
            token: setting("RUNMAT_API_KEY"),
            authority: location.authority.clone(),
        })
    }
}

pub struct ServerProjectProvider {
    authority: String,
    inner: RemoteFsProvider,
}

#[derive(serde::Deserialize)]
struct ProjectBody {
    id: String,
}

fn project_id(key: &ProjectKey) -> io::Result<String> {
    let (org, project) = key
        .authority
        .split_once('/')
        .expect("validated org/project");
    if uuid::Uuid::parse_str(project).is_ok() {
        return Ok(project.to_string());
    }
    let encode =
        |text: &str| url::form_urlencoded::byte_serialize(text.as_bytes()).collect::<String>();
    let url = format!(
        "{}/v1/orgs/resolve/{}/projects/{}",
        key.server_url,
        encode(org),
        encode(project)
    );
    let token = key.token.clone();
    let authority = key.authority.clone();
    // The blocking client must not run on an async runtime thread.
    std::thread::spawn(move || -> io::Result<String> {
        let client = reqwest::blocking::Client::builder()
            .timeout(std::time::Duration::from_secs(60))
            .build()
            .map_err(io::Error::other)?;
        let mut request = client.get(&url);
        if let Some(token) = token {
            request = request.bearer_auth(token);
        }
        let response = request.send().map_err(|err| {
            io::Error::new(
                io::ErrorKind::ConnectionRefused,
                format!("cannot reach the RunMat server for 'runmat-server://{authority}': {err}"),
            )
        })?;
        let status = response.status();
        if status == reqwest::StatusCode::NOT_FOUND {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("the RunMat server has no project 'runmat-server://{authority}' visible to these credentials"),
            ));
        }
        if status == reqwest::StatusCode::UNAUTHORIZED || status == reqwest::StatusCode::FORBIDDEN {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!("the RunMat server denied access to 'runmat-server://{authority}'; set RUNMAT_API_KEY or sign in"),
            ));
        }
        if !status.is_success() {
            return Err(io::Error::other(format!(
                "the RunMat server answered {status} for 'runmat-server://{authority}'"
            )));
        }
        let body: ProjectBody = response.json().map_err(io::Error::other)?;
        Ok(body.id)
    })
    .join()
    .map_err(|_| io::Error::other("project lookup thread panicked"))?
}

impl ServerProjectProvider {
    pub fn new(key: ProjectKey) -> io::Result<Self> {
        let id = project_id(&key)?;
        let inner = RemoteFsProvider::new(RemoteFsConfig {
            base_url: format!("{}/v1/projects/{id}", key.server_url),
            auth_token: key.token.clone(),
            ..RemoteFsConfig::default()
        })?;
        Ok(Self {
            authority: key.authority,
            inner,
        })
    }

    /// The project path of a location: `/` plus its key.
    fn inner_path(&self, path: &Path) -> io::Result<PathBuf> {
        let location = RemoteLocation::from_path(path)?
            .filter(|location| location.authority == self.authority)
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!(
                        "'{}' is not in runmat-server://{}",
                        path.display(),
                        self.authority
                    ),
                )
            })?;
        Ok(PathBuf::from(format!("/{}", location.key)))
    }

    /// The location of a project path.
    fn outer_path(&self, inner: &Path) -> PathBuf {
        let key = inner.to_string_lossy();
        PathBuf::from(format!(
            "runmat-server://{}/{}",
            self.authority,
            key.trim_start_matches('/')
        ))
    }

    fn context(&self, path: &Path, err: io::Error) -> io::Error {
        io::Error::new(err.kind(), format!("'{}': {err}", path.display()))
    }
}

#[async_trait(?Send)]
impl FsProvider for ServerProjectProvider {
    fn path_namespace(&self) -> crate::FsPathNamespace {
        crate::FsPathNamespace::VirtualRooted
    }

    fn open(&self, path: &Path, flags: &OpenFlags) -> io::Result<Box<dyn FileHandle>> {
        let inner = self.inner_path(path)?;
        self.inner
            .open(&inner, flags)
            .map_err(|err| self.context(path, err))
    }

    fn begin_staged_replace(
        &self,
        resolved_absolute_destination: &Path,
    ) -> io::Result<Option<Box<dyn crate::FsStagedOutput>>> {
        let inner = self.inner_path(resolved_absolute_destination)?;
        self.inner
            .begin_staged_replace(&inner)
            .map_err(|err| self.context(resolved_absolute_destination, err))
    }

    async fn read(&self, path: &Path) -> io::Result<Vec<u8>> {
        let inner = self.inner_path(path)?;
        self.inner
            .read(&inner)
            .await
            .map_err(|err| self.context(path, err))
    }

    async fn write(&self, path: &Path, data: &[u8]) -> io::Result<()> {
        let inner = self.inner_path(path)?;
        self.inner
            .write(&inner, data)
            .await
            .map_err(|err| self.context(path, err))
    }

    async fn remove_file(&self, path: &Path) -> io::Result<()> {
        let inner = self.inner_path(path)?;
        self.inner
            .remove_file(&inner)
            .await
            .map_err(|err| self.context(path, err))
    }

    async fn metadata(&self, path: &Path) -> io::Result<FsMetadata> {
        let inner = self.inner_path(path)?;
        self.inner
            .metadata(&inner)
            .await
            .map_err(|err| self.context(path, err))
    }

    async fn symlink_metadata(&self, path: &Path) -> io::Result<FsMetadata> {
        self.metadata(path).await
    }

    async fn read_dir(&self, path: &Path) -> io::Result<Vec<DirEntry>> {
        let inner = self.inner_path(path)?;
        let entries = self
            .inner
            .read_dir(&inner)
            .await
            .map_err(|err| self.context(path, err))?;
        Ok(entries
            .into_iter()
            .map(|entry| {
                DirEntry::new(
                    self.outer_path(entry.path()),
                    entry.file_name().clone(),
                    entry.file_type(),
                )
            })
            .collect())
    }

    async fn canonicalize(&self, path: &Path) -> io::Result<PathBuf> {
        let inner = self.inner_path(path)?;
        let canonical = self
            .inner
            .canonicalize(&inner)
            .await
            .map_err(|err| self.context(path, err))?;
        Ok(self.outer_path(&canonical))
    }

    async fn create_dir(&self, path: &Path) -> io::Result<()> {
        let inner = self.inner_path(path)?;
        self.inner
            .create_dir(&inner)
            .await
            .map_err(|err| self.context(path, err))
    }

    async fn create_dir_all(&self, path: &Path) -> io::Result<()> {
        let inner = self.inner_path(path)?;
        self.inner
            .create_dir_all(&inner)
            .await
            .map_err(|err| self.context(path, err))
    }

    async fn remove_dir(&self, path: &Path) -> io::Result<()> {
        let inner = self.inner_path(path)?;
        self.inner
            .remove_dir(&inner)
            .await
            .map_err(|err| self.context(path, err))
    }

    async fn remove_dir_all(&self, path: &Path) -> io::Result<()> {
        let inner = self.inner_path(path)?;
        self.inner
            .remove_dir_all(&inner)
            .await
            .map_err(|err| self.context(path, err))
    }

    async fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        let (inner_from, inner_to) = (self.inner_path(from)?, self.inner_path(to)?);
        self.inner
            .rename(&inner_from, &inner_to)
            .await
            .map_err(|err| self.context(from, err))
    }

    async fn set_readonly(&self, path: &Path, readonly: bool) -> io::Result<()> {
        let inner = self.inner_path(path)?;
        self.inner
            .set_readonly(&inner, readonly)
            .await
            .map_err(|err| self.context(path, err))
    }
}
