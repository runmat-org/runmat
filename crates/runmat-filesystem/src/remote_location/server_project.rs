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
use std::time::UNIX_EPOCH;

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
    let (status, body) = lookup(url, key.token.clone(), &key.authority)?;
    let authority = &key.authority;
    if status == 404 {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!("the RunMat server has no project 'runmat-server://{authority}' visible to these credentials"),
        ));
    }
    if status == 401 || status == 403 {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!("the RunMat server denied access to 'runmat-server://{authority}'; set RUNMAT_API_KEY or sign in"),
        ));
    }
    if !(200..300).contains(&status) {
        return Err(io::Error::other(format!(
            "the RunMat server answered {status} for 'runmat-server://{authority}'"
        )));
    }
    let body: ProjectBody = serde_json::from_str(&body).map_err(io::Error::other)?;
    Ok(body.id)
}

fn unreachable_server(authority: &str, err: impl std::fmt::Display) -> io::Error {
    io::Error::new(
        io::ErrorKind::ConnectionRefused,
        format!("cannot reach the RunMat server for 'runmat-server://{authority}': {err}"),
    )
}

/// GET the project lookup; returns the status and body text.
#[cfg(not(target_arch = "wasm32"))]
fn lookup(url: String, token: Option<String>, authority: &str) -> io::Result<(u16, String)> {
    let authority = authority.to_owned();
    // The blocking client must not run on an async runtime thread.
    std::thread::spawn(move || -> io::Result<(u16, String)> {
        let client = reqwest::blocking::Client::builder()
            .timeout(std::time::Duration::from_secs(60))
            .build()
            .map_err(io::Error::other)?;
        let mut request = client.get(&url);
        if let Some(token) = token {
            request = request.bearer_auth(token);
        }
        let response = request
            .send()
            .map_err(|err| unreachable_server(&authority, err))?;
        let status = response.status().as_u16();
        let body = response.text().map_err(io::Error::other)?;
        Ok((status, body))
    })
    .join()
    .map_err(|_| io::Error::other("project lookup thread panicked"))?
}

/// GET the project lookup with a synchronous request, as the browser
/// workspace client does (file calls are synchronous in the worker).
#[cfg(target_arch = "wasm32")]
fn lookup(url: String, token: Option<String>, authority: &str) -> io::Result<(u16, String)> {
    let failed = |err: wasm_bindgen::JsValue| unreachable_server(authority, format!("{err:?}"));
    let xhr = web_sys::XmlHttpRequest::new().map_err(failed)?;
    xhr.open_with_async("GET", &url, false).map_err(failed)?;
    if let Some(token) = token {
        xhr.set_request_header("Authorization", &format!("Bearer {token}"))
            .map_err(failed)?;
    }
    xhr.send().map_err(failed)?;
    let status = xhr.status().map_err(failed)?;
    if status == 0 {
        return Err(unreachable_server(
            authority,
            "the request was blocked or the server is unreachable (check CORS)",
        ));
    }
    let body = xhr.response_text().map_err(failed)?.unwrap_or_default();
    Ok((status, body))
}

/// The version id that pins a project file: its content hash, else its
/// modification time and length (a sharded file's hash names its manifest,
/// not its content).
fn pinned_version(meta: &FsMetadata) -> Option<String> {
    if let Some(hash) = meta
        .hash()
        .filter(|hash| !hash.is_empty() && !RemoteFsProvider::is_manifest_hash(hash))
    {
        return Some(format!("hash:{hash}"));
    }
    let since = meta.modified()?.duration_since(UNIX_EPOCH).ok()?;
    Some(format!("mtime:{}:{}", since.as_nanos(), meta.len()))
}

impl ServerProjectProvider {
    /// Read a range of the pinned version of a project file. The workspace
    /// API has no conditional read, so the version is compared before and
    /// after the read; a changed or deleted file fails.
    fn read_pinned(
        &self,
        path: &Path,
        version: &str,
        size: u64,
        offset: u64,
        length: usize,
    ) -> io::Result<Vec<u8>> {
        if offset
            .checked_add(length as u64)
            .is_none_or(|end| end > size)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "pinned input range exceeds its recorded size",
            ));
        }
        let location = super::RemoteLocation::from_path(path)?.map_or_else(
            || path.display().to_string(),
            |location| location.to_string(),
        );
        let inner = self.inner_path(path)?;
        let unchanged = || -> io::Result<()> {
            let meta = match self.inner.live_metadata(&inner) {
                Ok(meta) => meta,
                Err(err) if err.kind() == io::ErrorKind::NotFound => {
                    return Err(super::changed(&location))
                }
                Err(err) => return Err(self.context(path, err)),
            };
            if meta.len() != size || pinned_version(&meta).as_deref() != Some(version) {
                return Err(super::changed(&location));
            }
            Ok(())
        };
        unchanged()?;
        let bytes = self
            .inner
            .read_live_range(&inner, offset, length)
            .map_err(|err| self.context(path, err))?;
        unchanged()?;
        if bytes.len() != length {
            return Err(super::changed(&location));
        }
        Ok(bytes)
    }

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

    async fn input_version(&self, path: &Path) -> io::Result<(String, u64)> {
        let meta = self.metadata(path).await?;
        if meta.is_dir() {
            return Err(io::Error::new(
                io::ErrorKind::IsADirectory,
                format!("'{}' is a folder", path.display()),
            ));
        }
        let version = pinned_version(&meta).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::Unsupported,
                format!(
                    "the server reports no content hash or modification time for '{}'",
                    path.display()
                ),
            )
        })?;
        Ok((version, meta.len()))
    }

    async fn read_version(
        &self,
        path: &Path,
        version: &str,
        size: u64,
        _snapshot: &str,
    ) -> io::Result<Vec<u8>> {
        let length = usize::try_from(size)
            .map_err(|err| io::Error::new(io::ErrorKind::InvalidInput, err))?;
        self.read_pinned(path, version, size, 0, length)
    }

    async fn read_version_range(
        &self,
        path: &Path,
        version: &str,
        size: u64,
        _snapshot: &str,
        offset: u64,
        length: usize,
    ) -> io::Result<Vec<u8>> {
        self.read_pinned(path, version, size, offset, length)
    }

    fn supports_version_range_into(&self) -> bool {
        true
    }

    fn read_version_range_into(
        &self,
        path: &Path,
        version: &str,
        size: u64,
        _snapshot: &str,
        offset: u64,
        destination: &mut [u8],
    ) -> io::Result<()> {
        let bytes = self.read_pinned(path, version, size, offset, destination.len())?;
        destination.copy_from_slice(&bytes);
        Ok(())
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
