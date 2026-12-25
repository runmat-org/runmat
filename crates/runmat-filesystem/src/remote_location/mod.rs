//! Remote locations for file functions.
//!
//! A file name such as `s3://bucket/data/a.csv` names an object in remote
//! storage. Every path-taking entry point of this crate asks [`route`] first:
//! a remote location selects the backend provider for its scheme and
//! authority, and is treated as absolute (it never joins the current folder).
//! File functions therefore read and write remote locations through the same
//! calls they use for local files, with no per-function code.
//!
//! Layout:
//! - this module: URL grammar ([`RemoteLocation`]), the routing switch and the
//!   backend cache;
//! - [`credentials`]: settings resolution from the documented environment
//!   variables, with a host override map;
//! - `object_store`: one provider for every object store (`s3://`, `gs://`,
//!   `wasbs://`, `hdfs://`), over one storage operator per bucket;
//! - `server_project`: `runmat-server://org/project/path`, over the RunMat
//!   server workspace client ([`crate::RemoteFsProvider`]);
//! - `browser`: `s3://`, `gs://`, `wasbs://` and `hdfs://` in the browser,
//!   over the services' REST APIs (server-signed URLs, a SAS token, WebHDFS);
//! - `web`: `https://` object URLs (mapped onto `s3://` and `wasbs://`) and
//!   read-only internet locations (native: the `opendal` HTTP service;
//!   browser: `HEAD` and ranged `GET`).

#[cfg(any(test, target_arch = "wasm32"))]
mod browser;
#[cfg(any(test, feature = "test-contract"))]
#[doc(hidden)]
pub mod contract;
pub mod credentials;
#[cfg(not(target_arch = "wasm32"))]
mod object_store;
mod objects;
mod server_project;
mod web;

use std::fmt;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use crate::FsProvider;

/// Storage scheme of a remote location.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RemoteScheme {
    /// `s3://bucket/key`
    S3,
    /// `gs://bucket/key`
    Gs,
    /// `wasbs://container@account/key` (HTTPS) and `wasb://` (HTTP).
    Wasbs { secure: bool },
    /// `hdfs:/path`, `hdfs:///path`, `hdfs://host[:port]/path`
    Hdfs,
    /// `runmat-server://org/project/path`
    RunmatServer,
    /// `https://host[:port]/path` (and `http://`) on the internet: read only,
    /// no listing. Object URLs of `s3://` and `wasbs://` storage map to those
    /// schemes instead (see [`RemoteLocation::parse`]).
    Web { secure: bool },
}

impl RemoteScheme {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::S3 => "s3",
            Self::Gs => "gs",
            Self::Wasbs { secure: true } => "wasbs",
            Self::Wasbs { secure: false } => "wasb",
            Self::Hdfs => "hdfs",
            Self::RunmatServer => "runmat-server",
            Self::Web { secure: true } => "https",
            Self::Web { secure: false } => "http",
        }
    }
}

/// One parsed remote location. `authority` is the bucket (`s3`, `gs`),
/// `container@account[.host]` (`wasbs`), `host[:port]` or empty (`hdfs`), or
/// `org/project` (`runmat-server`). `key` has no leading `/`; an empty key
/// names the root of the bucket, container, file system or project.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct RemoteLocation {
    pub scheme: RemoteScheme,
    pub authority: String,
    pub key: String,
}

impl RemoteLocation {
    /// Parse a remote location. `Ok(None)` means the text is not a remote
    /// location (a local path or another URL scheme).
    ///
    /// `https://` (and `http://`) URLs are remote locations too:
    /// - S3 object URLs, virtual-host style
    ///   (`https://bucket.s3.region.amazonaws.com/key`, also `bucket.s3.amazonaws.com`
    ///   and `bucket.s3-region.amazonaws.com`) and path style
    ///   (`https://s3.region.amazonaws.com/bucket/key`), are `s3://bucket/key`;
    ///   the region in the host is used when no region setting is set;
    /// - Azure Blob URLs (`https://account.blob.core.windows.net/container/key`,
    ///   and the other clouds' `*.blob.core.*` hosts) are
    ///   `wasbs://container@account.blob.core.windows.net/key` (`wasb://` for
    ///   `http://`);
    /// - every other `http(s)://` URL is an internet location
    ///   ([`RemoteScheme::Web`]): read only.
    pub fn parse(text: &str) -> io::Result<Option<Self>> {
        let Some((scheme_text, rest)) = text.split_once(':') else {
            return Ok(None);
        };
        let scheme = match scheme_text.to_ascii_lowercase().as_str() {
            "https" => return web::parse(text, rest, true).map(Some),
            "http" => return web::parse(text, rest, false).map(Some),
            "s3" => RemoteScheme::S3,
            "gs" => RemoteScheme::Gs,
            "wasbs" => RemoteScheme::Wasbs { secure: true },
            "wasb" => RemoteScheme::Wasbs { secure: false },
            "hdfs" => RemoteScheme::Hdfs,
            "runmat-server" => RemoteScheme::RunmatServer,
            _ => return Ok(None),
        };
        let invalid = |reason: &str| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("invalid remote location '{text}': {reason}"),
            )
        };
        if text.contains(['?', '#', '\\', '\0']) {
            return Err(invalid("'?', '#' and '\\' are not allowed"));
        }
        let (authority, path) = if let Some(after) = rest.strip_prefix("//") {
            match after.find('/') {
                Some(index) => (after[..index].to_string(), &after[index..]),
                None => (after.to_string(), ""),
            }
        } else if scheme == RemoteScheme::Hdfs && rest.starts_with('/') {
            // hdfs:/path: the default name node.
            (String::new(), rest)
        } else {
            return Err(invalid("expected '//' after the scheme"));
        };
        let mut authority = authority;
        let mut key = normalize_key(path).map_err(invalid)?;
        match scheme {
            RemoteScheme::S3 | RemoteScheme::Gs => {
                if authority.is_empty() {
                    return Err(invalid("the bucket name is missing"));
                }
            }
            RemoteScheme::Wasbs { .. } => {
                let Some((container, account)) = authority.split_once('@') else {
                    return Err(invalid("expected wasbs://container@account/path"));
                };
                if container.is_empty() || account.is_empty() {
                    return Err(invalid("expected wasbs://container@account/path"));
                }
            }
            RemoteScheme::Hdfs => {}
            RemoteScheme::Web { .. } => unreachable!("web URLs parse in web::parse"),
            RemoteScheme::RunmatServer => {
                // runmat-server://org/project/path: the project is the first
                // path segment.
                if authority.is_empty() {
                    return Err(invalid("expected runmat-server://org/project/path"));
                }
                let (project, rest) = match key.split_once('/') {
                    Some((project, rest)) => (project.to_string(), rest.to_string()),
                    None => (key.clone(), String::new()),
                };
                if project.is_empty() {
                    return Err(invalid("expected runmat-server://org/project/path"));
                }
                authority = format!("{authority}/{project}");
                key = rest;
            }
        }
        Ok(Some(Self {
            scheme,
            authority,
            key,
        }))
    }

    /// Parse a path that may hold a remote location.
    pub fn from_path(path: &Path) -> io::Result<Option<Self>> {
        match path.to_str() {
            Some(text) => Self::parse(text),
            None => Ok(None),
        }
    }

    /// The location with another key under the same authority.
    pub fn with_key(&self, key: impl Into<String>) -> Self {
        Self {
            scheme: self.scheme,
            authority: self.authority.clone(),
            key: key.into(),
        }
    }

    /// The location as a path, in canonical spelling.
    pub fn to_path(&self) -> PathBuf {
        PathBuf::from(self.to_string())
    }
}

impl fmt::Display for RemoteLocation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}://{}/{}",
            self.scheme.as_str(),
            self.authority,
            self.key
        )
    }
}

/// Resolve `.` and `..` segments and empty segments. Returns the key without
/// a leading `/`; a trailing `/` is dropped (folders are prefixes).
fn normalize_key(path: &str) -> Result<String, &'static str> {
    let mut parts: Vec<&str> = Vec::new();
    for part in path.split('/') {
        match part {
            "" | "." => {}
            ".." => {
                if parts.pop().is_none() {
                    return Err("'..' leaves the root");
                }
            }
            other => parts.push(other),
        }
    }
    Ok(parts.join("/"))
}

/// Whether a path names a remote location (whether or not it is valid).
pub fn is_remote_location(path: &Path) -> bool {
    path.to_str().is_some_and(|text| {
        text.split_once(':').is_some_and(|(scheme, _)| {
            matches!(
                scheme.to_ascii_lowercase().as_str(),
                "s3" | "gs" | "wasbs" | "wasb" | "hdfs" | "runmat-server" | "http" | "https"
            )
        })
    })
}

static ENABLED: AtomicBool = AtomicBool::new(true);

/// Hosts that must not reach remote storage (for example a sandboxed
/// server worker) turn routing off; remote locations then fail with
/// `PermissionDenied`. Routing is on by default.
pub fn set_remote_locations_enabled(enabled: bool) {
    ENABLED.store(enabled, Ordering::SeqCst);
}

pub fn remote_locations_enabled() -> bool {
    ENABLED.load(Ordering::SeqCst)
        && credentials::setting("RUNMAT_REMOTE_LOCATIONS")
            .is_none_or(|value| !matches!(value.as_str(), "0" | "off" | "false"))
}

type NetworkRefused = fn() -> bool;
static NETWORK_REFUSED: std::sync::OnceLock<NetworkRefused> = std::sync::OnceLock::new();

/// Installs the runtime's answer to whether the running code may not use the network. The first
/// installed answer stays.
pub fn register_network_refusal(refused: fn() -> bool) {
    let _ = NETWORK_REFUSED.set(refused);
}

fn network_refused() -> bool {
    NETWORK_REFUSED.get().is_some_and(|refused| refused())
}

const NETWORK_REFUSAL: &str = "it uses the network, which this run isn't allowed to do";

fn denied(location: &RemoteLocation, reason: &str) -> io::Error {
    io::Error::new(
        io::ErrorKind::PermissionDenied,
        format!("remote location '{location}' is not available: {reason}"),
    )
}

/// Select the backend provider for a remote location. `None` means `path`
/// is not a remote location and the caller keeps its selected provider.
/// A selected invocation filesystem (a sandboxed or attenuated run) never
/// reaches remote storage.
pub fn route(path: &Path) -> Option<io::Result<(Arc<dyn FsProvider>, PathBuf)>> {
    let location = match RemoteLocation::from_path(path) {
        Ok(Some(location)) => location,
        Ok(None) => return None,
        Err(err) => return Some(Err(err)),
    };
    Some(route_location(&location))
}

fn route_location(location: &RemoteLocation) -> io::Result<(Arc<dyn FsProvider>, PathBuf)> {
    if !remote_locations_enabled() {
        return Err(denied(
            location,
            "remote locations are turned off on this host",
        ));
    }
    if network_refused() {
        return Err(denied(location, NETWORK_REFUSAL));
    }
    if crate::invocation::snapshot().is_some() || crate::captured_read::snapshot().is_some() {
        // A pinned run reads a remote location only when its input
        // inventory lists it; the read goes through the run's read-only
        // view, which checks the recorded version.
        if let Some(provider) = crate::captured_read::pinned_remote_input(&location.to_path()) {
            return Ok((provider, location.to_path()));
        }
        return Err(denied(
            location,
            "this run reads only the files it was given. Save the data as a file in the project and read that file",
        ));
    }
    backend_for(location).map(|provider| (provider, location.to_path()))
}

/// The backend of a remote location that a pinned input inventory lists.
/// The inventory entry is the grant: the caller reads only the recorded
/// version of a listed object, so no captured-scope check applies here.
pub(crate) fn pinned_backend(path: &Path) -> Option<io::Result<Arc<dyn FsProvider>>> {
    let location = match RemoteLocation::from_path(path) {
        Ok(Some(location)) => location,
        Ok(None) => return None,
        Err(err) => return Some(Err(err)),
    };
    if !remote_locations_enabled() {
        return Some(Err(denied(
            &location,
            "remote locations are turned off on this host",
        )));
    }
    if network_refused() {
        return Some(Err(denied(&location, NETWORK_REFUSAL)));
    }
    Some(backend_for(&location))
}

/// The error of a pinned read whose object no longer has the version the
/// run's inventory recorded.
pub(crate) fn changed(location: &dyn fmt::Display) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        format!("'{location}' changed after this run pinned it; run again to read the new version"),
    )
}

fn backend_for(location: &RemoteLocation) -> io::Result<Arc<dyn FsProvider>> {
    use once_cell::sync::Lazy;
    use std::collections::HashMap;
    use std::sync::Mutex;

    #[derive(Clone, PartialEq, Eq, Hash)]
    enum Key {
        #[cfg(not(target_arch = "wasm32"))]
        Object(object_store::StoreConfig),
        #[cfg(target_arch = "wasm32")]
        Signed(browser::signed::SignedBucket),
        #[cfg(target_arch = "wasm32")]
        Sas(browser::sas::SasContainer),
        #[cfg(target_arch = "wasm32")]
        WebHdfs(browser::webhdfs::WebHdfsCluster),
        #[cfg(target_arch = "wasm32")]
        Web(RemoteLocation),
        Server(server_project::ProjectKey),
    }
    static CACHE: Lazy<Mutex<HashMap<Key, Arc<dyn FsProvider>>>> =
        Lazy::new(|| Mutex::new(HashMap::new()));

    // Settings are resolved on every call so that a changed environment
    // variable takes effect; the cache key holds the resolved settings.
    let key = match location.scheme {
        RemoteScheme::RunmatServer => Key::Server(server_project::ProjectKey::resolve(location)?),
        #[cfg(not(target_arch = "wasm32"))]
        _ => Key::Object(object_store::StoreConfig::resolve(location)?),
        #[cfg(target_arch = "wasm32")]
        RemoteScheme::S3 | RemoteScheme::Gs => {
            Key::Signed(browser::signed::SignedBucket::resolve(location)?)
        }
        #[cfg(target_arch = "wasm32")]
        RemoteScheme::Wasbs { .. } => Key::Sas(browser::sas::SasContainer::resolve(location)?),
        #[cfg(target_arch = "wasm32")]
        RemoteScheme::Hdfs => Key::WebHdfs(browser::webhdfs::WebHdfsCluster::resolve(location)?),
        #[cfg(target_arch = "wasm32")]
        RemoteScheme::Web { .. } => Key::Web(location.with_key(String::new())),
    };
    if let Some(provider) = CACHE
        .lock()
        .expect("remote location cache poisoned")
        .get(&key)
    {
        return Ok(Arc::clone(provider));
    }
    // Construction may connect (HDFS) or look up a project; do it unlocked.
    let provider: Arc<dyn FsProvider> = match &key {
        #[cfg(not(target_arch = "wasm32"))]
        Key::Object(config) => Arc::new(object_store::provider(config.clone(), location.clone())?),
        Key::Server(project) => {
            Arc::new(server_project::ServerProjectProvider::new(project.clone())?)
        }
        #[cfg(target_arch = "wasm32")]
        Key::Signed(bucket) => Arc::new(objects::ObjectFsProvider::new(Arc::new(
            browser::signed::SignedObjectApi::new(bucket.clone()),
        ))),
        #[cfg(target_arch = "wasm32")]
        Key::Sas(container) => Arc::new(objects::ObjectFsProvider::new(Arc::new(
            browser::sas::SasObjectApi::new(container.clone()),
        ))),
        #[cfg(target_arch = "wasm32")]
        Key::WebHdfs(cluster) => Arc::new(objects::ObjectFsProvider::new(Arc::new(
            browser::webhdfs::WebHdfsApi::new(cluster.clone()),
        ))),
        #[cfg(target_arch = "wasm32")]
        Key::Web(origin) => Arc::new(objects::ObjectFsProvider::new(Arc::new(
            objects::ReadOnlyApi::new(browser::web::WebObjectApi::new(origin), origin.clone()),
        ))),
    };
    let mut cache = CACHE.lock().expect("remote location cache poisoned");
    Ok(Arc::clone(cache.entry(key).or_insert(provider)))
}

#[cfg(test)]
mod tests;
