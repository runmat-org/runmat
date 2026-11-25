//! Object storage (`s3://`, `gs://`, `wasbs://`, `hdfs://`) as one provider.
//!
//! Every scheme maps to one storage operator (Apache OpenDAL) configured by
//! [`StoreConfig`]; the file semantics live here once:
//! - a folder is a key prefix: it exists when it has a marker object
//!   (`key/`) or any object below it;
//! - reads stream in ranges ([`ObjectReader`]); writes stage locally and
//!   publish with one upload (multipart above the chunk size), so readers
//!   never see a partial object;
//! - errors keep their kind (`NotFound`, `PermissionDenied`, ...) and name
//!   the location.

use std::ffi::OsString;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

use async_trait::async_trait;
use once_cell::sync::Lazy;
use opendal::{services, ErrorKind as StoreErrorKind, Operator};

use super::credentials::{first_setting, setting};
use super::{RemoteLocation, RemoteScheme};
use crate::{
    AtomicCreateResult, AtomicReplaceOutcome, DirEntry, FileHandle, FsFileType, FsMetadata,
    FsProvider, FsPublicationFailure, FsStagedOutput, OpenFlags, PublicationDurability,
};

/// Upload part size and read block size.
const CHUNK_BYTES: usize = 8 * 1024 * 1024;

/// The storage clients need an async I/O reactor. File calls arrive on
/// arbitrary threads and executors, so operations run on this runtime and the
/// caller awaits (or blocks on) the join handle.
static RUNTIME: Lazy<tokio::runtime::Runtime> = Lazy::new(|| {
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(4)
        .thread_name("runmat-remote-storage")
        .enable_all()
        .build()
        .expect("remote storage runtime")
});

async fn spawn<T: Send + 'static>(
    future: impl std::future::Future<Output = io::Result<T>> + Send + 'static,
) -> io::Result<T> {
    RUNTIME
        .spawn(future)
        .await
        .map_err(|err| io::Error::other(format!("remote storage task failed: {err}")))?
}

/// Run an operation from synchronous code (handles, construction). The
/// caller may itself be inside an executor, so wait on a channel rather than
/// a nested executor.
fn block<T: Send + 'static>(
    future: impl std::future::Future<Output = io::Result<T>> + Send + 'static,
) -> io::Result<T> {
    let (sender, receiver) = std::sync::mpsc::sync_channel(1);
    RUNTIME.spawn(async move {
        let _ = sender.send(future.await);
    });
    receiver
        .recv()
        .map_err(|_| io::Error::other("remote storage task failed"))?
}

/// Resolved settings for one bucket, container, file system or name node.
/// Equal settings share one provider.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct StoreConfig {
    scheme: RemoteScheme,
    authority: String,
    options: Vec<(&'static str, String)>,
}

impl StoreConfig {
    pub fn resolve(location: &RemoteLocation) -> io::Result<Self> {
        let mut options = Vec::new();
        let mut put = |name: &'static str, value: Option<String>| {
            if let Some(value) = value {
                options.push((name, value));
            }
        };
        match location.scheme {
            RemoteScheme::S3 => {
                put("access_key_id", setting("AWS_ACCESS_KEY_ID"));
                put("secret_access_key", setting("AWS_SECRET_ACCESS_KEY"));
                put("session_token", setting("AWS_SESSION_TOKEN"));
                put(
                    "region",
                    first_setting(&["AWS_DEFAULT_REGION", "AWS_REGION"])
                        .or_else(|| Some("us-east-1".to_string())),
                );
                put(
                    "endpoint",
                    first_setting(&["AWS_ENDPOINT_URL_S3", "AWS_ENDPOINT_URL"]),
                );
            }
            RemoteScheme::Gs => {
                put("credential_path", setting("GOOGLE_APPLICATION_CREDENTIALS"));
                put(
                    "endpoint",
                    setting("STORAGE_EMULATOR_HOST").map(|host| {
                        if host.contains("://") {
                            host
                        } else {
                            format!("http://{host}")
                        }
                    }),
                );
            }
            RemoteScheme::Wasbs { secure } => {
                put(
                    "sas_token",
                    first_setting(&["MW_WASB_SAS_TOKEN", "AZURE_STORAGE_SAS_TOKEN"]),
                );
                put(
                    "account_key",
                    first_setting(&["MW_WASB_SECRET_KEY", "AZURE_STORAGE_KEY"]),
                );
                put(
                    "connection_string",
                    setting("AZURE_STORAGE_CONNECTION_STRING"),
                );
                put("endpoint", setting("AZURE_STORAGE_BLOB_ENDPOINT"));
                if !secure {
                    options.push(("insecure", "true".into()));
                }
            }
            RemoteScheme::Hdfs => {
                let name_node = if location.authority.is_empty() {
                    default_name_node().ok_or_else(|| {
                        io::Error::new(
                            io::ErrorKind::NotFound,
                            format!(
                                "'{location}' names the default HDFS name node, but no Hadoop \
configuration sets fs.defaultFS; set HADOOP_CONF_DIR, MATLAB_HADOOP_INSTALL, HADOOP_PREFIX or \
HADOOP_HOME, or write the host as hdfs://host:port/path"
                            ),
                        )
                    })?
                } else {
                    format!("hdfs://{}", location.authority)
                };
                options.push(("name_node", name_node));
            }
            RemoteScheme::RunmatServer => unreachable!("server projects use their own provider"),
        }
        Ok(Self {
            scheme: location.scheme,
            authority: location.authority.clone(),
            options,
        })
    }

    fn option(&self, name: &str) -> Option<&str> {
        self.options
            .iter()
            .find(|(key, _)| *key == name)
            .map(|(_, value)| value.as_str())
    }

    fn operator(&self) -> io::Result<Operator> {
        let map = |err: opendal::Error| config_error(self, err);
        let operator = match self.scheme {
            RemoteScheme::S3 => {
                let mut builder = services::S3::default()
                    .bucket(&self.authority)
                    .disable_config_load()
                    .disable_ec2_metadata();
                if let Some(region) = self.option("region") {
                    builder = builder.region(region);
                }
                if let Some(endpoint) = self.option("endpoint") {
                    builder = builder.endpoint(endpoint);
                }
                match (self.option("access_key_id"), self.option("secret_access_key")) {
                    (Some(id), Some(secret)) => {
                        builder = builder.access_key_id(id).secret_access_key(secret);
                        if let Some(token) = self.option("session_token") {
                            builder = builder.session_token(token);
                        }
                    }
                    _ => builder = builder.skip_signature(),
                }
                Operator::new(builder).map_err(map)?.finish()
            }
            RemoteScheme::Gs => {
                let mut builder = services::Gcs::default()
                    .bucket(&self.authority)
                    .disable_vm_metadata()
                    .disable_config_load();
                if let Some(endpoint) = self.option("endpoint") {
                    builder = builder.endpoint(endpoint);
                }
                match self.option("credential_path") {
                    Some(path) => builder = builder.credential_path(path),
                    None => builder = builder.skip_signature(),
                }
                Operator::new(builder).map_err(map)?.finish()
            }
            RemoteScheme::Wasbs { secure } => {
                let (container, account_host) = self
                    .authority
                    .split_once('@')
                    .expect("validated container@account");
                let (account, host) = match account_host.split_once('.') {
                    Some((account, _)) => (account, account_host.to_string()),
                    None => (
                        account_host,
                        format!("{account_host}.blob.core.windows.net"),
                    ),
                };
                let mut builder = match self.option("connection_string") {
                    Some(text) => services::Azblob::from_connection_string(text).map_err(map)?,
                    None => services::Azblob::default(),
                };
                builder = builder.container(container).account_name(account);
                let endpoint = match self.option("endpoint") {
                    Some(endpoint) => Some(endpoint.to_string()),
                    None if self.option("connection_string").is_some() => None,
                    None => Some(format!(
                        "{}://{host}",
                        if secure { "https" } else { "http" }
                    )),
                };
                if let Some(endpoint) = endpoint {
                    builder = builder.endpoint(&endpoint);
                }
                if let Some(token) = self.option("sas_token") {
                    builder = builder.sas_token(token.trim_start_matches('?'));
                } else if let Some(key) = self.option("account_key") {
                    builder = builder.account_key(key);
                } else if self.option("connection_string").is_none() {
                    builder = builder.skip_signature();
                }
                Operator::new(builder).map_err(map)?.finish()
            }
            RemoteScheme::Hdfs => {
                let builder = services::HdfsNative::default()
                    .name_node(self.option("name_node").expect("resolved name node"))
                    .root("/");
                Operator::new(builder).map_err(map)?.finish()
            }
            RemoteScheme::RunmatServer => unreachable!(),
        };
        Ok(operator
            .layer(opendal::layers::RetryLayer::new().with_max_times(4))
            .layer(
                opendal::layers::TimeoutLayer::new()
                    .with_timeout(Duration::from_secs(120))
                    .with_io_timeout(Duration::from_secs(120)),
            ))
    }
}

/// `fs.defaultFS` (or the older `fs.default.name`) from `core-site.xml` in the
/// Hadoop configuration folders MATLAB documents.
fn default_name_node() -> Option<String> {
    let mut folders = Vec::new();
    if let Some(dir) = setting("HADOOP_CONF_DIR") {
        folders.push(PathBuf::from(dir));
    }
    for name in ["MATLAB_HADOOP_INSTALL", "HADOOP_PREFIX", "HADOOP_HOME"] {
        if let Some(dir) = setting(name) {
            folders.push(Path::new(&dir).join("etc").join("hadoop"));
            folders.push(Path::new(&dir).join("conf"));
        }
    }
    folders.into_iter().find_map(|folder| {
        let text = std::fs::read_to_string(folder.join("core-site.xml")).ok()?;
        ["fs.defaultFS", "fs.default.name"]
            .iter()
            .find_map(|name| hadoop_property(&text, name))
    })
}

/// The `<value>` of the `<property>` whose `<name>` is `name`.
fn hadoop_property(xml: &str, name: &str) -> Option<String> {
    xml.split("<property>").skip(1).find_map(|property| {
        let tag = |tag: &str| {
            let start = property.find(&format!("<{tag}>"))? + tag.len() + 2;
            let end = property[start..].find(&format!("</{tag}>"))? + start;
            Some(property[start..end].trim().to_string())
        };
        (tag("name")? == name).then(|| tag("value")).flatten()
    })
}

fn config_error(config: &StoreConfig, err: opendal::Error) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidInput,
        format!(
            "cannot configure {}://{}: {err}",
            config.scheme.as_str(),
            config.authority
        ),
    )
}

fn store_error(location: &RemoteLocation, err: opendal::Error) -> io::Error {
    let kind = match err.kind() {
        StoreErrorKind::NotFound => io::ErrorKind::NotFound,
        StoreErrorKind::PermissionDenied => io::ErrorKind::PermissionDenied,
        StoreErrorKind::AlreadyExists | StoreErrorKind::ConditionNotMatch => {
            io::ErrorKind::AlreadyExists
        }
        StoreErrorKind::IsADirectory => io::ErrorKind::IsADirectory,
        StoreErrorKind::NotADirectory => io::ErrorKind::NotADirectory,
        StoreErrorKind::Unsupported => io::ErrorKind::Unsupported,
        StoreErrorKind::ConfigInvalid => io::ErrorKind::InvalidInput,
        _ => io::ErrorKind::Other,
    };
    let message = match kind {
        io::ErrorKind::NotFound => format!("'{location}' was not found"),
        io::ErrorKind::PermissionDenied => format!(
            "access to '{location}' was denied; check the credentials for {}:// ({err})",
            location.scheme.as_str()
        ),
        _ => format!("'{location}': {err}"),
    };
    io::Error::new(kind, message)
}

fn parse(path: &Path) -> io::Result<RemoteLocation> {
    RemoteLocation::from_path(path)?.ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("'{}' is not a remote location", path.display()),
        )
    })
}

fn dir_key(key: &str) -> String {
    if key.is_empty() {
        String::new()
    } else {
        format!("{key}/")
    }
}

/// One provider per resolved [`StoreConfig`]; it serves full-URL paths.
pub struct ObjectStoreProvider {
    operator: Operator,
}

impl ObjectStoreProvider {
    pub fn new(config: StoreConfig) -> io::Result<Self> {
        // Building the HDFS client connects; do it on the storage runtime.
        let operator = block(async move { config.operator() })?;
        Ok(Self { operator })
    }

    fn located(&self, path: &Path) -> io::Result<(Operator, RemoteLocation)> {
        Ok((self.operator.clone(), parse(path)?))
    }

    async fn stat(&self, path: &Path) -> io::Result<FsMetadata> {
        let (op, location) = self.located(path)?;
        spawn(async move { stat_location(&op, &location).await }).await
    }

    async fn list(&self, path: &Path) -> io::Result<Vec<DirEntry>> {
        let (op, location) = self.located(path)?;
        spawn(async move {
            let prefix = dir_key(&location.key);
            let entries = op
                .list(&prefix)
                .await
                .map_err(|err| store_error(&location, err))?;
            let mut out = Vec::new();
            for entry in entries {
                let full = entry.path();
                let relative = full.strip_prefix(&prefix).unwrap_or(full);
                let is_dir = relative.ends_with('/');
                let name = relative.trim_end_matches('/');
                if name.is_empty() {
                    continue;
                }
                let child = location.with_key(format!("{prefix}{name}"));
                out.push(DirEntry::new(
                    child.to_path(),
                    OsString::from(name),
                    if is_dir {
                        FsFileType::Directory
                    } else {
                        FsFileType::File
                    },
                ));
            }
            if out.is_empty() && !location.key.is_empty() {
                // An empty listing: a missing folder, an empty folder marker,
                // or a file.
                let meta = stat_location(&op, &location).await?;
                if !meta.is_dir() {
                    return Err(io::Error::new(
                        io::ErrorKind::NotADirectory,
                        format!("'{location}' is a file, not a folder"),
                    ));
                }
            }
            Ok(out)
        })
        .await
    }
}

async fn stat_location(op: &Operator, location: &RemoteLocation) -> io::Result<FsMetadata> {
    if location.key.is_empty() {
        return Ok(FsMetadata::new(FsFileType::Directory, 0, None, false));
    }
    match op.stat(&location.key).await {
        Ok(meta) if meta.is_file() => {
            return Ok(FsMetadata::new(
                FsFileType::File,
                meta.content_length(),
                meta.last_modified().map(Into::into),
                false,
            ))
        }
        Ok(_) => return Ok(FsMetadata::new(FsFileType::Directory, 0, None, false)),
        Err(err) if err.kind() == StoreErrorKind::NotFound => {}
        Err(err) => return Err(store_error(location, err)),
    }
    // A folder: a marker object or any object under the prefix. Listing
    // decides; some services answer a stat of `prefix/` without checking.
    let prefix = dir_key(&location.key);
    let mut lister = op
        .lister_with(&prefix)
        .await
        .map_err(|err| store_error(location, err))?;
    use futures::TryStreamExt;
    let found = lister
        .try_next()
        .await
        .map_err(|err| store_error(location, err))?
        .is_some();
    if found {
        Ok(FsMetadata::new(FsFileType::Directory, 0, None, false))
    } else {
        Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!("'{location}' was not found"),
        ))
    }
}

async fn put(op: Operator, location: RemoteLocation, bytes: Vec<u8>) -> io::Result<()> {
    let err = |e| store_error(&location, e);
    // Google Cloud Storage takes a whole object (up to 5 TiB) in one media
    // upload; the other services upload large objects in parts.
    if bytes.len() <= CHUNK_BYTES || location.scheme == RemoteScheme::Gs {
        op.write(&location.key, bytes).await.map_err(err)?;
        return Ok(());
    }
    let mut writer = op
        .writer_with(&location.key)
        .chunk(CHUNK_BYTES)
        .await
        .map_err(err)?;
    for chunk in bytes.chunks(CHUNK_BYTES) {
        writer.write(chunk.to_vec()).await.map_err(err)?;
    }
    writer.close().await.map_err(err)?;
    Ok(())
}

/// Create a folder. Services without folders get an empty marker object
/// `key/`, so an empty folder is visible to listings.
async fn make_dir(op: &Operator, location: &RemoteLocation) -> io::Result<()> {
    let key = dir_key(&location.key);
    let result = if op.info().full_capability().create_dir {
        op.create_dir(&key).await
    } else {
        op.write(&key, Vec::<u8>::new()).await.map(|_| ())
    };
    result.map_err(|err| store_error(location, err))
}

fn not_a_file(location: &RemoteLocation) -> io::Error {
    io::Error::new(
        io::ErrorKind::IsADirectory,
        format!("'{location}' names a folder"),
    )
}

#[async_trait(?Send)]
impl FsProvider for ObjectStoreProvider {
    fn path_namespace(&self) -> crate::FsPathNamespace {
        crate::FsPathNamespace::VirtualRooted
    }

    fn open(&self, path: &Path, flags: &OpenFlags) -> io::Result<Box<dyn FileHandle>> {
        let (op, location) = self.located(path)?;
        if location.key.is_empty() {
            return Err(not_a_file(&location));
        }
        let writes = flags.write || flags.append || flags.create || flags.create_new;
        if !writes {
            let meta = {
                let (op, location) = (op.clone(), location.clone());
                block(async move { stat_location(&op, &location).await })?
            };
            if meta.is_dir() {
                return Err(not_a_file(&location));
            }
            return Ok(Box::new(ObjectReader::new(op, location, meta)));
        }
        let existing = {
            let (op, location) = (op.clone(), location.clone());
            block(async move {
                match stat_location(&op, &location).await {
                    Ok(meta) if meta.is_dir() => Err(not_a_file(&location)),
                    Ok(_) => Ok(true),
                    Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(false),
                    Err(err) => Err(err),
                }
            })?
        };
        if flags.create_new && existing {
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                format!("'{location}' already exists"),
            ));
        }
        if !existing && !(flags.create || flags.create_new) {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("'{location}' was not found"),
            ));
        }
        let data = if existing && !flags.truncate && (flags.append || flags.read) {
            let (op, location) = (op.clone(), location.clone());
            block(async move {
                op.read(&location.key)
                    .await
                    .map(|buffer| buffer.to_vec())
                    .map_err(|err| store_error(&location, err))
            })?
        } else {
            Vec::new()
        };
        Ok(Box::new(ObjectWriter {
            operator: op,
            location,
            position: if flags.append { data.len() } else { 0 },
            data,
            append: flags.append,
            dirty: !existing,
        }))
    }

    async fn read(&self, path: &Path) -> io::Result<Vec<u8>> {
        let (op, location) = self.located(path)?;
        if location.key.is_empty() {
            return Err(not_a_file(&location));
        }
        spawn(async move {
            match op.read(&location.key).await {
                Ok(buffer) => Ok(buffer.to_vec()),
                Err(err) if err.kind() == StoreErrorKind::NotFound => {
                    match stat_location(&op, &location).await {
                        Ok(meta) if meta.is_dir() => Err(not_a_file(&location)),
                        _ => Err(store_error(&location, err)),
                    }
                }
                Err(err) => Err(store_error(&location, err)),
            }
        })
        .await
    }

    async fn write(&self, path: &Path, data: &[u8]) -> io::Result<()> {
        let (op, location) = self.located(path)?;
        if location.key.is_empty() {
            return Err(not_a_file(&location));
        }
        spawn(put(op, location, data.to_vec())).await
    }

    async fn remove_file(&self, path: &Path) -> io::Result<()> {
        let (op, location) = self.located(path)?;
        spawn(async move {
            let meta = stat_location(&op, &location).await?;
            if meta.is_dir() {
                return Err(not_a_file(&location));
            }
            op.delete(&location.key)
                .await
                .map_err(|err| store_error(&location, err))
        })
        .await
    }

    async fn metadata(&self, path: &Path) -> io::Result<FsMetadata> {
        self.stat(path).await
    }

    async fn symlink_metadata(&self, path: &Path) -> io::Result<FsMetadata> {
        self.stat(path).await
    }

    async fn read_dir(&self, path: &Path) -> io::Result<Vec<DirEntry>> {
        self.list(path).await
    }

    async fn canonicalize(&self, path: &Path) -> io::Result<PathBuf> {
        let location = parse(path)?;
        self.stat(path).await?;
        Ok(location.to_path())
    }

    async fn create_dir(&self, path: &Path) -> io::Result<()> {
        let (op, location) = self.located(path)?;
        spawn(async move {
            match stat_location(&op, &location).await {
                Ok(_) => {
                    return Err(io::Error::new(
                        io::ErrorKind::AlreadyExists,
                        format!("'{location}' already exists"),
                    ))
                }
                Err(err) if err.kind() == io::ErrorKind::NotFound => {}
                Err(err) => return Err(err),
            }
            make_dir(&op, &location).await
        })
        .await
    }

    async fn create_dir_all(&self, path: &Path) -> io::Result<()> {
        let (op, location) = self.located(path)?;
        if location.key.is_empty() {
            return Ok(());
        }
        spawn(async move {
            match stat_location(&op, &location).await {
                Ok(meta) if meta.is_dir() => return Ok(()),
                Ok(_) => {
                    return Err(io::Error::new(
                        io::ErrorKind::AlreadyExists,
                        format!("'{location}' is a file"),
                    ))
                }
                Err(err) if err.kind() == io::ErrorKind::NotFound => {}
                Err(err) => return Err(err),
            }
            make_dir(&op, &location).await
        })
        .await
    }

    async fn remove_dir(&self, path: &Path) -> io::Result<()> {
        let entries = self.list(path).await?;
        if !entries.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::DirectoryNotEmpty,
                format!("'{}' is not empty", path.display()),
            ));
        }
        let (op, location) = self.located(path)?;
        spawn(async move {
            match op.delete(&dir_key(&location.key)).await {
                Ok(()) => Ok(()),
                Err(err) if err.kind() == StoreErrorKind::NotFound => Ok(()),
                Err(err) => Err(store_error(&location, err)),
            }
        })
        .await
    }

    async fn remove_dir_all(&self, path: &Path) -> io::Result<()> {
        let (op, location) = self.located(path)?;
        if location.key.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!("refusing to remove the whole of '{location}'"),
            ));
        }
        spawn(async move {
            let meta = stat_location(&op, &location).await?;
            if !meta.is_dir() {
                return Err(io::Error::new(
                    io::ErrorKind::NotADirectory,
                    format!("'{location}' is a file, not a folder"),
                ));
            }
            // Delete object by object: batch delete endpoints differ by
            // service and emulator.
            let prefix = dir_key(&location.key);
            let err = |e| store_error(&location, e);
            let entries = op.list_with(&prefix).recursive(true).await.map_err(err)?;
            let mut paths: Vec<String> = entries.into_iter().map(|e| e.path().to_string()).collect();
            // Children before their folders (longest paths first).
            paths.sort_by_key(|path| std::cmp::Reverse(path.len()));
            for path in paths {
                match op.delete(&path).await {
                    Ok(()) => {}
                    Err(e) if e.kind() == StoreErrorKind::NotFound => {}
                    Err(e) => return Err(err(e)),
                }
            }
            match op.delete(&prefix).await {
                Ok(()) => Ok(()),
                Err(e) if e.kind() == StoreErrorKind::NotFound => Ok(()),
                Err(e) => Err(err(e)),
            }
        })
        .await
    }

    async fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        let (op, source) = self.located(from)?;
        let target = parse(to)?;
        if source.authority != target.authority || source.scheme != target.scheme {
            return Err(io::Error::new(
                io::ErrorKind::CrossesDevices,
                format!("cannot rename '{source}' to '{target}' across storage locations"),
            ));
        }
        spawn(async move {
            let meta = stat_location(&op, &source).await?;
            if meta.is_dir() {
                return Err(io::Error::new(
                    io::ErrorKind::Unsupported,
                    format!("renaming the folder '{source}' is not supported; copy its files"),
                ));
            }
            let capability = op.info().full_capability();
            let err = |e| store_error(&source, e);
            if capability.rename {
                op.rename(&source.key, &target.key).await.map_err(err)
            } else if capability.copy {
                op.copy(&source.key, &target.key).await.map_err(err)?;
                op.delete(&source.key).await.map_err(err)
            } else {
                let bytes = op.read(&source.key).await.map_err(err)?.to_vec();
                put(op.clone(), target, bytes).await?;
                op.delete(&source.key).await.map_err(err)
            }
        })
        .await
    }

    async fn rename_replace(&self, from: &Path, to: &Path) -> io::Result<()> {
        self.rename(from, to).await
    }

    async fn set_readonly(&self, path: &Path, _readonly: bool) -> io::Result<()> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            format!(
                "'{}': remote storage has no read-only attribute",
                path.display()
            ),
        ))
    }

    /// One upload replaces the object as a whole; readers see the old or the
    /// new object, never a part.
    async fn atomic_replace(&self, path: &Path, bytes: &[u8]) -> io::Result<AtomicReplaceOutcome> {
        self.write(path, bytes).await?;
        Ok(AtomicReplaceOutcome {
            durability: PublicationDurability::Durable,
            durability_diagnostic: None,
        })
    }

    async fn atomic_create_new(&self, path: &Path, bytes: &[u8]) -> io::Result<AtomicCreateResult> {
        let (op, location) = self.located(path)?;
        let bytes = bytes.to_vec();
        spawn(async move {
            if !op.info().full_capability().write_with_if_not_exists {
                return Err(io::Error::new(
                    io::ErrorKind::Unsupported,
                    format!("'{location}': this storage cannot create an object only if absent"),
                ));
            }
            match op
                .write_with(&location.key, bytes)
                .if_not_exists(true)
                .await
            {
                Ok(_) => Ok(AtomicCreateResult::Published {
                    durability: PublicationDurability::Durable,
                }),
                Err(err) if err.kind() == StoreErrorKind::ConditionNotMatch => {
                    let existing = op
                        .read(&location.key)
                        .await
                        .map_err(|err| store_error(&location, err))?;
                    Ok(AtomicCreateResult::Existing(existing.to_vec()))
                }
                Err(err) => Err(store_error(&location, err)),
            }
        })
        .await
    }

    fn supports_atomic_replace(&self) -> bool {
        true
    }

    fn begin_staged_replace(
        &self,
        resolved_absolute_destination: &Path,
    ) -> io::Result<Option<Box<dyn FsStagedOutput>>> {
        let (operator, location) = self.located(resolved_absolute_destination)?;
        Ok(Some(Box::new(StagedObject {
            operator,
            location,
            data: Vec::new(),
        })))
    }
}

/// A staged replacement: bytes collect locally and publish with one upload.
struct StagedObject {
    operator: Operator,
    location: RemoteLocation,
    data: Vec<u8>,
}

#[async_trait(?Send)]
impl FsStagedOutput for StagedObject {
    async fn write_chunk(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.data.extend_from_slice(bytes);
        Ok(bytes.len())
    }

    async fn flush_and_sync(&mut self) -> io::Result<()> {
        Ok(())
    }

    async fn publish(self: Box<Self>) -> Result<(), FsPublicationFailure> {
        let StagedObject {
            operator,
            location,
            data,
        } = *self;
        // A failed single upload leaves the previous object in place.
        spawn(put(operator, location, data))
            .await
            .map_err(FsPublicationFailure::not_published)
    }
}

/// A read-only handle that fetches the object in blocks as it is read.
struct ObjectReader {
    operator: Operator,
    location: RemoteLocation,
    metadata: FsMetadata,
    position: u64,
    block_start: u64,
    block: Vec<u8>,
}

impl ObjectReader {
    fn new(operator: Operator, location: RemoteLocation, metadata: FsMetadata) -> Self {
        Self {
            operator,
            location,
            metadata,
            position: 0,
            block_start: 0,
            block: Vec::new(),
        }
    }

    fn fill(&mut self) -> io::Result<()> {
        let len = self.metadata.len();
        let start = self.position;
        let end = (start + CHUNK_BYTES as u64).min(len);
        let (op, location) = (self.operator.clone(), self.location.clone());
        self.block = block(async move {
            op.read_with(&location.key)
                .range(start..end)
                .await
                .map(|buffer| buffer.to_vec())
                .map_err(|err| store_error(&location, err))
        })?;
        self.block_start = start;
        Ok(())
    }
}

impl Read for ObjectReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() || self.position >= self.metadata.len() {
            return Ok(0);
        }
        let in_block = self.position >= self.block_start
            && self.position < self.block_start + self.block.len() as u64;
        if !in_block {
            self.fill()?;
        }
        let offset = (self.position - self.block_start) as usize;
        let available = &self.block[offset..];
        let amount = available.len().min(buf.len());
        buf[..amount].copy_from_slice(&available[..amount]);
        self.position += amount as u64;
        Ok(amount)
    }
}

impl Write for ObjectReader {
    fn write(&mut self, _buf: &[u8]) -> io::Result<usize> {
        Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!("'{}' was not opened for writing", self.location),
        ))
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl Seek for ObjectReader {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        let target = match pos {
            SeekFrom::Start(offset) => Some(offset),
            SeekFrom::End(offset) => self.metadata.len().checked_add_signed(offset),
            SeekFrom::Current(offset) => self.position.checked_add_signed(offset),
        };
        self.position = target
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "seek before start"))?;
        Ok(self.position)
    }
}

#[async_trait(?Send)]
impl FileHandle for ObjectReader {
    async fn metadata_async(&self) -> io::Result<FsMetadata> {
        Ok(self.metadata.clone())
    }
}

/// A writable handle: the object's bytes live in memory and upload as one
/// object on flush and on close.
struct ObjectWriter {
    operator: Operator,
    location: RemoteLocation,
    data: Vec<u8>,
    position: usize,
    append: bool,
    dirty: bool,
}

impl ObjectWriter {
    fn upload(&mut self) -> io::Result<()> {
        if !self.dirty {
            return Ok(());
        }
        let (op, location, data) = (
            self.operator.clone(),
            self.location.clone(),
            self.data.clone(),
        );
        block(put(op, location, data))?;
        self.dirty = false;
        Ok(())
    }
}

impl Read for ObjectWriter {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let start = self.position.min(self.data.len());
        let amount = (self.data.len() - start).min(buf.len());
        buf[..amount].copy_from_slice(&self.data[start..start + amount]);
        self.position = start + amount;
        Ok(amount)
    }
}

impl Write for ObjectWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if self.append {
            self.position = self.data.len();
        }
        let end = self.position + buf.len();
        if end > self.data.len() {
            self.data.resize(end, 0);
        }
        self.data[self.position..end].copy_from_slice(buf);
        self.position = end;
        self.dirty = true;
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        self.upload()
    }
}

impl Seek for ObjectWriter {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        let target = match pos {
            SeekFrom::Start(offset) => Some(offset),
            SeekFrom::End(offset) => (self.data.len() as u64).checked_add_signed(offset),
            SeekFrom::Current(offset) => (self.position as u64).checked_add_signed(offset),
        };
        let target =
            target.ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "seek before start"))?;
        self.position = usize::try_from(target)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "seek out of range"))?;
        Ok(target)
    }
}

#[async_trait(?Send)]
impl FileHandle for ObjectWriter {
    async fn metadata_async(&self) -> io::Result<FsMetadata> {
        Ok(FsMetadata::new(
            FsFileType::File,
            self.data.len() as u64,
            None,
            false,
        ))
    }

    async fn flush_async(&mut self) -> io::Result<()> {
        if !self.dirty {
            return Ok(());
        }
        let (op, location, data) = (
            self.operator.clone(),
            self.location.clone(),
            self.data.clone(),
        );
        spawn(put(op, location, data)).await?;
        self.dirty = false;
        Ok(())
    }
}

impl Drop for ObjectWriter {
    fn drop(&mut self) {
        if let Err(err) = self.upload() {
            log::error!("upload of '{}' failed on close: {err}", self.location);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::hadoop_property;

    #[test]
    fn reads_default_fs_from_core_site() {
        let xml = "<configuration><property><name>dfs.x</name><value>1</value></property>\
<property>\n <name>fs.defaultFS</name>\n <value>hdfs://nn:8020</value></property></configuration>";
        assert_eq!(
            hadoop_property(xml, "fs.defaultFS").as_deref(),
            Some("hdfs://nn:8020")
        );
        assert_eq!(hadoop_property(xml, "fs.default.name"), None);
    }
}
