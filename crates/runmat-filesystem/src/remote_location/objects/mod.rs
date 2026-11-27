//! The file semantics of object storage (`s3://`, `gs://`, `wasbs://`,
//! `hdfs://`), written once over an object transport.
//!
//! [`ObjectFsProvider`] turns the object operations of one bucket or
//! container ([`ObjectApi`]) into a filesystem:
//! - a folder is a key prefix: it exists while it has a marker object
//!   (`key/`) or anything below it; `mkdir` writes the marker;
//! - a listing names the files and folders one level below a prefix;
//! - a file rename copies the object and deletes the source; folders are not
//!   renamed;
//! - reads stream in blocks through open handles; writes publish the whole
//!   object with one upload, so readers never see a partial object;
//! - a pinned read returns the recorded version of an object or fails with
//!   the "changed" error.
//!
//! Two transports implement [`ObjectApi`]: the native storage clients
//! (`object_store`, Linux, macOS and Windows) and the browser's REST calls
//! (`browser`, in the run's worker). The contract tests in
//! [`super::contract`] run against both.

use std::ffi::OsString;
use std::io;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::SystemTime;

use async_trait::async_trait;

use super::{changed, RemoteLocation};
use crate::{
    AtomicCreateResult, AtomicReplaceOutcome, DirEntry, FileHandle, FsFileType, FsMetadata,
    FsProvider, FsStagedOutput, OpenFlags, PublicationDurability,
};

mod handles;
mod read_only;
pub(crate) use read_only::ReadOnlyApi;
#[cfg(test)]
mod tests;

use handles::{ObjectReader, ObjectWriter, StagedObject};

/// Read block size of an open file handle.
const BLOCK_BYTES: u64 = 8 * 1024 * 1024;

/// What a `HEAD` (or stat) of one key reports.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ObjectHead {
    pub size: u64,
    pub etag: Option<String>,
    pub modified: Option<SystemTime>,
    /// The service has real folders (HDFS) and this key is one.
    pub folder: bool,
}

impl ObjectHead {
    /// What a browser `HEAD` reports: an object's size and ETag.
    #[cfg(target_arch = "wasm32")]
    pub(crate) fn object(size: u64, etag: Option<String>) -> Self {
        Self {
            size,
            etag,
            modified: None,
            folder: false,
        }
    }
}

/// One page of a listing: object keys with sizes, folder prefixes (each
/// ending in `/`) when the listing is delimited, and the continuation token.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct ListPage {
    pub objects: Vec<(String, u64)>,
    pub prefixes: Vec<String>,
    pub next: Option<String>,
}

/// The object operations of one bucket or container, as a transport offers
/// them. Keys have no leading `/`. Calls block until the service answers.
pub(crate) trait ObjectApi: Send + Sync + 'static {
    /// `None` when no object (or folder, on services with folders) has `key`.
    fn head(&self, key: &str) -> io::Result<Option<ObjectHead>>;
    /// The bytes and the ETag the service sent (when the transport can read
    /// it). `Ok(None)` when `if_match` no longer matches (the object
    /// changed); a missing object is `io::ErrorKind::NotFound`.
    fn get(
        &self,
        key: &str,
        range: Option<Range<u64>>,
        if_match: Option<&str>,
    ) -> io::Result<Option<(Vec<u8>, Option<String>)>>;
    /// With `if_absent`, `Ok(false)` when the object already exists, and
    /// `io::ErrorKind::Unsupported` when the service cannot create an object
    /// only if absent.
    fn put(&self, key: &str, bytes: &[u8], if_absent: bool) -> io::Result<bool>;
    /// Deleting a missing object succeeds.
    fn delete(&self, key: &str) -> io::Result<()>;
    fn delete_many(&self, keys: &[String]) -> io::Result<()> {
        keys.iter().try_for_each(|key| self.delete(key))
    }
    /// `delimited`: one level (objects and folder prefixes); otherwise every
    /// key below `prefix`, folders of services with folders included.
    fn list(&self, prefix: &str, delimited: bool, token: Option<&str>) -> io::Result<ListPage>;
    /// Whether any key starts with `prefix` (the folder rule).
    fn any_below(&self, prefix: &str) -> io::Result<bool> {
        let page = self.list(prefix, true, None)?;
        Ok(!page.objects.is_empty() || !page.prefixes.is_empty())
    }
    /// Create the folder `dir_key` (ending in `/`). Services without folders
    /// get an empty marker object.
    fn make_dir(&self, dir_key: &str) -> io::Result<()> {
        self.put(dir_key, &[], false).map(|_| ())
    }
    /// Copy one object; the default reads it and uploads it again.
    fn copy(&self, from: &str, to: &str) -> io::Result<()> {
        let Some((bytes, _)) = self.get(from, None, None)? else {
            return Err(io::Error::other(format!("'{from}' changed while copied")));
        };
        self.put(to, &bytes, false).map(|_| ())
    }
    /// Move one object; the default copies it and deletes the source.
    fn rename(&self, from: &str, to: &str) -> io::Result<()> {
        self.copy(from, to)?;
        self.delete(from)
    }
    /// Whether `get` honours `if_match`. Without it a pinned read compares
    /// the version before and after the read.
    fn conditional_reads(&self) -> bool {
        true
    }
    /// Added to the error of an object with no version to pin.
    fn missing_version_hint(&self) -> Option<&'static str> {
        None
    }
    /// Run `job` where blocking calls are allowed. The browser worker runs it
    /// in place (its requests are synchronous); native transports hand it to
    /// a blocking thread so the caller's executor keeps running.
    fn offload(&self, job: Box<dyn FnOnce() + Send>) {
        job()
    }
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

fn not_a_file(location: &RemoteLocation) -> io::Error {
    io::Error::new(
        io::ErrorKind::IsADirectory,
        format!("'{location}' names a folder"),
    )
}

fn not_found(location: &RemoteLocation) -> io::Error {
    io::Error::new(
        io::ErrorKind::NotFound,
        format!("'{location}' was not found"),
    )
}

fn folder_metadata() -> FsMetadata {
    FsMetadata::new(FsFileType::Directory, 0, None, false)
}

/// The byte range `offset..offset + length`, inside an object of `size`.
fn extent(size: u64, offset: u64, length: usize) -> io::Result<Range<u64>> {
    offset
        .checked_add(length as u64)
        .filter(|end| *end <= size)
        .map(|end| offset..end)
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("range {offset}+{length} is outside an object of {size} bytes"),
            )
        })
}

/// The folder and file rules over one transport (synchronous; the provider
/// below decides where they run).
struct Objects {
    api: Arc<dyn ObjectApi>,
}

impl Objects {
    fn stat(&self, location: &RemoteLocation) -> io::Result<FsMetadata> {
        if location.key.is_empty() {
            return Ok(folder_metadata());
        }
        match self.api.head(&location.key)? {
            Some(head) if head.folder => return Ok(folder_metadata()),
            Some(head) => {
                return Ok(FsMetadata::new(
                    FsFileType::File,
                    head.size,
                    head.modified,
                    false,
                ))
            }
            None => {}
        }
        // A folder: a marker object or any object under the prefix.
        if self.api.any_below(&dir_key(&location.key))? {
            Ok(folder_metadata())
        } else {
            Err(not_found(location))
        }
    }

    fn list(&self, location: &RemoteLocation) -> io::Result<Vec<DirEntry>> {
        let prefix = dir_key(&location.key);
        let mut out: Vec<DirEntry> = Vec::new();
        let mut token: Option<String> = None;
        loop {
            let page = self.api.list(&prefix, true, token.as_deref())?;
            let files = page
                .objects
                .iter()
                .map(|(key, _)| (key.as_str(), FsFileType::File));
            let folders = page
                .prefixes
                .iter()
                .map(|key| (key.as_str(), FsFileType::Directory));
            for (key, file_type) in files.chain(folders) {
                let relative = key.strip_prefix(&prefix).unwrap_or(key);
                // A key ending in `/` one level down is a folder marker.
                let file_type = if relative.ends_with('/') {
                    FsFileType::Directory
                } else {
                    file_type
                };
                let name = relative.trim_end_matches('/');
                // Skip the folder's own marker and anything deeper.
                if name.is_empty() || name.contains('/') {
                    continue;
                }
                if out.iter().any(|entry| entry.file_name() == name) {
                    continue;
                }
                let child = location.with_key(format!("{prefix}{name}"));
                out.push(DirEntry::new(
                    child.to_path(),
                    OsString::from(name),
                    file_type,
                ));
            }
            match page.next {
                Some(next) => token = Some(next),
                None => break,
            }
        }
        if out.is_empty() && !location.key.is_empty() && !self.stat(location)?.is_dir() {
            return Err(io::Error::new(
                io::ErrorKind::NotADirectory,
                format!("'{location}' is a file, not a folder"),
            ));
        }
        Ok(out)
    }

    fn read(&self, location: &RemoteLocation) -> io::Result<Vec<u8>> {
        if location.key.is_empty() {
            return Err(not_a_file(location));
        }
        match self.api.get(&location.key, None, None) {
            Ok(Some((bytes, _))) => Ok(bytes),
            Ok(None) => Err(changed(location)),
            Err(err) if err.kind() == io::ErrorKind::NotFound => match self.stat(location) {
                Ok(meta) if meta.is_dir() => Err(not_a_file(location)),
                _ => Err(not_found(location)),
            },
            Err(err) => Err(err),
        }
    }

    fn write(&self, location: &RemoteLocation, bytes: &[u8]) -> io::Result<()> {
        if location.key.is_empty() {
            return Err(not_a_file(location));
        }
        self.api.put(&location.key, bytes, false).map(|_| ())
    }

    fn remove_file(&self, location: &RemoteLocation) -> io::Result<()> {
        if self.stat(location)?.is_dir() {
            return Err(not_a_file(location));
        }
        self.api.delete(&location.key)
    }

    fn create_dir(&self, location: &RemoteLocation, all: bool) -> io::Result<()> {
        if all && location.key.is_empty() {
            return Ok(());
        }
        match self.stat(location) {
            Ok(meta) if all && meta.is_dir() => Ok(()),
            Ok(_) if all => Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                format!("'{location}' is a file"),
            )),
            Ok(_) => Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                format!("'{location}' already exists"),
            )),
            Err(err) if err.kind() == io::ErrorKind::NotFound => {
                self.api.make_dir(&dir_key(&location.key))
            }
            Err(err) => Err(err),
        }
    }

    fn remove_dir(&self, location: &RemoteLocation) -> io::Result<()> {
        if !self.list(location)?.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::DirectoryNotEmpty,
                format!("'{location}' is not empty"),
            ));
        }
        self.api.delete(&dir_key(&location.key))
    }

    fn remove_dir_all(&self, location: &RemoteLocation) -> io::Result<()> {
        if location.key.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!("refusing to remove the whole of '{location}'"),
            ));
        }
        if !self.stat(location)?.is_dir() {
            return Err(io::Error::new(
                io::ErrorKind::NotADirectory,
                format!("'{location}' is a file, not a folder"),
            ));
        }
        let prefix = dir_key(&location.key);
        let mut keys = Vec::new();
        let mut token: Option<String> = None;
        loop {
            let page = self.api.list(&prefix, false, token.as_deref())?;
            keys.extend(page.objects.into_iter().map(|(key, _)| key));
            match page.next {
                Some(next) => token = Some(next),
                None => break,
            }
        }
        // Children before their folders (longest keys first); the marker last.
        keys.retain(|key| key != &prefix);
        keys.sort_by_key(|key| std::cmp::Reverse(key.len()));
        keys.push(prefix);
        self.api.delete_many(&keys)
    }

    fn rename(&self, source: &RemoteLocation, target: &RemoteLocation) -> io::Result<()> {
        if source.authority != target.authority || source.scheme != target.scheme {
            return Err(io::Error::new(
                io::ErrorKind::CrossesDevices,
                format!("cannot rename '{source}' to '{target}' across storage locations"),
            ));
        }
        if self.stat(source)?.is_dir() {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                format!("renaming the folder '{source}' is not supported; copy its files"),
            ));
        }
        if target.key.is_empty() {
            return Err(not_a_file(target));
        }
        self.api.rename(&source.key, &target.key)
    }

    fn atomic_create_new(
        &self,
        location: &RemoteLocation,
        bytes: &[u8],
    ) -> io::Result<AtomicCreateResult> {
        if location.key.is_empty() {
            return Err(not_a_file(location));
        }
        let published = self.api.put(&location.key, bytes, true)?;
        if published {
            Ok(AtomicCreateResult::Published {
                durability: PublicationDurability::Durable,
            })
        } else {
            Ok(AtomicCreateResult::Existing(self.read(location)?))
        }
    }

    /// The version id and size of an object now: `etag:<ETag>` where the
    /// service sends one, else `mtime:<nanoseconds>:<length>` (HDFS).
    fn version(&self, location: &RemoteLocation) -> io::Result<(String, u64)> {
        let head = match self.api.head(&location.key)? {
            Some(head) if !head.folder => head,
            _ => {
                return match self.stat(location) {
                    Ok(meta) if meta.is_dir() => Err(not_a_file(location)),
                    _ => Err(not_found(location)),
                }
            }
        };
        if let Some(etag) = head.etag.as_deref().filter(|etag| !etag.is_empty()) {
            return Ok((format!("etag:{etag}"), head.size));
        }
        let modified = head.modified.and_then(|time| {
            time.duration_since(std::time::UNIX_EPOCH)
                .ok()
                .map(|since| since.as_nanos())
        });
        match modified {
            Some(nanos) => Ok((format!("mtime:{nanos}:{}", head.size), head.size)),
            None => {
                let hint = self
                    .api
                    .missing_version_hint()
                    .map(|hint| format!(" ({hint})"))
                    .unwrap_or_default();
                Err(io::Error::new(
                    io::ErrorKind::Unsupported,
                    format!("'{location}' has no ETag to pin{hint}"),
                ))
            }
        }
    }

    fn unchanged(&self, location: &RemoteLocation, version: &str, size: u64) -> io::Result<()> {
        match self.version(location) {
            Ok((now, now_size)) if now == version && now_size == size => Ok(()),
            Ok(_) => Err(changed(location)),
            Err(err) if err.kind() == io::ErrorKind::NotFound => Err(changed(location)),
            Err(err) => Err(err),
        }
    }

    /// `range` of the recorded version, or the pinned-input "changed" error
    /// when the object no longer has it. An ETag goes out as `If-Match` where
    /// the service honours it; otherwise the version is compared before and
    /// after the read.
    fn read_pinned(
        &self,
        location: &RemoteLocation,
        version: &str,
        size: u64,
        range: Range<u64>,
    ) -> io::Result<Vec<u8>> {
        if !version.starts_with("etag:") && !version.starts_with("mtime:") {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("'{location}': unknown version id '{version}'"),
            ));
        }
        let expected = (range.end - range.start) as usize;
        if range.is_empty() {
            // A zero-length read still checks the version.
            self.unchanged(location, version, size)?;
            return Ok(Vec::new());
        }
        let whole = range.start == 0 && range.end == size;
        let range_arg = (!whole).then_some(range);
        let bytes = match version.strip_prefix("etag:") {
            Some(etag) if self.api.conditional_reads() => {
                match self.api.get(&location.key, range_arg, Some(etag)) {
                    // A service that ignores If-Match still names the version
                    // it sent.
                    Ok(Some((bytes, sent))) if sent.as_deref().is_none_or(|sent| sent == etag) => {
                        bytes
                    }
                    Ok(_) => return Err(changed(location)),
                    Err(err) if err.kind() == io::ErrorKind::NotFound => {
                        return Err(changed(location))
                    }
                    Err(err) => return Err(err),
                }
            }
            _ => {
                self.unchanged(location, version, size)?;
                let bytes = match self.api.get(&location.key, range_arg, None) {
                    Ok(Some((bytes, _))) => bytes,
                    Ok(None) => return Err(changed(location)),
                    Err(err) if err.kind() == io::ErrorKind::NotFound => {
                        return Err(changed(location))
                    }
                    Err(err) => return Err(err),
                };
                self.unchanged(location, version, size)?;
                bytes
            }
        };
        if bytes.len() != expected {
            return Err(changed(location));
        }
        Ok(bytes)
    }
}

/// One provider per bucket or container; it serves full-URL paths.
pub(crate) struct ObjectFsProvider {
    objects: Arc<Objects>,
}

impl ObjectFsProvider {
    pub(crate) fn new(api: Arc<dyn ObjectApi>) -> Self {
        Self {
            objects: Arc::new(Objects { api }),
        }
    }

    /// Run `work` through the transport's [`ObjectApi::offload`] and await it.
    async fn run<T: Send + 'static>(
        &self,
        work: impl FnOnce(&Objects) -> io::Result<T> + Send + 'static,
    ) -> io::Result<T> {
        offload(&self.objects, work).await
    }
}

async fn offload<T: Send + 'static>(
    objects: &Arc<Objects>,
    work: impl FnOnce(&Objects) -> io::Result<T> + Send + 'static,
) -> io::Result<T> {
    let (sender, receiver) = futures::channel::oneshot::channel();
    let held = Arc::clone(objects);
    objects.api.offload(Box::new(move || {
        let _ = sender.send(work(&held));
    }));
    receiver
        .await
        .map_err(|_| io::Error::other("remote storage task failed"))?
}

#[async_trait(?Send)]
impl FsProvider for ObjectFsProvider {
    fn path_namespace(&self) -> crate::FsPathNamespace {
        crate::FsPathNamespace::VirtualRooted
    }

    fn open(&self, path: &Path, flags: &OpenFlags) -> io::Result<Box<dyn FileHandle>> {
        let location = parse(path)?;
        if location.key.is_empty() {
            return Err(not_a_file(&location));
        }
        let objects = &self.objects;
        let writes = flags.write || flags.append || flags.create || flags.create_new;
        if !writes {
            let meta = objects.stat(&location)?;
            if meta.is_dir() {
                return Err(not_a_file(&location));
            }
            return Ok(Box::new(ObjectReader::new(
                Arc::clone(&objects.api),
                location,
                meta,
            )));
        }
        let existing = match objects.stat(&location) {
            Ok(meta) if meta.is_dir() => return Err(not_a_file(&location)),
            Ok(_) => true,
            Err(err) if err.kind() == io::ErrorKind::NotFound => false,
            Err(err) => return Err(err),
        };
        if flags.create_new && existing {
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                format!("'{location}' already exists"),
            ));
        }
        if !(existing || flags.create || flags.create_new) {
            return Err(not_found(&location));
        }
        let data = if existing && !flags.truncate && (flags.append || flags.read) {
            objects.read(&location)?
        } else {
            Vec::new()
        };
        Ok(Box::new(ObjectWriter::new(
            Arc::clone(objects),
            location,
            data,
            flags.append,
            !existing,
        )))
    }

    async fn read(&self, path: &Path) -> io::Result<Vec<u8>> {
        let location = parse(path)?;
        self.run(move |objects| objects.read(&location)).await
    }

    async fn write(&self, path: &Path, data: &[u8]) -> io::Result<()> {
        let location = parse(path)?;
        let data = data.to_vec();
        self.run(move |objects| objects.write(&location, &data))
            .await
    }

    async fn remove_file(&self, path: &Path) -> io::Result<()> {
        let location = parse(path)?;
        self.run(move |objects| objects.remove_file(&location))
            .await
    }

    async fn metadata(&self, path: &Path) -> io::Result<FsMetadata> {
        let location = parse(path)?;
        self.run(move |objects| objects.stat(&location)).await
    }

    async fn symlink_metadata(&self, path: &Path) -> io::Result<FsMetadata> {
        self.metadata(path).await
    }

    async fn read_dir(&self, path: &Path) -> io::Result<Vec<DirEntry>> {
        let location = parse(path)?;
        self.run(move |objects| objects.list(&location)).await
    }

    async fn canonicalize(&self, path: &Path) -> io::Result<PathBuf> {
        let location = parse(path)?;
        self.run(move |objects| {
            objects.stat(&location)?;
            Ok(location.to_path())
        })
        .await
    }

    async fn create_dir(&self, path: &Path) -> io::Result<()> {
        let location = parse(path)?;
        self.run(move |objects| objects.create_dir(&location, false))
            .await
    }

    async fn create_dir_all(&self, path: &Path) -> io::Result<()> {
        let location = parse(path)?;
        self.run(move |objects| objects.create_dir(&location, true))
            .await
    }

    async fn remove_dir(&self, path: &Path) -> io::Result<()> {
        let location = parse(path)?;
        self.run(move |objects| objects.remove_dir(&location)).await
    }

    async fn remove_dir_all(&self, path: &Path) -> io::Result<()> {
        let location = parse(path)?;
        self.run(move |objects| objects.remove_dir_all(&location))
            .await
    }

    async fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        let source = parse(from)?;
        let target = parse(to)?;
        self.run(move |objects| objects.rename(&source, &target))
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
        let location = parse(path)?;
        let bytes = bytes.to_vec();
        self.run(move |objects| objects.atomic_create_new(&location, &bytes))
            .await
    }

    fn supports_atomic_replace(&self) -> bool {
        true
    }

    async fn input_version(&self, path: &Path) -> io::Result<(String, u64)> {
        let location = parse(path)?;
        self.run(move |objects| objects.version(&location)).await
    }

    async fn read_version(
        &self,
        path: &Path,
        version: &str,
        size: u64,
        _snapshot: &str,
    ) -> io::Result<Vec<u8>> {
        let location = parse(path)?;
        let version = version.to_owned();
        self.run(move |objects| objects.read_pinned(&location, &version, size, 0..size))
            .await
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
        let location = parse(path)?;
        let version = version.to_owned();
        let range = extent(size, offset, length)?;
        self.run(move |objects| objects.read_pinned(&location, &version, size, range))
            .await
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
        let range = extent(size, offset, destination.len())?;
        let bytes = self
            .objects
            .read_pinned(&parse(path)?, version, size, range)?;
        destination.copy_from_slice(&bytes);
        Ok(())
    }

    fn begin_staged_replace(
        &self,
        resolved_absolute_destination: &Path,
    ) -> io::Result<Option<Box<dyn FsStagedOutput>>> {
        let location = parse(resolved_absolute_destination)?;
        if location.key.is_empty() {
            return Err(not_a_file(&location));
        }
        Ok(Some(Box::new(StagedObject::new(
            Arc::clone(&self.objects),
            location,
        ))))
    }
}
