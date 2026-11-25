//! Object storage in the browser: `s3://`, `gs://` and `wasbs://` over
//! synchronous `XMLHttpRequest` in the run's worker.
//!
//! The storage clients of the native backend (`object_store`) need native
//! HTTP and a Tokio runtime, so the browser talks to the services' REST APIs
//! directly through [`ObjectApi`]:
//! - `s3://` and `gs://`: every request is signed by the RunMat server
//!   (`POST /v1/storage/sign`) with the organization's storage connection, so
//!   the page never holds the key ([`signed`]);
//! - `wasbs://`: a shared access signature (SAS) token set by the host is
//!   appended to every URL ([`sas`]).
//!
//! [`BrowserObjectProvider`] gives these the folder semantics of the native
//! backend: a folder is a key prefix, `mkdir` writes an empty marker object
//! `key/`, and a folder exists while anything is below it. Pinned reads send
//! the recorded ETag as `If-Match`.
//!
//! The bucket must allow the page's origin (CORS): methods GET, HEAD, PUT and
//! DELETE; request headers `Range`, `If-Match`, `If-None-Match` and
//! `Content-Type` (plus `x-ms-*` on Azure); exposed headers `ETag`,
//! `Content-Length`, `Content-Range` and `Last-Modified`.

use std::ffi::OsString;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use async_trait::async_trait;

use super::{changed, RemoteLocation};
use crate::{
    AtomicCreateResult, AtomicReplaceOutcome, DirEntry, FileHandle, FsFileType, FsMetadata,
    FsProvider, FsPublicationFailure, FsStagedOutput, OpenFlags, PublicationDurability,
};

pub(crate) mod listing;
#[cfg(target_arch = "wasm32")]
mod http;
#[cfg(target_arch = "wasm32")]
pub(crate) mod sas;
#[cfg(target_arch = "wasm32")]
pub(crate) mod signed;
#[cfg(test)]
mod tests;

/// Read block size of an open file handle.
const BLOCK_BYTES: u64 = 8 * 1024 * 1024;

/// What a `HEAD` of one object reports.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ObjectHead {
    pub size: u64,
    pub etag: Option<String>,
}

/// One page of a listing: object keys with sizes, folder prefixes (each
/// ending in `/`) when the listing is delimited, and the continuation token.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct ListPage {
    pub objects: Vec<(String, u64)>,
    pub prefixes: Vec<String>,
    pub next: Option<String>,
}

/// The object operations of one bucket or container. Keys have no leading
/// `/`. A missing object is `io::ErrorKind::NotFound` (from `get`) or `None`
/// (from `head`).
pub(crate) trait ObjectApi: Send + Sync + 'static {
    fn head(&self, key: &str) -> io::Result<Option<ObjectHead>>;
    /// The bytes and the ETag the service sent (when the page may read it).
    /// `Ok(None)` when `if_match` no longer matches (the object changed).
    fn get(
        &self,
        key: &str,
        range: Option<Range<u64>>,
        if_match: Option<&str>,
    ) -> io::Result<Option<(Vec<u8>, Option<String>)>>;
    /// With `if_absent`, `Ok(false)` when the object already exists.
    fn put(&self, key: &str, bytes: &[u8], if_absent: bool) -> io::Result<bool>;
    /// Deleting a missing object succeeds.
    fn delete(&self, key: &str) -> io::Result<()>;
    fn delete_many(&self, keys: &[String]) -> io::Result<()> {
        keys.iter().try_for_each(|key| self.delete(key))
    }
    /// `delimited`: one level (objects and folder prefixes); otherwise every
    /// object below `prefix`.
    fn list(&self, prefix: &str, delimited: bool, token: Option<&str>) -> io::Result<ListPage>;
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

/// One provider per bucket or container; it serves full-URL paths.
pub(crate) struct BrowserObjectProvider {
    api: Arc<dyn ObjectApi>,
}

impl BrowserObjectProvider {
    pub(crate) fn new(api: Arc<dyn ObjectApi>) -> Self {
        Self { api }
    }

    fn stat(&self, location: &RemoteLocation) -> io::Result<FsMetadata> {
        if location.key.is_empty() {
            return Ok(FsMetadata::new(FsFileType::Directory, 0, None, false));
        }
        if let Some(head) = self.api.head(&location.key)? {
            return Ok(FsMetadata::new(FsFileType::File, head.size, None, false));
        }
        let page = self.api.list(&dir_key(&location.key), true, None)?;
        if page.objects.is_empty() && page.prefixes.is_empty() {
            Err(not_found(location))
        } else {
            Ok(FsMetadata::new(FsFileType::Directory, 0, None, false))
        }
    }

    fn list(&self, location: &RemoteLocation) -> io::Result<Vec<DirEntry>> {
        let prefix = dir_key(&location.key);
        let mut out = Vec::new();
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
                let name = key
                    .strip_prefix(&prefix)
                    .unwrap_or(key)
                    .trim_end_matches('/');
                if name.is_empty() || name.contains('/') {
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

    fn read_object(&self, location: &RemoteLocation) -> io::Result<Vec<u8>> {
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

    fn put(&self, location: &RemoteLocation, bytes: &[u8]) -> io::Result<()> {
        if location.key.is_empty() {
            return Err(not_a_file(location));
        }
        self.api.put(&location.key, bytes, false).map(|_| ())
    }

    fn make_dir(&self, location: &RemoteLocation) -> io::Result<()> {
        self.api
            .put(&dir_key(&location.key), &[], false)
            .map(|_| ())
    }

    /// `etag:<ETag>` and the size of the object now.
    fn version(&self, location: &RemoteLocation) -> io::Result<(String, u64)> {
        let Some(head) = self.api.head(&location.key)? else {
            return match self.stat(location) {
                Ok(meta) if meta.is_dir() => Err(not_a_file(location)),
                _ => Err(not_found(location)),
            };
        };
        let etag = head.etag.filter(|etag| !etag.is_empty()).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::Unsupported,
                format!("'{location}' has no ETag to pin (is ETag an exposed CORS header?)"),
            )
        })?;
        Ok((format!("etag:{etag}"), head.size))
    }

    fn read_pinned(
        &self,
        location: &RemoteLocation,
        version: &str,
        size: u64,
        range: Range<u64>,
    ) -> io::Result<Vec<u8>> {
        let etag = version.strip_prefix("etag:").ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("'{location}': unknown version id '{version}'"),
            )
        })?;
        if range.is_empty() {
            // A zero-length read still checks the version.
            return match self.version(location) {
                Ok((now, now_size)) if now == version && now_size == size => Ok(Vec::new()),
                Ok(_) | Err(_) => Err(changed(location)),
            };
        }
        let whole = range.start == 0 && range.end == size;
        let range_arg = (!whole).then_some(range.clone());
        match self.api.get(&location.key, range_arg, Some(etag)) {
            // A service that ignores If-Match still names the version it sent.
            Ok(Some((bytes, sent)))
                if bytes.len() as u64 == range.end - range.start
                    && sent.as_deref().is_none_or(|sent| sent == etag) =>
            {
                Ok(bytes)
            }
            Ok(_) => Err(changed(location)),
            Err(err) if err.kind() == io::ErrorKind::NotFound => Err(changed(location)),
            Err(err) => Err(err),
        }
    }
}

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

#[async_trait(?Send)]
impl FsProvider for BrowserObjectProvider {
    fn path_namespace(&self) -> crate::FsPathNamespace {
        crate::FsPathNamespace::VirtualRooted
    }

    fn open(&self, path: &Path, flags: &OpenFlags) -> io::Result<Box<dyn FileHandle>> {
        let location = parse(path)?;
        if location.key.is_empty() {
            return Err(not_a_file(&location));
        }
        let writes = flags.write || flags.append || flags.create || flags.create_new;
        if !writes {
            let meta = self.stat(&location)?;
            if meta.is_dir() {
                return Err(not_a_file(&location));
            }
            return Ok(Box::new(ObjectReader {
                api: Arc::clone(&self.api),
                location,
                size: meta.len(),
                position: 0,
                block_start: 0,
                block: Vec::new(),
            }));
        }
        let existing = match self.stat(&location) {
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
            self.read_object(&location)?
        } else {
            Vec::new()
        };
        Ok(Box::new(ObjectWriter {
            api: Arc::clone(&self.api),
            location,
            position: if flags.append { data.len() } else { 0 },
            data,
            append: flags.append,
            dirty: !existing,
        }))
    }

    async fn read(&self, path: &Path) -> io::Result<Vec<u8>> {
        self.read_object(&parse(path)?)
    }

    async fn write(&self, path: &Path, data: &[u8]) -> io::Result<()> {
        self.put(&parse(path)?, data)
    }

    async fn remove_file(&self, path: &Path) -> io::Result<()> {
        let location = parse(path)?;
        if self.stat(&location)?.is_dir() {
            return Err(not_a_file(&location));
        }
        self.api.delete(&location.key)
    }

    async fn metadata(&self, path: &Path) -> io::Result<FsMetadata> {
        self.stat(&parse(path)?)
    }

    async fn symlink_metadata(&self, path: &Path) -> io::Result<FsMetadata> {
        self.stat(&parse(path)?)
    }

    async fn read_dir(&self, path: &Path) -> io::Result<Vec<DirEntry>> {
        self.list(&parse(path)?)
    }

    async fn canonicalize(&self, path: &Path) -> io::Result<PathBuf> {
        let location = parse(path)?;
        self.stat(&location)?;
        Ok(location.to_path())
    }

    async fn create_dir(&self, path: &Path) -> io::Result<()> {
        let location = parse(path)?;
        match self.stat(&location) {
            Ok(_) => Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                format!("'{location}' already exists"),
            )),
            Err(err) if err.kind() == io::ErrorKind::NotFound => self.make_dir(&location),
            Err(err) => Err(err),
        }
    }

    async fn create_dir_all(&self, path: &Path) -> io::Result<()> {
        let location = parse(path)?;
        if location.key.is_empty() {
            return Ok(());
        }
        match self.stat(&location) {
            Ok(meta) if meta.is_dir() => Ok(()),
            Ok(_) => Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                format!("'{location}' is a file"),
            )),
            Err(err) if err.kind() == io::ErrorKind::NotFound => self.make_dir(&location),
            Err(err) => Err(err),
        }
    }

    async fn remove_dir(&self, path: &Path) -> io::Result<()> {
        let location = parse(path)?;
        if !self.list(&location)?.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::DirectoryNotEmpty,
                format!("'{location}' is not empty"),
            ));
        }
        self.api.delete(&dir_key(&location.key))
    }

    async fn remove_dir_all(&self, path: &Path) -> io::Result<()> {
        let location = parse(path)?;
        if location.key.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!("refusing to remove the whole of '{location}'"),
            ));
        }
        if !self.stat(&location)?.is_dir() {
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

    async fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        let source = parse(from)?;
        let target = parse(to)?;
        if source.authority != target.authority || source.scheme != target.scheme {
            return Err(io::Error::new(
                io::ErrorKind::CrossesDevices,
                format!("cannot rename '{source}' to '{target}' across storage locations"),
            ));
        }
        if self.stat(&source)?.is_dir() {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                format!("renaming the folder '{source}' is not supported; copy its files"),
            ));
        }
        let bytes = self.read_object(&source)?;
        self.put(&target, &bytes)?;
        self.api.delete(&source.key)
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

    /// One upload replaces the object as a whole.
    async fn atomic_replace(&self, path: &Path, bytes: &[u8]) -> io::Result<AtomicReplaceOutcome> {
        self.put(&parse(path)?, bytes)?;
        Ok(AtomicReplaceOutcome {
            durability: PublicationDurability::Durable,
            durability_diagnostic: None,
        })
    }

    async fn atomic_create_new(&self, path: &Path, bytes: &[u8]) -> io::Result<AtomicCreateResult> {
        let location = parse(path)?;
        if location.key.is_empty() {
            return Err(not_a_file(&location));
        }
        if self.api.put(&location.key, bytes, true)? {
            Ok(AtomicCreateResult::Published {
                durability: PublicationDurability::Durable,
            })
        } else {
            Ok(AtomicCreateResult::Existing(self.read_object(&location)?))
        }
    }

    fn supports_atomic_replace(&self) -> bool {
        true
    }

    async fn input_version(&self, path: &Path) -> io::Result<(String, u64)> {
        self.version(&parse(path)?)
    }

    async fn read_version(
        &self,
        path: &Path,
        version: &str,
        size: u64,
        _snapshot: &str,
    ) -> io::Result<Vec<u8>> {
        self.read_pinned(&parse(path)?, version, size, 0..size)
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
        let range = extent(size, offset, length)?;
        self.read_pinned(&parse(path)?, version, size, range)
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
        let bytes = self.read_pinned(&parse(path)?, version, size, range)?;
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
        Ok(Some(Box::new(StagedObject {
            api: Arc::clone(&self.api),
            location,
            data: Vec::new(),
        })))
    }
}

/// A staged replacement: bytes collect in memory and publish with one upload,
/// so a failed upload leaves the previous object in place.
struct StagedObject {
    api: Arc<dyn ObjectApi>,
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
        self.api
            .put(&self.location.key, &self.data, false)
            .map(|_| ())
            .map_err(FsPublicationFailure::not_published)
    }
}

/// A read-only handle that fetches the object in blocks as it is read.
struct ObjectReader {
    api: Arc<dyn ObjectApi>,
    location: RemoteLocation,
    size: u64,
    position: u64,
    block_start: u64,
    block: Vec<u8>,
}

impl Read for ObjectReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.position >= self.size || buf.is_empty() {
            return Ok(0);
        }
        let block_end = self.block_start + self.block.len() as u64;
        if self.position < self.block_start || self.position >= block_end {
            let end = (self.position + BLOCK_BYTES).min(self.size);
            self.block = match self
                .api
                .get(&self.location.key, Some(self.position..end), None)?
            {
                Some((bytes, _)) => bytes,
                None => return Err(changed(&self.location)),
            };
            self.block_start = self.position;
            if self.block.is_empty() {
                return Ok(0);
            }
        }
        let offset = (self.position - self.block_start) as usize;
        let amount = (self.block.len() - offset).min(buf.len());
        buf[..amount].copy_from_slice(&self.block[offset..offset + amount]);
        self.position += amount as u64;
        Ok(amount)
    }
}

impl Write for ObjectReader {
    fn write(&mut self, _buf: &[u8]) -> io::Result<usize> {
        Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!("'{}' is open for reading", self.location),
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
            SeekFrom::End(offset) => self.size.checked_add_signed(offset),
            SeekFrom::Current(offset) => self.position.checked_add_signed(offset),
        }
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "seek before start"))?;
        self.position = target;
        Ok(target)
    }
}

#[async_trait(?Send)]
impl FileHandle for ObjectReader {
    async fn metadata_async(&self) -> io::Result<FsMetadata> {
        Ok(FsMetadata::new(FsFileType::File, self.size, None, false))
    }
}

/// A writable handle: the object's bytes in memory, uploaded on flush and on
/// close.
struct ObjectWriter {
    api: Arc<dyn ObjectApi>,
    location: RemoteLocation,
    data: Vec<u8>,
    position: usize,
    append: bool,
    dirty: bool,
}

impl ObjectWriter {
    fn upload(&mut self) -> io::Result<()> {
        if self.dirty {
            self.api.put(&self.location.key, &self.data, false)?;
            self.dirty = false;
        }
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
        }
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "seek before start"))?;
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
        self.upload()
    }
}

impl Drop for ObjectWriter {
    fn drop(&mut self) {
        if let Err(err) = self.upload() {
            log::error!("upload of '{}' failed on close: {err}", self.location);
        }
    }
}
