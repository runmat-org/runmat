//! A private transaction view. MemoryFS owns only the paths, directories,
//! permissions, versions and small extent records. All payloads live in the
//! selected disposable scratch object; no scratch path is a project path.
use super::SelectedScratch;
use crate::{
    memory::scope::{next_transaction_file, private_transaction, publish_scratch_index},
    provider_path::normalize_virtual_path,
    workspace::{
        publication_digest, WorkspaceCaptureRequest, WorkspaceEdit, WorkspacePublicationOutcome,
        WorkspacePublicationRequest, WorkspaceSnapshot,
    },
    workspace_access::{LocalWorkspaceAuthority, WorkspaceAccess, WorkspaceResourceLimit},
    AtomicCreateResult, DirEntry, FileHandle, FsMetadata, FsPathNamespace, FsProvider,
    MemoryFsProvider, OpenFlags, PublicationDurability,
};
use async_trait::async_trait;
use std::{
    io::{self, ErrorKind, Read, Seek, SeekFrom, Write},
    path::{Component, Path, PathBuf},
    sync::{Arc, Mutex, MutexGuard},
};

#[derive(Clone)]
pub(in crate::workspace_access::transaction) struct ScratchView {
    root: PathBuf,
    index: MemoryFsProvider,
    arena: Arc<Mutex<Arena>>,
    maximum: u64,
}

struct Arena {
    scratch: SelectedScratch,
    writer: bool,
    retained: u64,
}

#[derive(Clone, Copy, Default)]
struct Extent {
    start: u64,
    len: u64,
}

impl Extent {
    fn decode(bytes: &[u8]) -> io::Result<Self> {
        let record: &[u8; 16] = bytes
            .try_into()
            .map_err(|_| io::Error::other("invalid private workspace extent"))?;
        Ok(Self {
            start: u64::from_le_bytes(record[..8].try_into().expect("fixed scratch record")),
            len: u64::from_le_bytes(record[8..].try_into().expect("fixed scratch record")),
        })
    }
    fn encode(self) -> [u8; 16] {
        let mut record = [0; 16];
        record[..8].copy_from_slice(&self.start.to_le_bytes());
        record[8..].copy_from_slice(&self.len.to_le_bytes());
        record
    }
    fn at(self, offset: u64) -> io::Result<u64> {
        self.start
            .checked_add(offset)
            .ok_or_else(|| io::Error::other("scratch extent overflow"))
    }
}

impl ScratchView {
    pub(in crate::workspace_access::transaction) fn new(
        root: &Path,
        scratch: SelectedScratch,
        maximum: u64,
    ) -> io::Result<Self> {
        let retained = 4 * crate::workspace::streaming::MAX_WORKSPACE_HOST_PART_BYTES as u64;
        bound(retained, maximum)?;
        Ok(Self {
            root: root.to_path_buf(),
            index: private_transaction(root)?,
            arena: Arc::new(Mutex::new(Arena {
                scratch,
                writer: false,
                retained,
            })),
            maximum,
        })
    }
    pub(in crate::workspace_access::transaction) fn retire(&self) {
        if let Ok(mut arena) = self.arena() {
            let _ = arena.scratch.retire();
        }
    }
    pub(in crate::workspace_access::transaction) fn next_file(
        &self,
        after: &Path,
    ) -> io::Result<Option<PathBuf>> {
        let _arena = self.current()?;
        next_transaction_file(&self.index, &self.root, after)
    }
    pub(in crate::workspace_access::transaction) fn reserve_baseline(
        &self,
        path: &Path,
    ) -> io::Result<()> {
        let mut arena = self.unoccupied()?;
        let required = arena
            .retained
            .saturating_add(160)
            .saturating_add(path.as_os_str().len() as u64);
        bound(required, self.maximum)?;
        arena.retained = required;
        Ok(())
    }
    pub(in crate::workspace_access::transaction) fn metadata_sync(
        &self,
        path: &Path,
    ) -> io::Result<FsMetadata> {
        let path = self.path(path)?;
        let _arena = self.current()?;
        let metadata = self.index.metadata_project_path(&path)?;
        if !metadata.is_file() {
            return Ok(metadata);
        }
        Ok(FsMetadata::new(
            metadata.file_type(),
            self.extent(&path)?.len,
            metadata.modified(),
            metadata.is_readonly(),
        ))
    }
    pub(in crate::workspace_access::transaction) fn readonly(
        &self,
        path: &Path,
        readonly: bool,
    ) -> io::Result<()> {
        let path = self.path(path)?;
        let _arena = self.unoccupied()?;
        self.index.set_readonly_project_path(path, readonly)
    }
    fn path(&self, path: &Path) -> io::Result<PathBuf> {
        let path = normalize_virtual_path(path)?;
        if path.starts_with(&self.root) {
            Ok(path)
        } else {
            Err(denied("scratch path escapes its captured root"))
        }
    }
    fn extent(&self, path: &Path) -> io::Result<Extent> {
        Extent::decode(&self.index.read_project_path(path)?)
    }
    fn arena(&self) -> io::Result<MutexGuard<'_, Arena>> {
        self.arena
            .try_lock()
            .map_err(|_| io::Error::other("workspace scratch is busy or its lock is poisoned"))
    }
    fn current(&self) -> io::Result<MutexGuard<'_, Arena>> {
        let mut arena = self.arena()?;
        arena.scratch.extent()?;
        Ok(arena)
    }
    fn unoccupied(&self) -> io::Result<MutexGuard<'_, Arena>> {
        let arena = self.current()?;
        if arena.writer {
            return Err(denied("private scratch view already has a writer"));
        }
        Ok(arena)
    }
    fn charge(&self, arena: &mut Arena, path: &Path) -> io::Result<()> {
        let allowance = |path: &Path| {
            (path.as_os_str().len() as u64)
                .saturating_mul(8)
                .saturating_add(512)
        };
        let mut required = arena.retained.saturating_add(allowance(path));
        // MemoryFS materializes each missing parent. Include those owned
        // paths, including repeated prefixes, before publishing the file.
        for parent in path.ancestors().skip(1).take_while(|p| *p != self.root) {
            if self.index.metadata_project_path(parent).is_ok() {
                break;
            }
            required = required.saturating_add(allowance(parent));
        }
        bound(required, self.maximum)?;
        arena.retained = required;
        Ok(())
    }
    fn copy_extent(arena: &mut Arena, source: Extent) -> io::Result<Extent> {
        let extent = Extent {
            start: arena.scratch.extent()?,
            len: source.len,
        };
        let mut buffer = vec![
            0;
            source
                .len
                .min(crate::workspace::streaming::MAX_WORKSPACE_HOST_PART_BYTES as u64)
                as usize
        ];
        let mut offset = 0;
        while offset < source.len {
            let part = (source.len - offset).min(buffer.len() as u64) as usize;
            let actual = arena
                .scratch
                .read_at(source.at(offset)?, &mut buffer[..part])?;
            write_all_at(&mut arena.scratch, extent.at(offset)?, &buffer[..actual])?;
            offset += actual as u64;
        }
        Ok(extent)
    }
    fn append(arena: &mut Arena, bytes: &[u8]) -> io::Result<Extent> {
        let start = arena.scratch.extent()?;
        let end = start.checked_add(bytes.len() as u64).ok_or_else(|| {
            io::Error::new(ErrorKind::InvalidInput, "scratch write offset overflow")
        })?;
        arena.scratch.check_write_end(end)?;
        write_all_at(&mut arena.scratch, start, bytes)?;
        Ok(Extent {
            start,
            len: bytes.len() as u64,
        })
    }
    fn read_extent(arena: &mut Arena, extent: Extent) -> io::Result<Vec<u8>> {
        let len = usize::try_from(extent.len).map_err(io::Error::other)?;
        let mut output = Vec::new();
        output.try_reserve_exact(len).map_err(io::Error::other)?;
        output.resize(len, 0);
        let mut offset = 0;
        while offset < len {
            let count = arena
                .scratch
                .read_at(extent.at(offset as u64)?, &mut output[offset..])?;
            offset += count;
        }
        Ok(output)
    }
    fn read_owned(&self, path: &Path, maximum: u64) -> io::Result<Vec<u8>> {
        let extent = self.metadata_sync(path)?.len();
        bound(extent, maximum.min(self.remaining()?))?;
        let len = usize::try_from(extent).map_err(io::Error::other)?;
        let mut buffer = Vec::new();
        buffer.try_reserve_exact(len).map_err(io::Error::other)?;
        buffer.resize(len, 0);
        self.open(
            path,
            &OpenFlags {
                read: true,
                ..Default::default()
            },
        )?
        .read_exact(&mut buffer)?;
        Ok(buffer)
    }
    fn remaining(&self) -> io::Result<u64> {
        Ok(self.maximum.saturating_sub(self.current()?.retained))
    }
    fn write_owned(&self, path: &Path, bytes: &[u8], create_new: bool) -> io::Result<()> {
        let mut writer = self.open(
            path,
            &OpenFlags {
                write: true,
                create: !create_new,
                create_new,
                truncate: true,
                ..Default::default()
            },
        )?;
        writer.write_all(bytes)?;
        writer.flush()
    }
    pub(in crate::workspace_access::transaction) fn open_capture(
        &self,
        path: &Path,
        flags: &OpenFlags,
    ) -> io::Result<Box<dyn FileHandle>> {
        self.open_private(path, flags, false)
    }
    fn open_private(
        &self,
        path: &Path,
        flags: &OpenFlags,
        commit_on_drop: bool,
    ) -> io::Result<Box<dyn FileHandle>> {
        let path = self.path(path)?;
        let writing =
            flags.write || flags.append || flags.truncate || flags.create || flags.create_new;
        let mut arena = if writing {
            self.unoccupied()?
        } else {
            self.current()?
        };
        let existing = match self.index.metadata_project_path(&path) {
            Ok(meta) if meta.is_file() => {
                if flags.create_new {
                    return Err(io::Error::new(
                        ErrorKind::AlreadyExists,
                        "private scratch file exists",
                    ));
                }
                if writing && meta.is_readonly() {
                    return Err(denied("captured file is read-only"));
                }
                Some(self.extent(&path)?)
            }
            Ok(_) => {
                return Err(io::Error::new(
                    ErrorKind::InvalidInput,
                    "private scratch path is not a file",
                ))
            }
            Err(error)
                if error.kind() == ErrorKind::NotFound && (flags.create || flags.create_new) =>
            {
                None
            }
            Err(error) => return Err(error),
        };
        if existing.is_none() {
            self.charge(&mut arena, &path)?;
        }
        let extent = if writing && (flags.truncate || existing.is_none()) {
            Extent {
                start: arena.scratch.extent()?,
                len: 0,
            }
        } else {
            existing.expect("admitted scratch file")
        };
        if writing {
            arena.writer = true;
        }
        let offset = if flags.append { extent.len } else { 0 };
        Ok(Box::new(ScratchFile {
            view: self.clone(),
            path,
            extent,
            offset,
            writing,
            append: flags.append,
            sealed: writing && existing.is_some() && !flags.truncate,
            dirty: writing && (flags.truncate || existing.is_none()),
            failed: false,
            commit_on_drop,
        }))
    }
}

#[async_trait(?Send)]
impl FsProvider for ScratchView {
    fn path_namespace(&self) -> FsPathNamespace {
        FsPathNamespace::VirtualRooted
    }
    fn current_dir_override(&self) -> Option<PathBuf> {
        self.index.current_dir_override()
    }
    fn workspace_access(
        &self,
        root: &Path,
        writable: bool,
        maximum: u64,
    ) -> io::Result<Box<dyn WorkspaceAccess>> {
        let _arena = self.current()?;
        let root = self.path(root)?;
        let index = self.index.workspace_access(&root, writable, maximum)?;
        Ok(Box::new(Scope {
            view: self.clone(),
            root,
            writable,
            maximum,
            index,
        }))
    }
    fn open(&self, path: &Path, flags: &OpenFlags) -> io::Result<Box<dyn FileHandle>> {
        self.open_private(path, flags, true)
    }
    async fn read(&self, path: &Path) -> io::Result<Vec<u8>> {
        self.read_owned(path, self.maximum)
    }
    async fn write(&self, path: &Path, bytes: &[u8]) -> io::Result<()> {
        self.write_owned(path, bytes, false)
    }
    async fn metadata(&self, path: &Path) -> io::Result<FsMetadata> {
        self.metadata_sync(path)
    }
    async fn symlink_metadata(&self, path: &Path) -> io::Result<FsMetadata> {
        self.metadata_sync(path)
    }
    async fn read_dir(&self, path: &Path) -> io::Result<Vec<DirEntry>> {
        let path = self.path(path)?;
        let arena = self.current()?;
        let index = self.index.workspace_access(&path, false, self.maximum)?;
        index.read_dir(
            Path::new("."),
            &path,
            self.maximum.saturating_sub(arena.retained),
        )
    }
    async fn canonicalize(&self, path: &Path) -> io::Result<PathBuf> {
        let path = self.path(path)?;
        self.metadata_sync(&path)?;
        Ok(path)
    }
    async fn remove_file(&self, path: &Path) -> io::Result<()> {
        let path = self.path(path)?;
        let _arena = self.unoccupied()?;
        if !self.index.metadata_project_path(&path)?.is_file() {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                "private scratch path is not a file",
            ));
        }
        self.index.remove_project_path(path, false)
    }
    async fn create_dir(&self, path: &Path) -> io::Result<()> {
        self.directory(path, false)
    }
    async fn create_dir_all(&self, path: &Path) -> io::Result<()> {
        self.directory(path, true)
    }
    async fn remove_dir(&self, path: &Path) -> io::Result<()> {
        self.remove_directory(path, false)
    }
    async fn remove_dir_all(&self, path: &Path) -> io::Result<()> {
        self.remove_directory(path, true)
    }
    async fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        let from = self.path(from)?;
        let to = self.path(to)?;
        let mut arena = self.unoccupied()?;
        self.charge(&mut arena, &to)?;
        self.index.rename_project_path(from, to)
    }
    async fn set_readonly(&self, path: &Path, readonly: bool) -> io::Result<()> {
        self.readonly(path, readonly)
    }
    async fn atomic_create_new(&self, path: &Path, bytes: &[u8]) -> io::Result<AtomicCreateResult> {
        self.create_atomic(path, bytes, self.maximum)
    }
}

impl ScratchView {
    fn directory(&self, path: &Path, recursive: bool) -> io::Result<()> {
        let path = self.path(path)?;
        let mut arena = self.unoccupied()?;
        if self.index.metadata_project_path(&path).is_err() {
            self.charge(&mut arena, &path)?;
        }
        self.index.create_dir_project_path(path, recursive)
    }
    fn remove_directory(&self, path: &Path, recursive: bool) -> io::Result<()> {
        let path = self.path(path)?;
        let _arena = self.unoccupied()?;
        if path == self.root || !self.index.metadata_project_path(&path)?.is_dir() {
            return Err(denied(
                "cannot remove captured root or non-directory as scratch directory",
            ));
        }
        self.index.remove_project_path(path, recursive)
    }
    fn create_atomic(
        &self,
        path: &Path,
        bytes: &[u8],
        maximum: u64,
    ) -> io::Result<AtomicCreateResult> {
        bound(bytes.len() as u64, maximum)?;
        match self.write_owned(path, bytes, true) {
            Ok(()) => Ok(AtomicCreateResult::Published {
                durability: PublicationDurability::AtomicVisibility,
            }),
            Err(error) if error.kind() == ErrorKind::AlreadyExists => self
                .read_owned(path, maximum)
                .map(AtomicCreateResult::Existing),
            Err(error) => Err(error),
        }
    }
}

struct ScratchFile {
    view: ScratchView,
    path: PathBuf,
    extent: Extent,
    offset: u64,
    writing: bool,
    append: bool,
    sealed: bool,
    dirty: bool,
    failed: bool,
    commit_on_drop: bool,
}
impl Read for ScratchFile {
    fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> {
        let mut arena = self.view.current()?;
        let length = (self.extent.len.saturating_sub(self.offset)).min(bytes.len() as u64) as usize;
        if length == 0 {
            return Ok(0);
        }
        let count = arena
            .scratch
            .read_at(self.extent.at(self.offset)?, &mut bytes[..length])?;
        self.offset += count as u64;
        Ok(count)
    }
}
impl Write for ScratchFile {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if !self.writing || self.failed {
            return Err(denied("private scratch handle is not writable"));
        }
        let result = self.write_part(bytes);
        self.failed = result.is_err();
        result
    }
    fn flush(&mut self) -> io::Result<()> {
        if self.failed {
            return Err(io::Error::other(
                "a failed scratch write cannot publish an extent",
            ));
        }
        let mut arena = self.view.current()?;
        if self.dirty {
            if self.extent.len != 0 {
                arena.scratch.flush()?;
            }
            self.view
                .index
                .write_project_path(&self.path, &self.extent.encode())?;
            self.sealed = true;
            self.dirty = false;
        }
        Ok(())
    }
}
impl ScratchFile {
    fn write_part(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let mut arena = self.view.current()?;
        if bytes.is_empty() {
            return Ok(0);
        }
        if self.append {
            self.offset = self.extent.len;
        }
        let start = if self.sealed {
            arena.scratch.extent()?
        } else {
            self.extent.start
        };
        let count = bytes
            .len()
            .min(crate::workspace::streaming::MAX_WORKSPACE_HOST_PART_BYTES);
        let end = self
            .offset
            .checked_add(count as u64)
            .and_then(|end| start.checked_add(end.max(self.extent.len)))
            .ok_or_else(|| {
                io::Error::new(ErrorKind::InvalidInput, "scratch write offset overflow")
            })?;
        arena.scratch.check_write_end(end)?;
        if self.sealed {
            self.extent = ScratchView::copy_extent(&mut arena, self.extent)?;
            self.sealed = false;
        }
        if self.offset > self.extent.len {
            const ZEROS: [u8; 4096] = [0; 4096];
            while self.extent.len < self.offset {
                let length = (self.offset - self.extent.len).min(ZEROS.len() as u64) as usize;
                let count = arena
                    .scratch
                    .write_at(self.extent.at(self.extent.len)?, &ZEROS[..length])?;
                self.extent.len += count as u64;
            }
        }
        let count = arena
            .scratch
            .write_at(self.extent.at(self.offset)?, &bytes[..count])?;
        self.offset += count as u64;
        self.extent.len = self.extent.len.max(self.offset);
        self.dirty = true;
        Ok(count)
    }
}
impl Seek for ScratchFile {
    fn seek(&mut self, position: SeekFrom) -> io::Result<u64> {
        let _arena = self.view.current()?;
        self.offset = match position {
            SeekFrom::Start(offset) => Some(offset),
            SeekFrom::Current(offset) => self.offset.checked_add_signed(offset),
            SeekFrom::End(offset) => self.extent.len.checked_add_signed(offset),
        }
        .ok_or_else(|| io::Error::new(ErrorKind::InvalidInput, "invalid scratch seek"))?;
        Ok(self.offset)
    }
}
impl FileHandle for ScratchFile {}
impl Drop for ScratchFile {
    fn drop(&mut self) {
        if self.writing {
            // Ordinary private writers retain MemoryFS close semantics. A
            // download may write until a late digest mismatch; its own sink
            // publishes only on the transfer's verified, explicit flush.
            if self.commit_on_drop && self.dirty && !self.failed {
                let _ = self.flush();
            }
            if let Ok(mut arena) = self.view.arena() {
                arena.writer = false;
            }
        }
    }
}

struct Scope {
    view: ScratchView,
    root: PathBuf,
    writable: bool,
    maximum: u64,
    index: Box<dyn WorkspaceAccess>,
}
impl Scope {
    fn path(&self, relative: &Path) -> io::Result<PathBuf> {
        if relative
            .components()
            .any(|part| !matches!(part, Component::Normal(_) | Component::CurDir))
        {
            return Err(denied("path escapes scratch access"));
        }
        Ok(self.root.join(relative))
    }
    fn writable(&self) -> io::Result<()> {
        if self.writable {
            Ok(())
        } else {
            Err(denied("scratch access is read-only"))
        }
    }
    fn publish_index(
        &self,
        mut request: WorkspacePublicationRequest,
        maximum: u64,
    ) -> io::Result<WorkspacePublicationOutcome> {
        if request.root != Path::new("/") && request.root != Path::new(".") {
            return Err(denied("publication root must be scope-relative"));
        }
        let payload = request.edits.iter().try_fold(0u64, |total, edit| {
            let bytes = match edit {
                WorkspaceEdit::Write { bytes, .. } => bytes.len() as u64,
                _ => 0,
            };
            total
                .checked_add(bytes)
                .ok_or_else(|| io::Error::other("scratch edit bytes overflow"))
        })?;
        bound(payload, maximum)?;
        request.root = self.root.clone();
        let mut arena = self.view.unoccupied()?;
        bound(arena.retained.saturating_mul(2), self.view.maximum)?;
        if let Some(previous) = self.view.index.lookup_local(&request)? {
            return Ok(previous);
        }
        let digest = publication_digest(&request)?;
        for edit in &mut request.edits {
            match edit {
                WorkspaceEdit::Write { path, bytes } => {
                    self.view.charge(&mut arena, &self.path(path)?)?;
                    *bytes = ScratchView::append(&mut arena, bytes)?.encode().to_vec();
                }
                WorkspaceEdit::Rename { to, .. } => {
                    self.view.charge(&mut arena, &self.path(to)?)?
                }
                WorkspaceEdit::Remove { .. } => {}
            }
        }
        bound(arena.retained.saturating_mul(2), self.view.maximum)?;
        arena.scratch.flush()?;
        // The scope was opened with the run's admitted bytes; they are its budget.
        let budget = crate::workspace::WorkspaceBudget::admitted(maximum, 0)?;
        publish_scratch_index(&self.view.index, request, digest, budget)
    }
}
impl WorkspaceAccess for Scope {
    fn read(&self, path: &Path, maximum: u64) -> io::Result<Vec<u8>> {
        self.view
            .read_owned(&self.path(path)?, self.maximum.min(maximum))
    }
    fn open_read(&self, path: &Path) -> io::Result<Box<dyn FileHandle>> {
        self.view.open(
            &self.path(path)?,
            &OpenFlags {
                read: true,
                ..Default::default()
            },
        )
    }
    fn metadata(&self, path: &Path) -> io::Result<FsMetadata> {
        self.view.metadata_sync(&self.path(path)?)
    }
    fn read_dir(&self, path: &Path, prefix: &Path, maximum: u64) -> io::Result<Vec<DirEntry>> {
        let arena = self.view.current()?;
        self.index.read_dir(
            path,
            prefix,
            maximum
                .min(self.maximum)
                .min(self.view.maximum.saturating_sub(arena.retained)),
        )
    }
    fn create_dir_all(&self, path: &Path) -> io::Result<()> {
        self.writable()?;
        self.view.directory(&self.path(path)?, true)
    }
    fn remove_file(&self, path: &Path) -> io::Result<()> {
        self.writable()?;
        let _arena = self.view.unoccupied()?;
        self.index.remove_file(path)
    }
    fn remove_dir(&self, path: &Path) -> io::Result<()> {
        self.writable()?;
        self.view.remove_directory(&self.path(path)?, false)
    }
    fn atomic_create_new(
        &self,
        path: &Path,
        bytes: &[u8],
        maximum: u64,
    ) -> io::Result<AtomicCreateResult> {
        self.writable()?;
        self.view
            .create_atomic(&self.path(path)?, bytes, maximum.min(self.maximum))
    }
    fn synchronize_immutable(&self, path: &Path) -> io::Result<()> {
        let mut arena = self.view.current()?;
        self.index.synchronize_immutable(path)?;
        arena.scratch.flush()
    }
    fn capture(
        &self,
        mut request: WorkspaceCaptureRequest,
        maximum: u64,
    ) -> io::Result<WorkspaceSnapshot> {
        let mut arena = self.view.current()?;
        let available = self
            .view
            .maximum
            .saturating_sub(arena.retained.saturating_mul(2));
        let limit = maximum
            .min(self.maximum)
            .min(request.max_bytes)
            .min(available);
        request.max_bytes = available;
        let mut snapshot = self.index.capture(request, available)?;
        let mut size = 0u64;
        for file in &mut snapshot.files {
            let extent = Extent::decode(&file.bytes)?;
            size = size
                .checked_add(extent.len)
                .ok_or_else(|| io::Error::other("scratch snapshot byte overflow"))?;
            bound(size, limit)?;
            file.bytes = ScratchView::read_extent(&mut arena, extent)?;
        }
        Ok(snapshot)
    }
    fn publish(
        &self,
        request: WorkspacePublicationRequest,
        maximum: u64,
    ) -> io::Result<WorkspacePublicationOutcome> {
        self.writable()?;
        self.publish_index(request, maximum.min(self.maximum))
    }
}

fn bound(required_bytes: u64, maximum_bytes: u64) -> io::Result<()> {
    if required_bytes > maximum_bytes {
        Err(io::Error::new(
            ErrorKind::InvalidInput,
            WorkspaceResourceLimit {
                required_bytes,
                maximum_bytes,
            },
        ))
    } else {
        Ok(())
    }
}
fn write_all_at(
    scratch: &mut SelectedScratch,
    mut offset: u64,
    mut bytes: &[u8],
) -> io::Result<()> {
    while !bytes.is_empty() {
        let count = scratch.write_at(offset, bytes)?;
        offset += count as u64;
        bytes = &bytes[count..];
    }
    Ok(())
}
fn denied(detail: &'static str) -> io::Error {
    io::Error::new(ErrorKind::PermissionDenied, detail)
}
