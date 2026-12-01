mod owned;

use super::{
    inventory::{authority, virtual_name, Inventory},
    normalize, InputManifest, InputSnapshotReference, PinnedContent, PinnedEntry, PinnedInputPage,
    RunInputSelection,
};
use crate::{
    AtomicCreateResult, AtomicReplaceOutcome, DataManifestDescriptor, DataManifestRequest,
    DirEntry, FileHandle, FsFileType, FsMetadata, FsProvider, OpenFlags,
};
use async_trait::async_trait;
use std::{
    collections::BTreeMap,
    io::{self, Cursor, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    sync::{Arc, Mutex, Weak},
};

pub struct PinnedFsProvider {
    base: Arc<dyn FsProvider>,
    input_generation: Arc<()>,
    snapshot: String,
    inventory: Inventory,
    outputs: super::output::OutputRegistry,
    mounts: super::mounts::ReadonlyMounts,
}
impl PinnedFsProvider {
    pub(crate) fn snapshot_identity(&self) -> &str {
        &self.snapshot
    }
    /// Internal identity check for a local captured execution scope. Never
    /// expose or substitute the original live provider through this port.
    pub(crate) fn base_matches(&self, provider: &Arc<dyn FsProvider>) -> bool {
        Arc::ptr_eq(&self.base, provider)
    }
    pub fn new(base: Arc<dyn FsProvider>, manifest: InputManifest) -> io::Result<Self> {
        let snapshot = manifest.snapshot_id.clone();
        Ok(Self::with_inventory(
            base,
            snapshot,
            Inventory::Inline(Arc::new(manifest.index()?)),
        ))
    }

    pub fn from_selection(
        base: Arc<dyn FsProvider>,
        selection: RunInputSelection,
    ) -> io::Result<Self> {
        match selection {
            RunInputSelection::Inline(manifest) => Self::new(base, manifest),
            RunInputSelection::Snapshot(reference) => Self::from_snapshot(base, reference),
        }
    }

    pub fn from_snapshot(
        base: Arc<dyn FsProvider>,
        reference: InputSnapshotReference,
    ) -> io::Result<Self> {
        let id = &reference.snapshot_id;
        if !id.strip_prefix("snap_").is_some_and(|suffix| {
            suffix.len() == 32
                && suffix
                    .bytes()
                    .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
        }) || base.path_namespace() != crate::FsPathNamespace::VirtualRooted
        {
            return Err(super::invalid("invalid pinned run snapshot reference"));
        }
        authority(base.as_ref())?;
        Ok(Self::with_inventory(
            base,
            reference.snapshot_id,
            Inventory::Snapshot,
        ))
    }

    fn with_inventory(base: Arc<dyn FsProvider>, snapshot: String, inventory: Inventory) -> Self {
        Self {
            base,
            input_generation: Arc::new(()),
            snapshot,
            inventory,
            outputs: Arc::new(Mutex::new(BTreeMap::new())),
            mounts: Default::default(),
        }
    }

    /// Whether an inline inventory lists this path. Collaborative snapshots
    /// answer only asynchronously and list no remote locations.
    pub(crate) fn lists_input(&self, path: &Path) -> bool {
        let Inventory::Inline(entries) = &self.inventory else {
            return false;
        };
        normalize(path).is_ok_and(|path| entries.contains_key(&path))
    }

    /// The provider that holds a listed input's bytes: the backend of a
    /// remote location, else the provider the inputs were pinned from.
    fn source(&self, path: &Path) -> io::Result<Arc<dyn FsProvider>> {
        match crate::remote_location::pinned_backend(path) {
            Some(backend) => backend,
            None => Ok(self.base.clone()),
        }
    }

    pub(crate) fn input_generation(&self) -> Weak<()> {
        Arc::downgrade(&self.input_generation)
    }

    /// Retain only the same base and immutable inventory. The enclosing
    /// read-only scope never exposes this projected provider for mutation.
    pub(crate) fn immutable_input_view(&self) -> Self {
        Self {
            base: self.base.clone(),
            input_generation: self.input_generation.clone(),
            snapshot: self.snapshot.clone(),
            inventory: self.inventory.clone(),
            outputs: Arc::new(Mutex::new(BTreeMap::new())),
            mounts: Default::default(),
        }
    }

    pub(crate) async fn explicit_entry(&self, path: &Path) -> io::Result<PinnedEntry> {
        let path = normalize(path)?;
        let mut entry = self.input(&path).await?.ok_or_else(missing)?;
        entry.path = virtual_name(&path)?;
        Ok(entry)
    }

    pub(crate) async fn explicit_directory_page(
        &self,
        path: &Path,
        after: Option<&str>,
    ) -> io::Result<PinnedInputPage> {
        let path = normalize(path)?;
        if !self
            .input(&path)
            .await?
            .is_some_and(|entry| entry.is_directory())
        {
            return Err(missing());
        }
        self.inventory
            .directory_page(self.base.as_ref(), &self.snapshot, &path, after)
            .await
    }

    /// The selected caller has already resolved the immutable version against
    /// this provider's inventory. Read one bounded part, or refuse.
    pub(crate) async fn read_selected_version_range(
        &self,
        path: &Path,
        version: &str,
        size: u64,
        offset: u64,
        length: usize,
    ) -> io::Result<Vec<u8>> {
        if length > crate::workspace::streaming::MAX_WORKSPACE_HOST_PART_BYTES
            || offset
                .checked_add(length as u64)
                .is_none_or(|end| end > size)
        {
            return Err(super::invalid(
                "immutable input range exceeds its admitted extent",
            ));
        }
        let data = self
            .source(path)?
            .read_version_range(path, version, size, &self.snapshot, offset, length)
            .await?;
        if data.len() != length {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "immutable input range length mismatch",
            ));
        }
        Ok(data)
    }

    pub(crate) fn supports_selected_version_range_into(&self, path: &Path) -> bool {
        self.source(path)
            .is_ok_and(|source| source.supports_version_range_into())
    }

    /// The selected file receipt has already resolved the version from this
    /// inventory. A non-admitted provider cannot use the allocating path here.
    pub(crate) fn read_selected_version_range_into(
        &self,
        path: &Path,
        version: &str,
        size: u64,
        offset: u64,
        destination: &mut [u8],
    ) -> io::Result<()> {
        use io::ErrorKind;
        let source = self.source(path)?;
        if !source.supports_version_range_into() {
            return Err(ErrorKind::Unsupported.into());
        }
        if destination.len() > crate::workspace::streaming::MAX_WORKSPACE_HOST_PART_BYTES
            || offset
                .checked_add(destination.len() as u64)
                .is_none_or(|end| end > size)
        {
            return Err(ErrorKind::InvalidInput.into());
        }
        source.read_version_range_into(path, version, size, &self.snapshot, offset, destination)
    }
    /// Read only a file explicitly in the input snapshot. Unlike ordinary
    /// execution reads, this never consults mounts or the output registry.
    pub(crate) async fn read_explicit_input(&self, path: &Path, limit: u64) -> io::Result<Vec<u8>> {
        let path = normalize(path)?;
        let entry = self.input(&path).await?.ok_or_else(missing)?;
        let PinnedContent::File { version_id, size } = &entry.content else {
            return Err(denied("input is a directory"));
        };
        if *size > limit {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "immutable input exceeds the admitted attachment size",
            ));
        }
        let bytes = self
            .source(&path)?
            .read_version(&path, version_id, *size, &self.snapshot)
            .await?;
        if bytes.len() as u64 != *size {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "immutable input length differs from manifest",
            ));
        }
        Ok(bytes)
    }
    /// Register only an acquired, verified, immutable dependency tree. Hosts
    /// retain its cache lease for this provider's lifetime. Workspace paths are
    /// never read through this port and overlapping mounts are rejected.
    pub async fn mount_readonly_dependency(
        &self,
        root: &Path,
        provider: Arc<dyn FsProvider>,
    ) -> io::Result<()> {
        let root = super::mounts::ReadonlyMounts::normalized_root(root, provider.as_ref())?;
        #[cfg(windows)]
        let project_path = !matches!(
            root.components().next(),
            Some(std::path::Component::Prefix(_))
        );
        #[cfg(not(windows))]
        let project_path = true;
        if project_path {
            let overlapped = match &self.inventory {
                Inventory::Inline(entries) => entries.iter().any(|(path, entry)| {
                    path.starts_with(&root) || (!entry.is_directory() && root.starts_with(path))
                }),
                Inventory::Snapshot => {
                    let mut overlapped = self.input(&root).await?.is_some();
                    if !overlapped {
                        for parent in root.ancestors().skip(1) {
                            if parent.as_os_str().is_empty() {
                                break;
                            }
                            if self
                                .input(parent)
                                .await?
                                .is_some_and(|entry| !entry.is_directory())
                            {
                                overlapped = true;
                                break;
                            }
                        }
                    }
                    overlapped
                }
            };
            if overlapped {
                return Err(denied("dependency mount overlaps execution inputs"));
            }
        }
        self.mounts.insert(root, provider, &self.outputs)
    }
    fn owns(&self, path: &Path) -> bool {
        self.outputs
            .lock()
            .expect("output ownership lock")
            .contains_key(path)
    }
    async fn input(&self, path: &Path) -> io::Result<Option<PinnedEntry>> {
        self.inventory
            .input(self.base.as_ref(), &self.snapshot, path)
            .await
    }
    async fn read_input_version(
        &self,
        path: &Path,
        version: &str,
        size: u64,
    ) -> io::Result<Vec<u8>> {
        let bytes = self
            .source(path)?
            .read_version(path, version, size, &self.snapshot)
            .await?;
        if bytes.len() as u64 != size {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "immutable input length differs from manifest",
            ));
        }
        Ok(bytes)
    }
    async fn mutable(&self, path: &Path) -> io::Result<()> {
        if self.input(path).await?.is_some() || self.mounts.intersects(path) {
            return Err(denied("execution inputs are immutable"));
        }
        Ok(())
    }
}
#[async_trait(?Send)]
impl FsProvider for PinnedFsProvider {
    /// Pinned inputs live in the namespace of the provider they were pinned from: a cloud
    /// project's rooted `/x` paths stay absolute on every host OS, including Windows.
    fn path_namespace(&self) -> crate::FsPathNamespace {
        self.base.path_namespace()
    }
    async fn data_manifest_descriptor(
        &self,
        request: &DataManifestRequest,
    ) -> io::Result<DataManifestDescriptor> {
        #[cfg(windows)]
        {
            let requested = if request.path.ends_with(".json") {
                PathBuf::from(&request.path)
            } else {
                PathBuf::from(&request.path).join("manifest.json")
            };
            if let Some((path, provider)) = self.mounts.native_access(&requested)? {
                if request.version.is_some() {
                    return Err(missing());
                }
                let bytes = provider.read(&path).await?;
                return serde_json::from_slice(&bytes)
                    .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error));
            }
        }
        let path = normalize(&if request.path.ends_with(".json") {
            PathBuf::from(&request.path)
        } else {
            PathBuf::from(&request.path).join("manifest.json")
        })?;
        if let Some(requested) = &request.version {
            let Some(PinnedEntry {
                content: PinnedContent::File { version_id, .. },
                ..
            }) = self.input(&path).await?
            else {
                return Err(missing());
            };
            if *requested != version_id {
                return Err(denied("dataset version differs from the input snapshot"));
            }
        }
        // Parse the existing typed descriptor projection from immutable bytes.
        // Never call the base provider's live metadata endpoint.
        let bytes = self.read(&path).await?;
        serde_json::from_slice(&bytes)
            .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))
    }
    fn current_dir_override(&self) -> Option<PathBuf> {
        Some(PathBuf::from("/"))
    }
    fn open(&self, _path: &Path, _flags: &OpenFlags) -> io::Result<Box<dyn FileHandle>> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "pinned inputs require asynchronous open",
        ))
    }
    async fn open_async(&self, path: &Path, flags: &OpenFlags) -> io::Result<Box<dyn FileHandle>> {
        #[cfg(windows)]
        if let Some((path, _)) = self.mounts.native_access(path)? {
            if flags.write || flags.append || flags.truncate || flags.create || flags.create_new {
                return Err(denied("execution inputs are immutable"));
            }
            return Ok(Box::new(InputHandle(Cursor::new(self.read(&path).await?))));
        }
        let path = normalize(path)?;
        if flags.write || flags.append || flags.truncate || flags.create || flags.create_new {
            self.mutable(&path).await?;
            if flags.create_new && self.owns(&path) {
                return Err(io::ErrorKind::AlreadyExists.into());
            }
            if !self.owns(&path) {
                if !flags.create && !flags.create_new {
                    return Err(missing());
                }
                if flags.create_new {
                    match self.atomic_create_new(&path, &[]).await? {
                        AtomicCreateResult::Published { .. } => (),
                        AtomicCreateResult::Existing(_) => {
                            return Err(io::ErrorKind::AlreadyExists.into())
                        }
                    }
                } else {
                    self.write(&path, &[]).await?;
                }
            }
            if flags.truncate {
                self.write(&path, &[]).await?;
            }
            let output = self
                .outputs
                .lock()
                .expect("output ownership lock")
                .get(&path)
                .cloned()
                .ok_or_else(missing)?;
            return Ok(Box::new(
                super::output::OutputHandle::open(
                    self.base.clone(),
                    self.outputs.clone(),
                    path,
                    output,
                    flags,
                )
                .await?,
            ));
        }
        if let Some(provider) = self.mounts.provider(&path) {
            return Ok(Box::new(InputHandle(Cursor::new(
                provider.read(&path).await?,
            ))));
        }
        if let Some(entry) = self.input(&path).await? {
            let PinnedContent::File { version_id, size } = entry.content else {
                return Err(denied("input is a directory"));
            };
            if matches!(&self.inventory, Inventory::Snapshot)
                && self.base.supports_sync_version_ranges()
            {
                return Ok(Box::new(super::ranges::VersionRangeHandle::new(
                    self.base.clone(),
                    path,
                    version_id,
                    size,
                    self.snapshot.clone(),
                )));
            }
            let bytes = self.read_input_version(&path, &version_id, size).await?;
            return Ok(Box::new(InputHandle(Cursor::new(bytes))));
        }
        let output = self
            .outputs
            .lock()
            .expect("output ownership lock")
            .get(&path)
            .cloned()
            .ok_or_else(missing)?;
        let bytes = output.read(self.base.as_ref(), &path).await?;
        Ok(Box::new(InputHandle(Cursor::new(bytes))))
    }
    async fn read(&self, path: &Path) -> io::Result<Vec<u8>> {
        #[cfg(windows)]
        if let Some((path, provider)) = self.mounts.native_access(path)? {
            return provider.read(&path).await;
        }
        let path = normalize(path)?;
        if let Some(provider) = self.mounts.provider(&path) {
            return provider.read(&path).await;
        }
        if let Some(entry) = self.input(&path).await? {
            let PinnedContent::File { version_id, size } = &entry.content else {
                return Err(denied("input is a directory"));
            };
            return self.read_input_version(&path, version_id, *size).await;
        }
        let output = self
            .outputs
            .lock()
            .expect("output ownership lock")
            .get(&path)
            .cloned()
            .ok_or_else(missing)?;
        output.read(self.base.as_ref(), &path).await
    }
    async fn write(&self, path: &Path, data: &[u8]) -> io::Result<()> {
        let path = normalize(path)?;
        self.mutable(&path).await?;
        let current = self
            .outputs
            .lock()
            .expect("output ownership lock")
            .get(&path)
            .cloned();
        let expected = current
            .as_ref()
            .map(super::output::Output::version)
            .transpose()?;
        let version = self.base.publish_output(&path, data, expected).await?;
        self.outputs.lock().expect("output ownership lock").insert(
            path,
            super::output::Output::File {
                version,
                size: data.len() as u64,
            },
        );
        Ok(())
    }

    async fn atomic_create_new(&self, path: &Path, data: &[u8]) -> io::Result<AtomicCreateResult> {
        let path = normalize(path)?;
        if self.input(&path).await?.is_some()
            || self.owns(&path)
            || self.mounts.provider(&path).is_some()
        {
            return Ok(AtomicCreateResult::Existing(self.read(&path).await?));
        }
        self.mutable(&path).await?;
        let version = self.base.publish_output(&path, data, None).await?;
        self.outputs.lock().expect("output ownership lock").insert(
            path,
            super::output::Output::File {
                version,
                size: data.len() as u64,
            },
        );
        Ok(AtomicCreateResult::Published {
            durability: crate::PublicationDurability::AtomicVisibility,
        })
    }

    /// Publish directly at the final path, creating it or replacing the
    /// exact version this execution owns. No temporary path is needed.
    async fn atomic_replace(&self, path: &Path, bytes: &[u8]) -> io::Result<AtomicReplaceOutcome> {
        self.write(path, bytes).await?;
        Ok(AtomicReplaceOutcome {
            durability: crate::PublicationDurability::AtomicVisibility,
            durability_diagnostic: None,
        })
    }

    async fn metadata(&self, path: &Path) -> io::Result<FsMetadata> {
        #[cfg(windows)]
        if let Some((path, provider)) = self.mounts.native_access(path)? {
            let metadata = provider.metadata(&path).await?;
            return Ok(FsMetadata::new_with_hash(
                metadata.file_type(),
                metadata.len(),
                metadata.modified(),
                true,
                metadata.hash().map(str::to_owned),
            ));
        }
        let path = normalize(path)?;
        if let Some(provider) = self.mounts.provider(&path) {
            let metadata = provider.metadata(&path).await?;
            return Ok(FsMetadata::new_with_hash(
                metadata.file_type(),
                metadata.len(),
                metadata.modified(),
                true,
                metadata.hash().map(str::to_owned),
            ));
        }
        if let Some(entry) = self.input(&path).await? {
            return Ok(FsMetadata::new(
                if entry.is_directory() {
                    FsFileType::Directory
                } else {
                    FsFileType::File
                },
                entry.size(),
                None,
                true,
            ));
        }
        self.outputs
            .lock()
            .expect("output ownership lock")
            .get(&path)
            .map(super::output::Output::metadata)
            .ok_or_else(missing)
    }
    async fn symlink_metadata(&self, path: &Path) -> io::Result<FsMetadata> {
        self.metadata(path).await
    }
    async fn read_dir(&self, path: &Path) -> io::Result<Vec<DirEntry>> {
        #[cfg(windows)]
        if let Some((path, provider)) = self.mounts.native_access(path)? {
            return provider.read_dir(&path).await;
        }
        let path = normalize(path)?;
        if let Some(provider) = self.mounts.provider(&path) {
            return provider.read_dir(&path).await;
        }
        if !self.metadata(&path).await?.is_dir() {
            return Err(missing());
        }
        let mut entries = self
            .inventory
            .directory(self.base.as_ref(), &self.snapshot, &path)
            .await?;
        let outputs: Vec<_> = self
            .outputs
            .lock()
            .expect("output ownership lock")
            .keys()
            .filter(|child| child.parent() == Some(path.as_path()))
            .cloned()
            .collect();
        for child in outputs {
            let metadata = self.metadata(&child).await?;
            entries.push(DirEntry::new(
                child.clone(),
                child.file_name().unwrap_or_default().into(),
                metadata.file_type(),
            ));
        }
        Ok(entries)
    }
    async fn canonicalize(&self, path: &Path) -> io::Result<PathBuf> {
        #[cfg(windows)]
        if let Some((path, _)) = self.mounts.native_access(path)? {
            self.metadata(&path).await?;
            return Ok(path);
        }
        let path = normalize(path)?;
        self.metadata(&path).await?;
        Ok(path)
    }
    async fn create_dir(&self, path: &Path) -> io::Result<()> {
        let path = normalize(path)?;
        if self
            .input(&path)
            .await?
            .is_some_and(|entry| entry.is_directory())
        {
            return Ok(());
        }
        self.mutable(&path).await?;
        self.base.create_dir(&path).await?;
        self.outputs
            .lock()
            .expect("output ownership lock")
            .insert(path, super::output::Output::Directory);
        Ok(())
    }
    async fn create_dir_all(&self, path: &Path) -> io::Result<()> {
        let path = normalize(path)?;
        let mut parts: Vec<_> = path.ancestors().map(Path::to_path_buf).collect();
        parts.reverse();
        for part in parts {
            if self.metadata(&part).await.is_err() {
                self.create_dir(&part).await?;
            }
        }
        Ok(())
    }
    async fn remove_file(&self, path: &Path) -> io::Result<()> {
        let path = normalize(path)?;
        self.mutable(&path).await?;
        let output = self
            .outputs
            .lock()
            .expect("output ownership lock")
            .get(&path)
            .cloned()
            .ok_or_else(missing)?;
        self.base.remove_output(&path, output.version()?).await?;
        self.outputs
            .lock()
            .expect("output ownership lock")
            .remove(&path);
        Ok(())
    }
    async fn remove_dir(&self, path: &Path) -> io::Result<()> {
        self.remove_owned_dir(path).await
    }
    async fn remove_dir_all(&self, path: &Path) -> io::Result<()> {
        self.remove_owned_dir_all(path).await
    }
    async fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        self.rename_owned(from, to).await
    }
    /// Owned file destinations are replaced by the exact version this
    /// execution published; anything else is refused before any change.
    async fn rename_replace(&self, from: &Path, to: &Path) -> io::Result<()> {
        self.rename_owned(from, to).await
    }
    async fn set_readonly(&self, _path: &Path, _readonly: bool) -> io::Result<()> {
        Err(denied("input permissions are immutable"))
    }
}
fn denied(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::PermissionDenied, message)
}
fn missing() -> io::Error {
    io::Error::new(
        io::ErrorKind::NotFound,
        "path is absent from the input snapshot",
    )
}
struct InputHandle(Cursor<Vec<u8>>);
impl Read for InputHandle {
    fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> {
        self.0.read(bytes)
    }
}
impl Seek for InputHandle {
    fn seek(&mut self, from: SeekFrom) -> io::Result<u64> {
        self.0.seek(from)
    }
}
impl Write for InputHandle {
    fn write(&mut self, _: &[u8]) -> io::Result<usize> {
        Err(denied("execution inputs are immutable"))
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}
#[async_trait(?Send)]
impl FileHandle for InputHandle {
    async fn metadata_async(&self) -> io::Result<FsMetadata> {
        Ok(FsMetadata::new(
            FsFileType::File,
            self.0.get_ref().len() as u64,
            None,
            true,
        ))
    }
}
