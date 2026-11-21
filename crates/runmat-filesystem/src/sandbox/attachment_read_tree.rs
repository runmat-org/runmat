//! A read-only native view of an already-materialized worker attachment tree.
//! The host supplies the exact admitted paths from its retained manifest.
//! This is not a project mount and never opens a workspace journal.

use super::local_files::LocalFiles;
use crate::{
    DirEntry, FileHandle, FsBoundedInput, FsFilePayloadContract, FsFileType, FsMetadata,
    FsProvider, FsResourceContract, FsResourceLease, FsResourceRevision, OpenFlags,
};
use async_trait::async_trait;
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::{self, Read, Seek, SeekFrom, Write},
    path::{Component, Path, PathBuf},
    sync::Arc,
};

pub struct SelectedAttachmentReadTree(Arc<ReadTree>);

struct ReadTree {
    root: PathBuf,
    local: LocalFiles,
    nodes: BTreeMap<PathBuf, Node>,
    live: Box<dyn Fn() -> bool + Send + Sync>,
    revision: FsResourceRevision,
}

struct Node {
    directory: bool,
    extent: u64,
    identity: Identity,
}

#[cfg(unix)]
type Identity = (u64, u64);
#[cfg(windows)]
use crate::native::windows_identity::Identity;

impl SelectedAttachmentReadTree {
    /// Capture the private stager's native path spellings and issued entries.
    /// The caller retains the attempt root and revokes `live` at teardown.
    pub fn capture(
        root: &Path,
        paths: &[PathBuf],
        live: impl Fn() -> bool + Send + Sync + 'static,
    ) -> io::Result<Self> {
        if !live() || !root.is_absolute() || fs::canonicalize(root)? != root {
            return Err(denied());
        }
        let local = LocalFiles::capture(root)?;
        let mut admitted = BTreeSet::from([root]);
        for path in paths {
            require_within(root, path)?;
            for directory in path.ancestors().take_while(|path| *path != root) {
                admitted.insert(directory);
            }
        }
        let mut nodes = BTreeMap::new();
        for path in admitted {
            let metadata = local.checked_metadata(path)?;
            let directory = metadata.is_dir();
            if !directory && !metadata.is_file() {
                return Err(denied());
            }
            let observed = identity_at(path, &metadata, directory)?;
            nodes.insert(
                path.to_owned(),
                Node {
                    directory,
                    extent: metadata.len(),
                    identity: observed,
                },
            );
        }
        if !live() {
            return Err(denied());
        }
        Ok(Self(Arc::new(ReadTree {
            root: root.to_owned(),
            local,
            nodes,
            live: Box::new(live),
            revision: FsResourceRevision::for_provider(
                "runmat.filesystem.worker-attachments",
                b"native-readonly-tree-v1",
            ),
        })))
    }

    fn node(&self, path: &Path) -> io::Result<&Node> {
        self.0.check_live()?;
        require_within(&self.0.root, path)?;
        self.0
            .nodes
            .get(path)
            .ok_or_else(|| io::Error::from(io::ErrorKind::NotFound))
    }

    fn metadata_checked(&self, path: &Path) -> io::Result<FsMetadata> {
        let node = self.node(path)?;
        let metadata = self.0.local.checked_metadata(path)?;
        let same_kind = if node.directory {
            metadata.is_dir()
        } else {
            metadata.is_file() && metadata.len() == node.extent
        };
        if !same_kind || identity_at(path, &metadata, node.directory)? != node.identity {
            return Err(denied());
        }
        self.0.check_live()?;
        Ok(FsMetadata::new(
            if node.directory {
                FsFileType::Directory
            } else {
                FsFileType::File
            },
            metadata.len(),
            metadata.modified().ok(),
            true,
        ))
    }

    fn open_read(&self, path: &Path) -> io::Result<FsBoundedInput> {
        let node = self.node(path)?;
        if node.directory {
            return Err(io::Error::from(io::ErrorKind::IsADirectory));
        }
        let (file, metadata) = self.0.local.open_checked_file(path)?.ok_or_else(denied)?;
        if metadata.len() != node.extent || identity_of(&file, &metadata)? != node.identity {
            return Err(denied());
        }
        FsBoundedInput::new(Box::new(file), metadata.into(), self.0.clone())
    }
}

impl ReadTree {
    fn check_live(&self) -> io::Result<()> {
        if !(self.live)() {
            return Err(denied());
        }
        self.local.check()
    }
}

impl FsResourceLease for ReadTree {
    fn contract(&self) -> FsResourceContract {
        FsResourceContract {
            revision: self.revision,
            opened_input_handle: Some(FsFilePayloadContract::CallerOwnedBuffer),
            opened_output_handle: None,
        }
    }

    fn is_valid(&self) -> bool {
        self.check_live().is_ok()
    }
}

#[async_trait(?Send)]
impl FsProvider for SelectedAttachmentReadTree {
    fn supports_read(&self) -> bool {
        self.0.is_valid()
    }

    fn resource_lease(&self) -> Option<Arc<dyn FsResourceLease>> {
        Some(self.0.clone())
    }

    fn open(&self, path: &Path, flags: &OpenFlags) -> io::Result<Box<dyn FileHandle>> {
        if !flags.read
            || flags.write
            || flags.append
            || flags.truncate
            || flags.create
            || flags.create_new
        {
            return Err(denied());
        }
        Ok(Box::new(ReadOnlyHandle(self.open_read(path)?)))
    }

    async fn open_bounded_input(&self, path: &Path) -> io::Result<Option<FsBoundedInput>> {
        self.open_read(path).map(Some)
    }

    async fn read(&self, path: &Path) -> io::Result<Vec<u8>> {
        let mut input = self.open_read(path)?;
        let mut bytes = Vec::new();
        input.read_to_end(&mut bytes)?;
        Ok(bytes)
    }

    async fn metadata(&self, path: &Path) -> io::Result<FsMetadata> {
        self.metadata_checked(path)
    }

    async fn symlink_metadata(&self, path: &Path) -> io::Result<FsMetadata> {
        self.metadata_checked(path)
    }

    async fn read_dir(&self, path: &Path) -> io::Result<Vec<DirEntry>> {
        if !self.metadata_checked(path)?.is_dir() {
            return Err(io::Error::from(io::ErrorKind::NotADirectory));
        }
        let mut entries = Vec::new();
        for child in self
            .0
            .nodes
            .keys()
            .filter(|child| child.parent() == Some(path))
        {
            entries.push(DirEntry {
                path: child.clone(),
                file_name: child.file_name().expect("admitted child name").to_owned(),
                file_type: self.metadata_checked(child)?.file_type(),
            });
        }
        Ok(entries)
    }

    async fn canonicalize(&self, path: &Path) -> io::Result<PathBuf> {
        self.metadata_checked(path)?;
        Ok(self
            .0
            .nodes
            .get_key_value(path)
            .ok_or_else(denied)?
            .0
            .clone())
    }

    async fn write(&self, _: &Path, _: &[u8]) -> io::Result<()> {
        Err(denied())
    }
    async fn remove_file(&self, _: &Path) -> io::Result<()> {
        Err(denied())
    }
    async fn create_dir(&self, _: &Path) -> io::Result<()> {
        Err(denied())
    }
    async fn create_dir_all(&self, _: &Path) -> io::Result<()> {
        Err(denied())
    }
    async fn remove_dir(&self, _: &Path) -> io::Result<()> {
        Err(denied())
    }
    async fn remove_dir_all(&self, _: &Path) -> io::Result<()> {
        Err(denied())
    }
    async fn rename(&self, _: &Path, _: &Path) -> io::Result<()> {
        Err(denied())
    }
    async fn set_readonly(&self, _: &Path, _: bool) -> io::Result<()> {
        Err(denied())
    }
}

struct ReadOnlyHandle(FsBoundedInput);

impl Read for ReadOnlyHandle {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        self.0.read(buffer)
    }
}

impl Seek for ReadOnlyHandle {
    fn seek(&mut self, offset: SeekFrom) -> io::Result<u64> {
        self.0.seek(offset)
    }
}

impl Write for ReadOnlyHandle {
    fn write(&mut self, _: &[u8]) -> io::Result<usize> {
        Err(denied())
    }
    fn flush(&mut self) -> io::Result<()> {
        if self.0.is_valid() {
            Ok(())
        } else {
            Err(denied())
        }
    }
}

#[async_trait(?Send)]
impl FileHandle for ReadOnlyHandle {
    async fn metadata_async(&self) -> io::Result<FsMetadata> {
        self.0.metadata_async().await
    }
}

fn require_within(root: &Path, path: &Path) -> io::Result<()> {
    let relative = path.strip_prefix(root).map_err(|_| denied())?;
    if relative
        .components()
        .all(|part| matches!(part, Component::Normal(_)))
    {
        Ok(())
    } else {
        Err(denied())
    }
}

#[cfg(unix)]
fn identity_at(_: &Path, metadata: &fs::Metadata, _: bool) -> io::Result<Identity> {
    use std::os::unix::fs::MetadataExt as _;
    Ok((metadata.dev(), metadata.ino()))
}

#[cfg(windows)]
fn identity_at(path: &Path, _: &fs::Metadata, directory: bool) -> io::Result<Identity> {
    use crate::native::windows_identity::{self, Kind};
    let kind = if directory {
        Kind::Directory
    } else {
        Kind::File
    };
    windows_identity::identify(&windows_identity::open(path, kind)?)
}

#[cfg(unix)]
fn identity_of(_: &fs::File, metadata: &fs::Metadata) -> io::Result<Identity> {
    identity_at(Path::new(""), metadata, false)
}

#[cfg(windows)]
fn identity_of(file: &fs::File, _: &fs::Metadata) -> io::Result<Identity> {
    crate::native::windows_identity::identify(file)
}

fn denied() -> io::Error {
    io::Error::new(
        io::ErrorKind::PermissionDenied,
        "selected attachment filesystem is read-only or unavailable",
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures::executor::block_on;
    use std::sync::atomic::{AtomicBool, Ordering};

    #[test]
    fn selected_attachment_read_tree_keeps_issued_paths_and_revokes_open_handles() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().canonicalize().unwrap().join("attempt");
        let tree = root.join("nested");
        fs::create_dir_all(&tree).unwrap();
        let file = tree.join("data.bin");
        let replaced = tree.join("replace.bin");
        let unlisted = root.join("unlisted.bin");
        let outside = root.parent().unwrap().join("outside.bin");
        fs::write(&file, [0, 255, 8]).unwrap();
        fs::write(&replaced, b"original").unwrap();
        fs::write(&unlisted, b"not an attachment").unwrap();
        fs::write(&outside, b"outside the selected root").unwrap();
        let flag = Arc::new(AtomicBool::new(true));
        let live = flag.clone();
        let provider: Arc<dyn FsProvider> = Arc::new(
            SelectedAttachmentReadTree::capture(
                &root,
                &[file.clone(), replaced.clone()],
                move || live.load(Ordering::Acquire),
            )
            .unwrap(),
        );
        let read = OpenFlags {
            read: true,
            ..OpenFlags::default()
        };
        assert!(block_on(provider.metadata(&tree)).unwrap().is_dir());
        assert_eq!(
            block_on(provider.read_dir(&root)).unwrap()[0].path(),
            tree.as_path()
        );
        assert!(provider.open(&unlisted, &read).is_err());
        assert!(provider.open(&outside, &read).is_err());
        assert!(provider
            .open(&root.join("..").join("outside.bin"), &read)
            .is_err());
        let mut traversal = tree.as_os_str().to_owned();
        let sep = std::path::MAIN_SEPARATOR;
        traversal.push(format!("{sep}..{sep}nested{sep}data.bin"));
        assert!(provider.open(Path::new(&traversal), &read).is_err());
        assert!(block_on(provider.write(&file, b"no")).is_err());
        assert_eq!(fs::read(&file).unwrap(), [0, 255, 8]);

        // Preserve the original inode, forcing the same-length replacement
        // to have a different identity on both Unix and Windows.
        fs::rename(&replaced, root.join("retired.bin")).unwrap();
        fs::write(&replaced, b"replaced").unwrap();
        assert!(provider.open(&replaced, &read).is_err());
        assert!(block_on(provider.metadata(&replaced)).is_err());
        assert!(provider
            .acquire_native_path(&file, crate::NativePathIntent::Read)
            .unwrap()
            .is_none());

        let lease = crate::capture_resource_lease(provider.clone()).unwrap();
        let mut handle = provider.open(&file, &read).unwrap();
        let mut bytes = [0; 2];
        handle.read_exact(&mut bytes).unwrap();
        assert_eq!(bytes, [0, 255]);
        flag.store(false, Ordering::Release);
        assert!(!lease.is_valid());
        assert!(handle.read(&mut bytes).is_err());
        assert!(provider.open(&file, &read).is_err());
    }
}
