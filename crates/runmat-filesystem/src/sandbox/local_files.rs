//! Atomic replacement and regular-file cursors for an ordinary local Sandbox.
//! Namespace validation follows the existing native workspace journal guard.
//! The path-based publication primitive does not provide a guarantee against
//! an unrelated OS process racing ancestor renames.

use crate::{
    AtomicReplaceOutcome, FsBoundedInput, FsFilePayloadContract, FsResourceContract,
    FsResourceLease, FsResourceRevision,
};
use std::{
    fs, io,
    path::{Path, PathBuf},
    sync::Arc,
};

pub(super) struct LocalFiles {
    root: PathBuf,
    original_root: fs::File,
}

pub(super) fn unavailable() -> io::Error {
    io::Error::new(
        io::ErrorKind::Unsupported,
        "this sandbox has no selected local file publication authority",
    )
}

fn replaced() -> io::Error {
    io::Error::new(
        io::ErrorKind::PermissionDenied,
        "the selected sandbox root or file changed",
    )
}

impl LocalFiles {
    pub(super) fn capture(root: &Path) -> io::Result<Self> {
        Ok(Self {
            root: root.to_owned(),
            original_root: open_directory(root)?,
        })
    }

    pub(super) fn check(&self) -> io::Result<()> {
        let current = open_directory(&self.root).map_err(|_| replaced())?;
        if same_file(&current, &self.original_root)? {
            Ok(())
        } else {
            Err(replaced())
        }
    }

    fn check_parent(&self, path: &Path) -> io::Result<()> {
        self.check()?;
        let parent = path.parent().ok_or_else(replaced)?;
        // Do not follow a reparse point in any relative Windows component.
        // Ordinary symlinks on all platforms are rejected by the workspace
        // guard. A final missing file is valid for atomic publication.
        #[cfg(windows)]
        check_windows_components(&self.root, path)?;
        if !fs::canonicalize(parent)?.starts_with(&self.root) {
            return Err(replaced());
        }
        Ok(())
    }

    fn guard(&self, writable: bool) -> io::Result<Option<crate::workspace_native::Guard>> {
        self.check()?;
        #[cfg(windows)]
        check_windows_components(
            &self.root,
            &self
                .root
                .join(crate::workspace_native::JOURNAL)
                .join("lock"),
        )?;
        crate::workspace_native::guard(&self.root, writable)
    }

    pub(super) fn atomic_replace(
        &self,
        path: &Path,
        bytes: &[u8],
    ) -> io::Result<AtomicReplaceOutcome> {
        let _guard = self.guard(true)?;
        crate::workspace_native::protected(&self.root, path)?;
        self.check_parent(path)?;
        // The parent already exists. Use the single native rename and
        // preserve its committed-but-not-durable outcome without retries.
        crate::native::atomic_replace_native(path, bytes)
    }

    pub(super) fn open_bounded(
        self: &Arc<Self>,
        path: &Path,
    ) -> io::Result<Option<FsBoundedInput>> {
        let _guard = self.guard(false)?;
        let Some((file, metadata)) = self.open_checked_file(path)? else {
            return Ok(None);
        };
        // Use the extent of the same retained file, not the path inventory.
        // An atomic replacement cannot redirect this cursor to a new inode.
        FsBoundedInput::new(Box::new(file), metadata.into(), self.clone()).map(Some)
    }

    /// Private read-only mounts have no workspace publication journal.
    pub(super) fn checked_metadata(&self, path: &Path) -> io::Result<fs::Metadata> {
        crate::workspace_native::ensure_no_symlink(&self.root, path)?;
        if path == self.root {
            self.check()?;
        } else {
            self.check_parent(path)?;
        }
        fs::symlink_metadata(path)
    }

    pub(super) fn open_checked_file(
        &self,
        path: &Path,
    ) -> io::Result<Option<(fs::File, fs::Metadata)>> {
        let before = self.checked_metadata(path)?;
        if !before.is_file() {
            return Ok(None);
        }
        let file = open_read(path)?;
        let metadata = file.metadata()?;
        if !metadata.is_file() || !same_opened_file(path, &file, &before, &metadata)? {
            return Err(replaced());
        }
        self.check_parent(path)?;
        Ok(Some((file, metadata)))
    }
}

impl FsResourceLease for LocalFiles {
    fn contract(&self) -> FsResourceContract {
        FsResourceContract {
            revision: FsResourceRevision::for_provider(
                "runmat.filesystem.sandbox",
                b"local-root-bound-direct-file-input-v1",
            ),
            opened_input_handle: Some(FsFilePayloadContract::CallerOwnedBuffer),
            opened_output_handle: None,
        }
    }

    fn is_valid(&self) -> bool {
        self.check().is_ok()
    }
}

#[cfg(unix)]
fn same_metadata(left: &fs::Metadata, right: &fs::Metadata) -> bool {
    use std::os::unix::fs::MetadataExt;
    left.dev() == right.dev() && left.ino() == right.ino()
}

#[cfg(unix)]
fn same_file(left: &fs::File, right: &fs::File) -> io::Result<bool> {
    Ok(same_metadata(&left.metadata()?, &right.metadata()?))
}

#[cfg(windows)]
use crate::native::windows_identity::same as same_file;

#[cfg(unix)]
fn open_directory(path: &Path) -> io::Result<fs::File> {
    use std::os::unix::fs::OpenOptionsExt;
    fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW)
        .open(path)
}

#[cfg(windows)]
fn open_directory(path: &Path) -> io::Result<fs::File> {
    use crate::native::windows_identity::{self, Kind};
    windows_identity::open(path, Kind::Directory)
}

fn open_read(path: &Path) -> io::Result<fs::File> {
    let mut options = fs::OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        // Do not follow a symlink or block on a FIFO substituted after the
        // inventory check. Only a regular opened handle can be returned.
        options.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        use windows_sys::Win32::Storage::FileSystem::FILE_FLAG_OPEN_REPARSE_POINT;
        options.custom_flags(FILE_FLAG_OPEN_REPARSE_POINT);
    }
    options.open(path)
}

#[cfg(unix)]
fn same_opened_file(
    path: &Path,
    _: &fs::File,
    before: &fs::Metadata,
    opened: &fs::Metadata,
) -> io::Result<bool> {
    let current = fs::symlink_metadata(path)?;
    Ok(current.is_file() && same_metadata(before, opened) && same_metadata(opened, &current))
}

#[cfg(windows)]
fn same_opened_file(
    path: &Path,
    file: &fs::File,
    _: &fs::Metadata,
    _: &fs::Metadata,
) -> io::Result<bool> {
    use crate::native::windows_identity::{self, Kind};
    same_file(file, &windows_identity::open(path, Kind::File)?)
}

#[cfg(windows)]
fn check_windows_components(root: &Path, path: &Path) -> io::Result<()> {
    use std::os::windows::{ffi::OsStrExt, fs::MetadataExt};
    use windows_sys::Win32::Storage::FileSystem::FILE_ATTRIBUTE_REPARSE_POINT;
    let mut current = root.to_owned();
    for component in path
        .strip_prefix(root)
        .map_err(|_| replaced())?
        .components()
    {
        // A stream name is not a regular namespace entry.
        if component
            .as_os_str()
            .encode_wide()
            .any(|unit| unit == u16::from(b':'))
        {
            return Err(replaced());
        }
        current.push(component);
        match fs::symlink_metadata(&current) {
            Ok(meta) if meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0 => {
                return Err(replaced());
            }
            Ok(_) => {}
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => return Err(error),
        }
    }
    Ok(())
}
