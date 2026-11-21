//! Linux directory-scoped bounded reads. The kernel resolves each member in
//! one operation under the retained directory descriptor.
use crate::{
    FsBoundedInput, FsFilePayloadContract, FsResourceContract, FsResourceLease, FsResourceRevision,
};
use std::{
    ffi::CString,
    fs::File,
    io,
    os::{
        fd::{AsRawFd, FromRawFd},
        unix::{ffi::OsStrExt, fs::MetadataExt},
    },
    path::{Component, Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
};

pub struct FsScopedInputDirectory {
    root: File,
    relative: PathBuf,
    directory: File,
    invalidated: AtomicBool,
}

impl FsScopedInputDirectory {
    pub(crate) fn native(directory: &Path) -> io::Result<Arc<Self>> {
        let root = Path::new("/");
        let relative = directory.strip_prefix(root).map_err(|_| invalid_member())?;
        let root = File::open(root)?;
        let directory = open_directory(&root, relative)?;
        let selected = Arc::new(Self {
            root,
            relative: relative.to_owned(),
            directory,
            invalidated: AtomicBool::new(false),
        });
        selected.check_current()?;
        Ok(selected)
    }

    pub fn check_current(&self) -> io::Result<()> {
        let live = !self.invalidated.load(Ordering::Acquire)
            && open_directory(&self.root, &self.relative)
                .and_then(|directory| same_directory(&self.directory, &directory))
                .unwrap_or(false);
        if live && !self.invalidated.load(Ordering::Acquire) {
            return Ok(());
        }
        // Once a replacement is observed, restoration does not revive the
        // old lease. Callers must prepare a new presentation.
        self.invalidated.store(true, Ordering::Release);
        Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "selected filesystem directory is no longer current",
        ))
    }

    pub fn open_member(self: &Arc<Self>, relative: &Path) -> io::Result<FsBoundedInput> {
        let member = checked_name(relative)?;
        self.check_current()?;
        let file = open_beneath(
            &self.directory,
            &member,
            libc::O_NONBLOCK,
            libc::RESOLVE_NO_XDEV,
        )?;
        let metadata = file.metadata()?;
        if !metadata.is_file() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "selected directory member must be a regular file",
            ));
        }
        FsBoundedInput::new(Box::new(file), metadata.into(), self.clone())
    }
}

impl FsResourceLease for FsScopedInputDirectory {
    fn contract(&self) -> FsResourceContract {
        FsResourceContract {
            revision: FsResourceRevision::for_provider(
                "runmat.filesystem.scoped-input",
                b"linux-openat2-bound-directory-v1",
            ),
            opened_input_handle: Some(FsFilePayloadContract::CallerOwnedBuffer),
            opened_output_handle: None,
        }
    }

    fn is_valid(&self) -> bool {
        self.check_current().is_ok()
    }
}

fn invalid_member() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidInput,
        "expected a confined relative filesystem path",
    )
}

fn checked_name(path: &Path) -> io::Result<CString> {
    if path.as_os_str().is_empty()
        || path
            .components()
            .any(|component| !matches!(component, Component::Normal(_)))
    {
        return Err(invalid_member());
    }
    CString::new(path.as_os_str().as_bytes()).map_err(|_| invalid_member())
}

fn open_directory(anchor: &File, relative: &Path) -> io::Result<File> {
    if relative.as_os_str().is_empty() {
        return anchor.try_clone();
    }
    open_beneath(
        anchor,
        &checked_name(relative)?,
        libc::O_PATH | libc::O_DIRECTORY,
        0,
    )
}

fn same_directory(left: &File, right: &File) -> io::Result<bool> {
    let left = left.metadata()?;
    let right = right.metadata()?;
    Ok(left.is_dir() && right.is_dir() && left.dev() == right.dev() && left.ino() == right.ino())
}

fn open_beneath(
    anchor: &File,
    member: &CString,
    flags: libc::c_int,
    additional_resolution: u64,
) -> io::Result<File> {
    // open_how contains only unsigned integers; the kernel requires unknown
    // extension fields and mode (for a read-only open) to be zero.
    let mut how: libc::open_how = unsafe { std::mem::zeroed() };
    how.flags = (libc::O_RDONLY | libc::O_CLOEXEC | flags) as u64;
    how.resolve = libc::RESOLVE_BENEATH
        | libc::RESOLVE_NO_SYMLINKS
        | libc::RESOLVE_NO_MAGICLINKS
        | additional_resolution;
    // The borrowed directory and C string remain live across the call.
    // Fail closed on kernels or sandboxes that reject openat2.
    let result = unsafe {
        libc::syscall(
            libc::SYS_openat2,
            anchor.as_raw_fd(),
            member.as_ptr(),
            &how as *const libc::open_how,
            std::mem::size_of::<libc::open_how>(),
        )
    };
    if result < 0 {
        return Err(io::Error::last_os_error());
    }
    // A successful openat2 returns a new owned file descriptor.
    Ok(unsafe { File::from_raw_fd(result as libc::c_int) })
}
