//! Close-on-exec for HDF5 file descriptors.
//!
//! The HDF5 library opens files with open(2) without O_CLOEXEC and then locks
//! them with flock(2). A child process started while such a descriptor is
//! open inherits it, and with it the lock, until the child exits. A later open
//! of the same file in this process then fails with "unable to lock file,
//! errno = 11". Every RunMat HDF5 open marks the file's own descriptor
//! close-on-exec right after the library returns, so started programs never
//! hold RunMat's HDF5 files or their locks.

use std::path::Path;

use hdf5::File;

/// Mark the descriptor of an open HDF5 file close-on-exec.
///
/// The descriptor comes from the file's own driver handle, so no other
/// descriptor of the process is touched. Only the POSIX (sec2) driver keeps a
/// plain descriptor; files on other drivers keep the library's flags.
#[cfg(unix)]
pub(in crate::builtins) fn mark_close_on_exec(file: &File) {
    use nix::fcntl::{fcntl, FcntlArg, FdFlag};

    let Some(fd) = sec2_descriptor(file) else {
        return;
    };
    let Ok(bits) = fcntl(fd, FcntlArg::F_GETFD) else {
        return;
    };
    let flags = FdFlag::from_bits_truncate(bits);
    if !flags.contains(FdFlag::FD_CLOEXEC) {
        let _ = fcntl(fd, FcntlArg::F_SETFD(flags | FdFlag::FD_CLOEXEC));
    }
}

/// The descriptor the sec2 driver holds for `file`, if the file uses it.
#[cfg(unix)]
fn sec2_descriptor(file: &File) -> Option<std::os::unix::io::RawFd> {
    use hdf5::file::FileDriver;
    use hdf5_sys::{h5f::H5Fget_vfd_handle, h5p::H5P_DEFAULT};

    if !matches!(file.access_plist().ok()?.driver(), FileDriver::Sec2) {
        return None;
    }
    hdf5::sync::sync(|| {
        let mut handle: *mut std::ffi::c_void = std::ptr::null_mut();
        // SAFETY: `file.id()` is a live file identifier owned by `file`, and
        // `handle` is a valid out-pointer for the call. For the sec2 driver
        // (checked above) the library sets `handle` to the address of the
        // `int` descriptor inside its driver record, which stays valid while
        // the file is open; it is read once, under the library lock, before
        // `file` can be dropped.
        unsafe {
            if H5Fget_vfd_handle(file.id(), H5P_DEFAULT, &mut handle) < 0 || handle.is_null() {
                return None;
            }
            Some(*(handle as *const std::ffi::c_int))
        }
    })
}

/// Other platforms: descriptors keep the library's flags.
#[cfg(not(unix))]
pub(in crate::builtins) fn mark_close_on_exec(_file: &File) {}

/// Open, create or append through the `hdf5` crate and mark the file's
/// descriptor close-on-exec. Test fixtures use this as well, so their files
/// are not inherited by programs that concurrent tests start.
pub(in crate::builtins) fn with_close_on_exec<'a>(
    path: &'a Path,
    open: impl FnOnce(&'a Path) -> hdf5::Result<File>,
) -> hdf5::Result<File> {
    let file = open(path)?;
    mark_close_on_exec(&file);
    Ok(file)
}
