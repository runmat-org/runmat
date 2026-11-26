//! Close-on-exec for HDF5 file descriptors.
//!
//! The HDF5 library opens files with open(2) without O_CLOEXEC and then locks
//! them with flock(2). A child process started while such a descriptor is
//! open inherits it, and with it the lock, until the child exits. A later open
//! of the same file in this process then fails with "unable to lock file,
//! errno = 11". Every RunMat HDF5 open marks the file's descriptors
//! close-on-exec right after the library returns, so started programs never
//! hold RunMat's HDF5 files or their locks.

use std::path::Path;

/// Mark every descriptor this process holds on `path` close-on-exec.
#[cfg(target_os = "linux")]
pub(in crate::builtins) fn mark_close_on_exec(path: &Path) {
    let Ok(target) = std::fs::canonicalize(path) else {
        return;
    };
    let Ok(entries) = std::fs::read_dir("/proc/self/fd") else {
        return;
    };
    for entry in entries.flatten() {
        let Some(fd) = entry
            .file_name()
            .to_str()
            .and_then(|name| name.parse::<libc::c_int>().ok())
        else {
            continue;
        };
        if std::fs::read_link(entry.path()).ok().as_deref() != Some(target.as_path()) {
            continue;
        }
        // SAFETY: F_GETFD and F_SETFD read and set the descriptor flags of a
        // descriptor number and access no memory. A descriptor closed since
        // the scan makes the call fail with EBADF, which is ignored.
        unsafe {
            let flags = libc::fcntl(fd, libc::F_GETFD);
            if flags >= 0 && flags & libc::FD_CLOEXEC == 0 {
                libc::fcntl(fd, libc::F_SETFD, flags | libc::FD_CLOEXEC);
            }
        }
    }
}

/// Other platforms: no descriptor listing by path is available without the
/// HDF5 driver handle; descriptors keep the library's flags.
#[cfg(not(target_os = "linux"))]
pub(in crate::builtins) fn mark_close_on_exec(_path: &Path) {}

/// Open, create or append through the `hdf5` crate and mark the descriptors
/// close-on-exec. Test fixtures use this as well, so their files are not
/// inherited by programs that concurrent tests start.
pub(in crate::builtins) fn with_close_on_exec<T>(
    path: &Path,
    open: impl FnOnce(&Path) -> hdf5::Result<T>,
) -> hdf5::Result<T> {
    let opened = open(path)?;
    mark_close_on_exec(path);
    Ok(opened)
}
