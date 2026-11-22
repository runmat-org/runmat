//! Confined direct reads from an already selected Linux directory handle.

use crate::{
    is_portable_relative, FsBoundedInput, FsFilePayloadContract, FsManagedOpenedInputCost,
    FsResourceContract, FsResourceLease, FsResourceRevision,
};
use rustix::fs::{fstatvfs, openat2, Mode, OFlags, ResolveFlags, StatVfsMountFlags};
use std::{
    ffi::CStr,
    fs::File,
    io,
    os::unix::fs::MetadataExt,
    sync::{Arc, Weak},
};

const RESOLVE: ResolveFlags = ResolveFlags::BENEATH
    .union(ResolveFlags::NO_SYMLINKS)
    .union(ResolveFlags::NO_XDEV);

/// A read-only directory grant whose public interface exposes neither the
/// underlying directory descriptor nor an absolute path. The supplying host
/// must select a shared files mount it trusts and retain its admission until
/// the last read. No operation resolves a native directory spelling here.
pub struct ConfinedNativeReadRoot(Arc<Root>);

struct Root {
    directory: File,
    live: RootLiveness,
    contract: FsResourceContract,
}

enum RootLiveness {
    Host(Box<dyn Fn() -> bool + Send + Sync>),
    Managed(Weak<()>),
}

impl RootLiveness {
    fn is_live(&self) -> bool {
        match self {
            Self::Host(live) => live(),
            Self::Managed(live) => live.strong_count() != 0,
        }
    }
}

impl ConfinedNativeReadRoot {
    /// Mount identity for a retained Linux descriptor. The caller keeps the
    /// original descriptor open while comparing a duplicate received from
    /// the private worker channel, so the mount ID cannot be recycled.
    pub fn transport_mount_id(directory: &File) -> io::Result<u64> {
        use rustix::fs::{statx, AtFlags, StatxFlags};
        let result = statx(directory, "", AtFlags::EMPTY_PATH, StatxFlags::MNT_ID)
            .map_err(io::Error::from)?;
        if result.stx_mask & StatxFlags::MNT_ID.bits() == 0 {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "Linux did not report the original directory mount",
            ));
        }
        Ok(result.stx_mnt_id)
    }

    pub fn from_preopened(
        directory: File,
        live: impl Fn() -> bool + Send + Sync + 'static,
    ) -> io::Result<Self> {
        Self::capture(directory, RootLiveness::Host(Box::new(live)))
    }

    /// Preopen for an exact scope whose liveness check cannot allocate or
    /// invoke a host callback. The caller retains and retires this lease and
    /// checks its original invocation cancellation around each operation.
    pub fn from_preopened_managed(directory: File, live: Weak<()>) -> io::Result<Self> {
        Self::capture(directory, RootLiveness::Managed(live))
    }

    fn capture(directory: File, live: RootLiveness) -> io::Result<Self> {
        let mut root = Root {
            directory,
            live,
            contract: FsResourceContract {
                revision: FsResourceRevision::for_provider(
                    "runmat.filesystem.native-shared-root",
                    b"linux-confined-nodev-openat2-v2",
                ),
                opened_input_handle: Some(FsFilePayloadContract::CallerOwnedBuffer),
                opened_output_handle: None,
            },
        };
        root.check_mount()?;
        // Confirm that this kernel admits the exact confinement before
        // issuing a grant. No partial flags or fallback on older kernels.
        let retained = openat2(
            &root.directory,
            ".",
            OFlags::PATH | OFlags::DIRECTORY | OFlags::CLOEXEC,
            Mode::empty(),
            RESOLVE,
        )
        .map_err(io::Error::from)?;
        // Retain the exact directory via the new close-on-exec descriptor.
        // Do not preserve the supplying descriptor's inheritance flags.
        root.directory = File::from(retained);
        root.check_mount()?;
        Ok(Self(Arc::new(root)))
    }

    pub fn resource_lease(&self) -> Arc<dyn FsResourceLease> {
        self.0.clone()
    }

    /// Narrow an approved root to the lifetime of an admitted invocation.
    /// The retained directory is duplicated directly, without reopening
    /// any pathname or replacing the original lease checks.
    pub fn restrict_lifetime(
        &self,
        live: impl Fn() -> bool + Send + Sync + 'static,
    ) -> io::Result<Self> {
        self.0.check_mount()?;
        let approved = self.0.clone();
        Self::from_preopened(approved.directory.try_clone()?, move || {
            live() && approved.is_valid()
        })
    }

    /// `None` is reserved for a kernel ENOENT under a still-live selected
    /// root. Symlinks, mount crossings, invalid types, permission errors
    /// and ambiguous path-resolution races stop the search.
    pub fn open_relative(&self, relative: &str) -> io::Result<Option<FsBoundedInput>> {
        if !is_portable_relative(relative) {
            return Err(self.0.error(
                io::ErrorKind::InvalidInput,
                "confined reads require a normalized relative path",
            ));
        }
        self.0.check_mount()?;
        // Do not rely on rustix's string-to-C convenience path, which may
        // allocate for long names. The normalized path has a fixed bound.
        let mut name = [0_u8; crate::provider_path::MAX_PORTABLE_RELATIVE_BYTES + 1];
        name[..relative.len()].copy_from_slice(relative.as_bytes());
        let name = CStr::from_bytes_with_nul(&name[..=relative.len()])
            .map_err(|_| io::Error::from(io::ErrorKind::InvalidInput))?;
        let opened = openat2(
            &self.0.directory,
            name,
            OFlags::RDONLY | OFlags::NONBLOCK | OFlags::CLOEXEC,
            Mode::empty(),
            RESOLVE,
        );
        self.0.check_mount()?;
        let file = match opened {
            Ok(fd) => File::from(fd),
            Err(rustix::io::Errno::NOENT) => return Ok(None),
            Err(error) => return Err(error.into()),
        };
        let metadata = file.metadata()?;
        if !metadata.is_file() {
            return Err(self.0.error(
                io::ErrorKind::PermissionDenied,
                "confined directory grants expose regular files only",
            ));
        }
        if self.0.managed_opened_input_cost().is_some() {
            FsBoundedInput::new_managed_native_file(file, metadata.into(), self.resource_lease())
                .map(Some)
        } else {
            FsBoundedInput::new(Box::new(file), metadata.into(), self.resource_lease()).map(Some)
        }
    }
}

impl Root {
    fn error(&self, kind: io::ErrorKind, detail: &'static str) -> io::Error {
        if matches!(self.live, RootLiveness::Managed(_)) {
            io::Error::from(kind)
        } else {
            io::Error::new(kind, detail)
        }
    }

    fn check_live_directory(&self) -> io::Result<()> {
        if self.live.is_live() {
            let metadata = self.directory.metadata()?;
            if metadata.is_dir() && metadata.nlink() != 0 {
                return Ok(());
            }
        }
        Err(self.error(
            io::ErrorKind::PermissionDenied,
            "the selected directory grant is no longer live",
        ))
    }

    fn check_mount(&self) -> io::Result<()> {
        self.check_live_directory()?;
        // Device nodes must not become openable merely because the caller
        // controls a path below an approved directory. The kernel also
        // applies NO_XDEV to every candidate open below this mount.
        if !fstatvfs(&self.directory)
            .map_err(io::Error::from)?
            .f_flag
            .contains(StatVfsMountFlags::NODEV)
        {
            return Err(self.error(
                io::ErrorKind::Unsupported,
                "confined directory grants require a nodev mount",
            ));
        }
        self.check_live_directory()
    }
}

impl FsResourceLease for Root {
    fn contract(&self) -> FsResourceContract {
        self.contract
    }

    fn is_valid(&self) -> bool {
        self.check_live_directory().is_ok()
    }

    fn managed_opened_input_cost(&self) -> Option<FsManagedOpenedInputCost> {
        matches!(self.live, RootLiveness::Managed(_)).then_some(FsManagedOpenedInputCost {
            requested_heap_bytes: std::mem::size_of::<File>() as u64,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        fs,
        io::Read,
        os::unix::fs::symlink,
        sync::atomic::{AtomicBool, Ordering},
    };

    #[test]
    #[ignore = "requires Linux openat2 and a nodev /dev/shm filesystem"]
    fn confined_root_reads_only_the_original_extent_and_revokes_its_cursor() {
        let temp = tempfile::tempdir_in("/dev/shm").unwrap();
        let physical = temp.path().join("root");
        fs::create_dir(&physical).unwrap();
        fs::write(physical.join("original"), b"eightbit").unwrap();
        fs::write(temp.path().join("outside"), b"outside").unwrap();
        symlink("../outside", physical.join("link")).unwrap();
        let cancelled = Arc::new(AtomicBool::new(false));
        let observer = cancelled.clone();
        let root =
            ConfinedNativeReadRoot::from_preopened(File::open(&physical).unwrap(), move || {
                !observer.load(Ordering::Acquire)
            })
            .unwrap();
        assert!(root.open_relative("missing").unwrap().is_none());
        assert_eq!(
            root.open_relative("link").err().unwrap().raw_os_error(),
            Some(libc::ELOOP),
        );
        let mut input = root.open_relative("original").unwrap().unwrap();
        assert!(input.uses_owned_resource_lease(&root.resource_lease()));
        fs::rename(physical.join("original"), physical.join("renamed")).unwrap();
        fs::write(physical.join("original"), b"replacement").unwrap();
        fs::OpenOptions::new()
            .write(true)
            .open(physical.join("renamed"))
            .unwrap()
            .set_len(16)
            .unwrap();
        let mut buffer = [0; 10];
        assert_eq!(input.read(&mut buffer).unwrap(), 8);
        assert_eq!(&buffer[..8], b"eightbit");
        cancelled.store(true, Ordering::Release);
        assert_eq!(
            input.read(&mut buffer).unwrap_err().kind(),
            io::ErrorKind::PermissionDenied
        );
        assert_eq!(
            root.open_relative("missing").err().unwrap().kind(),
            io::ErrorKind::PermissionDenied
        );
    }
}
