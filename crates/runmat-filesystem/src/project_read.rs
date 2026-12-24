//! Read-only access to one project's own files.
//!
//! Every path is resolved, links included, before it is compared with the project's folder, and
//! the resolved path is the one opened. A path that lands outside the folder is refused, and so
//! is every change. Operations not named here keep the trait's refusing defaults.

#[cfg(not(target_arch = "wasm32"))]
use crate::NativePathIntent;
use crate::{
    DirEntry, FileHandle, FsBoundedInput, FsMappedBacking, FsMetadata, FsPathNamespace, FsProvider,
    FsResourceLease, FsResourceLeaseHandle, OpenFlags,
};
use async_trait::async_trait;
use futures::FutureExt;
use std::{
    io,
    path::{Component, Path, PathBuf},
    sync::Arc,
};

pub struct ProjectReadProvider {
    inner: Arc<dyn FsProvider>,
    root: PathBuf,
}

impl ProjectReadProvider {
    /// `root` is the project's folder in `inner`'s namespace. It is resolved here, so the project
    /// itself may be reached through a link.
    pub async fn open_project(inner: Arc<dyn FsProvider>, root: &Path) -> io::Result<Self> {
        if !inner.path_namespace().is_absolute(root) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a project folder must be an absolute path",
            ));
        }
        let root = inner.canonicalize(root).await?;
        if !inner.metadata(&root).await?.is_dir() {
            return Err(io::Error::new(
                io::ErrorKind::NotADirectory,
                "a project folder must be a folder",
            ));
        }
        Ok(Self { inner, root })
    }

    /// The project's folder with links resolved.
    pub fn root(&self) -> &Path {
        &self.root
    }

    fn admit_lexically(&self, path: &Path) -> io::Result<()> {
        if !self.inner.path_namespace().is_absolute(path) {
            return Err(outside(path));
        }
        Ok(())
    }

    fn admit_resolved(&self, asked: &Path, resolved: PathBuf) -> io::Result<PathBuf> {
        let plain = !resolved
            .components()
            .any(|part| matches!(part, Component::ParentDir | Component::CurDir));
        if plain && resolved.starts_with(&self.root) {
            Ok(resolved)
        } else {
            Err(outside(asked))
        }
    }

    async fn resolve(&self, path: &Path) -> io::Result<PathBuf> {
        self.admit_lexically(path)?;
        let resolved = match self.inner.canonicalize(path).await {
            Ok(resolved) => resolved,
            Err(error) => return Err(self.hide_outside(path, error)),
        };
        self.admit_resolved(path, resolved)
    }

    /// [`Self::resolve`] for the synchronous operations. A provider that can't answer at once
    /// can't be checked, so the operation is refused.
    fn resolve_now(&self, path: &Path) -> io::Result<PathBuf> {
        self.resolve(path).now_or_never().unwrap_or_else(|| {
            Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "this project's files are read asynchronously",
            ))
        })
    }

    /// Whether a file outside the project exists is not reported either.
    fn hide_outside(&self, path: &Path, error: io::Error) -> io::Error {
        let plain = !path
            .components()
            .any(|part| matches!(part, Component::ParentDir));
        if plain && path.starts_with(&self.root) && error.kind() == io::ErrorKind::NotFound {
            error
        } else if error.kind() == io::ErrorKind::NotFound {
            io::Error::new(
                io::ErrorKind::NotFound,
                format!("{} is not a file of this project", path.display()),
            )
        } else {
            error
        }
    }

    /// A folder, pipe or device in a project is not a file to read; opening a pipe would wait.
    async fn resolve_file(&self, path: &Path) -> io::Result<PathBuf> {
        let resolved = self.resolve(path).await?;
        if self.inner.metadata(&resolved).await?.is_file() {
            Ok(resolved)
        } else {
            Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("{} is not a regular file", path.display()),
            ))
        }
    }
}

fn outside(path: &Path) -> io::Error {
    io::Error::new(
        io::ErrorKind::PermissionDenied,
        format!(
            "{} is outside this project. Copy it into the project to read it here.",
            path.display()
        ),
    )
}

fn read_only() -> io::Error {
    io::Error::new(
        io::ErrorKind::PermissionDenied,
        "this project's files can only be read here",
    )
}

fn only_reads(flags: &OpenFlags) -> bool {
    flags.read
        && !(flags.write || flags.append || flags.truncate || flags.create || flags.create_new)
}

#[async_trait(?Send)]
impl FsProvider for ProjectReadProvider {
    fn path_namespace(&self) -> FsPathNamespace {
        self.inner.path_namespace()
    }

    fn supports_read(&self) -> bool {
        self.inner.supports_read()
    }

    fn open(&self, path: &Path, flags: &OpenFlags) -> io::Result<Box<dyn FileHandle>> {
        if !only_reads(flags) {
            return Err(read_only());
        }
        let resolved = self.resolve_now(path)?;
        let metadata = self
            .inner
            .metadata(&resolved)
            .now_or_never()
            .unwrap_or_else(|| Err(io::ErrorKind::Unsupported.into()))?;
        if !metadata.is_file() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("{} is not a regular file", path.display()),
            ));
        }
        self.inner.open(&resolved, flags)
    }

    async fn open_async(&self, path: &Path, flags: &OpenFlags) -> io::Result<Box<dyn FileHandle>> {
        if !only_reads(flags) {
            return Err(read_only());
        }
        let resolved = self.resolve_file(path).await?;
        self.inner.open_async(&resolved, flags).await
    }

    async fn read(&self, path: &Path) -> io::Result<Vec<u8>> {
        let resolved = self.resolve_file(path).await?;
        self.inner.read(&resolved).await
    }

    async fn open_bounded_input(&self, path: &Path) -> io::Result<Option<FsBoundedInput>> {
        let resolved = self.resolve_file(path).await?;
        self.inner.open_bounded_input(&resolved).await
    }

    // A read is the inner provider's own, of a path checked here, so its lease holds for it.
    fn resource_lease(&self) -> Option<Arc<dyn FsResourceLease>> {
        self.inner.resource_lease()
    }

    fn resource_lease_handle(&self) -> Option<FsResourceLeaseHandle> {
        self.inner.resource_lease_handle()
    }

    async fn open_mapped_backing(
        &self,
        path: &Path,
        writable: bool,
    ) -> io::Result<Option<Box<dyn FsMappedBacking>>> {
        if writable {
            return Err(read_only());
        }
        let resolved = self.resolve_file(path).await?;
        self.inner.open_mapped_backing(&resolved, false).await
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn acquire_native_path(
        &self,
        path: &Path,
        intent: NativePathIntent,
    ) -> io::Result<Option<crate::NativePathGrant>> {
        match intent {
            NativePathIntent::Read => {
                let resolved = self.resolve_now(path)?;
                self.inner.acquire_native_path(&resolved, intent)
            }
            NativePathIntent::ProcessWorkingDirectory | NativePathIntent::ReadWriteCreate => {
                Err(read_only())
            }
        }
    }

    async fn metadata(&self, path: &Path) -> io::Result<FsMetadata> {
        let resolved = self.resolve(path).await?;
        self.inner.metadata(&resolved).await
    }

    async fn symlink_metadata(&self, path: &Path) -> io::Result<FsMetadata> {
        // The link itself is in the project; what it points at decides as for any other path.
        self.resolve(path).await?;
        self.inner.symlink_metadata(path).await
    }

    async fn read_dir(&self, path: &Path) -> io::Result<Vec<DirEntry>> {
        let resolved = self.resolve(path).await?;
        self.inner.read_dir(&resolved).await
    }

    async fn canonicalize(&self, path: &Path) -> io::Result<PathBuf> {
        self.resolve(path).await
    }

    async fn write(&self, _path: &Path, _data: &[u8]) -> io::Result<()> {
        Err(read_only())
    }
    async fn remove_file(&self, _path: &Path) -> io::Result<()> {
        Err(read_only())
    }
    async fn create_dir(&self, _path: &Path) -> io::Result<()> {
        Err(read_only())
    }
    async fn create_dir_all(&self, _path: &Path) -> io::Result<()> {
        Err(read_only())
    }
    async fn remove_dir(&self, _path: &Path) -> io::Result<()> {
        Err(read_only())
    }
    async fn remove_dir_all(&self, _path: &Path) -> io::Result<()> {
        Err(read_only())
    }
    async fn rename(&self, _from: &Path, _to: &Path) -> io::Result<()> {
        Err(read_only())
    }
    async fn set_readonly(&self, _path: &Path, _readonly: bool) -> io::Result<()> {
        Err(read_only())
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use crate::NativeFsProvider;
    use futures::executor::block_on;

    fn read_flags() -> OpenFlags {
        OpenFlags {
            read: true,
            ..OpenFlags::default()
        }
    }

    #[test]
    fn reads_the_project_and_refuses_everything_else() {
        let place = tempfile::tempdir().unwrap();
        let base = place.path().canonicalize().unwrap();
        let project = base.join("project");
        std::fs::create_dir_all(project.join("data")).unwrap();
        std::fs::create_dir(base.join("project-other")).unwrap();
        std::fs::write(project.join("data/lift.csv"), "1,2").unwrap();
        std::fs::write(base.join("private.txt"), "private").unwrap();
        std::fs::write(base.join("project-other/private.txt"), "private").unwrap();
        let link = |to: &str, at: &str| std::os::unix::fs::symlink(to, project.join(at)).unwrap();
        link("data/lift.csv", "inside");
        link("../private.txt", "file");
        link("..", "folder");
        let files = block_on(ProjectReadProvider::open_project(
            Arc::new(NativeFsProvider),
            &project,
        ))
        .unwrap();

        for path in ["data/lift.csv", "inside", "data/../data/lift.csv"] {
            assert_eq!(block_on(files.read(&project.join(path))).unwrap(), b"1,2");
            files.open(&project.join(path), &read_flags()).unwrap();
        }
        for path in [
            project.join("file"),
            project.join("folder/private.txt"),
            project.join("../private.txt"),
            base.join("private.txt"),
            base.join("project-other/private.txt"),
            base.clone(),
            PathBuf::from("private.txt"),
        ] {
            assert!(block_on(files.read(&path)).is_err(), "{path:?}");
            assert!(files.open(&path, &read_flags()).is_err(), "{path:?}");
            assert!(block_on(files.open_async(&path, &read_flags())).is_err());
            assert!(block_on(files.metadata(&path)).is_err(), "{path:?}");
            assert!(block_on(files.symlink_metadata(&path)).is_err());
            assert!(block_on(files.canonicalize(&path)).is_err(), "{path:?}");
            assert!(block_on(files.read_dir(&path)).is_err(), "{path:?}");
            assert!(files
                .acquire_native_path(&path, NativePathIntent::Read)
                .is_err());
        }
        // The same answer whether or not a file outside exists.
        let present = block_on(files.metadata(&base.join("private.txt"))).unwrap_err();
        assert_eq!(present.kind(), io::ErrorKind::PermissionDenied);
    }

    #[test]
    fn changes_nothing_in_the_project() {
        let place = tempfile::tempdir().unwrap();
        let project = place.path().canonicalize().unwrap();
        let file = project.join("lift.csv");
        std::fs::write(&file, "1,2").unwrap();
        let files = block_on(ProjectReadProvider::open_project(
            Arc::new(NativeFsProvider),
            &project,
        ))
        .unwrap();
        let new = project.join("new");
        for change in [
            OpenFlags {
                write: true,
                ..read_flags()
            },
            OpenFlags {
                append: true,
                ..read_flags()
            },
            OpenFlags {
                truncate: true,
                ..read_flags()
            },
            OpenFlags {
                create: true,
                ..read_flags()
            },
            OpenFlags {
                create_new: true,
                ..read_flags()
            },
        ] {
            assert!(files.open(&file, &change).is_err());
            assert!(block_on(files.open_async(&new, &change)).is_err());
        }
        assert!(block_on(files.write(&file, b"x")).is_err());
        assert!(block_on(files.remove_file(&file)).is_err());
        assert!(block_on(files.create_dir(&new)).is_err());
        assert!(block_on(files.create_dir_all(&new)).is_err());
        assert!(block_on(files.remove_dir(&project)).is_err());
        assert!(block_on(files.remove_dir_all(&project)).is_err());
        assert!(block_on(files.rename(&file, &new)).is_err());
        assert!(block_on(files.rename_replace(&file, &new)).is_err());
        assert!(block_on(files.set_readonly(&file, true)).is_err());
        assert!(block_on(files.atomic_create_new(&new, b"x")).is_err());
        assert!(block_on(files.atomic_replace(&file, b"x")).is_err());
        assert!(block_on(files.publish_output(&file, b"x", None)).is_err());
        assert!(block_on(files.open_mapped_backing(&file, true)).is_err());
        assert!(files.begin_staged_replace(&file).ok().flatten().is_none());
        assert!(files
            .acquire_native_path(&file, NativePathIntent::ReadWriteCreate)
            .is_err());
        assert_eq!(std::fs::read_to_string(&file).unwrap(), "1,2");
        assert!(!new.exists());
    }

    #[test]
    fn does_not_wait_on_a_pipe() {
        let place = tempfile::tempdir().unwrap();
        let project = place.path().canonicalize().unwrap();
        let socket = project.join("socket");
        let _listener = std::os::unix::net::UnixListener::bind(&socket).unwrap();
        let files = block_on(ProjectReadProvider::open_project(
            Arc::new(NativeFsProvider),
            &project,
        ))
        .unwrap();
        assert_eq!(
            block_on(files.read(&socket)).unwrap_err().kind(),
            io::ErrorKind::InvalidInput
        );
        assert!(files.open(&socket, &read_flags()).is_err());
    }
}
