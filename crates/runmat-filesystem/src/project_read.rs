//! Read-only access to one project's own files.
//!
//! A path is followed step by step from the project's folder. Text that leads outside is refused
//! before the disk is asked about it, so a network folder is never contacted. A link is read, and
//! where it points is judged the same way before it is followed. The provider's own resolved path
//! is then compared with the folder once more, and that path is the one opened. Every change is
//! refused. Operations not named here keep the trait's refusing defaults.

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
    /// The project's folder as the host named it.
    named: PathBuf,
    /// The same folder with links resolved.
    root: PathBuf,
    /// Where `root` is on this computer, when programs may start in the project.
    #[cfg(not(target_arch = "wasm32"))]
    programs: Option<PathBuf>,
}

/// How many links one path may go through.
const MAX_LINKS: usize = 40;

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
        let named = root.to_path_buf();
        let root = inner.canonicalize(root).await?;
        if !inner.metadata(&root).await?.is_dir() {
            return Err(io::Error::new(
                io::ErrorKind::NotADirectory,
                "a project folder must be a folder",
            ));
        }
        Ok(Self {
            inner,
            named,
            root,
            #[cfg(not(target_arch = "wasm32"))]
            programs: None,
        })
    }

    /// Lets programs start in the project's folders. `on_disk` is the project's folder on this
    /// computer. A program that runs there isn't held to this provider's rules.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn starting_programs_in(mut self, on_disk: PathBuf) -> Self {
        self.programs = Some(on_disk);
        self
    }

    /// The project's folder with links resolved.
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// `path` as steps from the project's own folder when its text starts with that folder, else
    /// the path itself.
    fn within_root(&self, path: &Path) -> PathBuf {
        [&self.root, &self.named]
            .into_iter()
            .find_map(|folder| below(path, folder))
            .map_or_else(|| path.to_path_buf(), |rest| self.root.join(rest))
    }

    /// Follows `path` without asking about anything outside the project. The answer is in the
    /// project and goes through no link.
    async fn follow(&self, path: &Path) -> io::Result<PathBuf> {
        if !self.inner.path_namespace().is_absolute(path) {
            return Err(outside(path));
        }
        let mut steps = steps(&self.within_root(path));
        let mut at = PathBuf::new();
        let mut links = 0;
        while let Some(step) = steps.pop() {
            let name = match step {
                Step::Start(start) => {
                    at = start;
                    continue;
                }
                Step::Up => {
                    if !at.pop() {
                        return Err(outside(path));
                    }
                    continue;
                }
                Step::Into(name) => name,
            };
            let next = at.join(name);
            // Outside the project only the text counts, and it may still lead back in.
            if below(&next, &self.root).is_none_or(|rest| rest.as_os_str().is_empty()) {
                at = next;
                continue;
            }
            match self.inner.symlink_metadata(&next).await {
                Ok(found) if found.is_symlink() => {
                    links += 1;
                    if links > MAX_LINKS {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidInput,
                            format!("{} goes through too many links", path.display()),
                        ));
                    }
                    let target = self.inner.read_link(&next).await?;
                    steps.extend(self::steps(&self.within_root(&target)));
                }
                Ok(_) => at = next,
                // A provider without links has nothing to follow.
                Err(error) if error.kind() == io::ErrorKind::Unsupported => at = next,
                Err(error) => return Err(error),
            }
        }
        if below(&at, &self.root).is_some() {
            Ok(at)
        } else {
            Err(outside(path))
        }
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
        let followed = self.follow(path).await?;
        let resolved = self.inner.canonicalize(&followed).await?;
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

/// One step of a path.
enum Step {
    /// The start of an absolute path: `/`, `C:\` or a network folder.
    Start(PathBuf),
    Up,
    Into(std::ffi::OsString),
}

/// The steps of `path`, the last one first.
fn steps(path: &Path) -> Vec<Step> {
    let mut steps = Vec::new();
    let mut start = PathBuf::new();
    for part in path.components() {
        match part {
            Component::Prefix(_) | Component::RootDir => start.push(part),
            Component::CurDir => {}
            Component::ParentDir => steps.push(Step::Up),
            Component::Normal(name) => steps.push(Step::Into(name.to_owned())),
        }
    }
    if !start.as_os_str().is_empty() {
        steps.insert(0, Step::Start(start));
    }
    steps.reverse();
    steps
}

/// The rest of `path` after `folder`, by text alone. Upper and lower case are the same where
/// file systems usually treat them so.
fn below(path: &Path, folder: &Path) -> Option<PathBuf> {
    let same = |a: Component, b: Component| {
        a == b
            || cfg!(any(windows, target_os = "macos"))
                && a.as_os_str().eq_ignore_ascii_case(b.as_os_str())
    };
    let mut parts = path.components();
    for part in folder.components() {
        if !same(parts.next()?, part) {
            return None;
        }
    }
    Some(parts.as_path().to_path_buf())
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
            // Whoever takes the path opens the file itself. It has to check that the file names no
            // other one, as the HDF5 readers do.
            NativePathIntent::Read => {
                let resolved = self.resolve_now(path)?;
                self.inner.acquire_native_path(&resolved, intent)
            }
            NativePathIntent::ProcessWorkingDirectory => {
                let on_disk = self.programs.as_ref().ok_or_else(read_only)?;
                let resolved = self.resolve_now(path)?;
                let inside = resolved
                    .strip_prefix(&self.root)
                    .map_err(|_| outside(path))?;
                // `join` with an empty path would end the folder with a slash.
                let folder: PathBuf = on_disk.components().chain(inside.components()).collect();
                crate::NativeFsProvider.acquire_native_path(&folder, intent)
            }
            NativePathIntent::ReadWriteCreate => Err(read_only()),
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

#[cfg(test)]
mod outside_tests;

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
        link("data", "same");
        let files = block_on(ProjectReadProvider::open_project(
            Arc::new(NativeFsProvider),
            &project,
        ))
        .unwrap();

        for path in [
            "data/lift.csv",
            "inside",
            "same/lift.csv",
            "same/../inside",
            "data/../data/lift.csv",
            "../project/data/lift.csv",
        ] {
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
