use super::{
    invalid, validate_relative_path, WorkspaceContentDigest, WorkspaceContentIdentity,
    WorkspaceManifestEntry,
};
use crate::{FileHandle, FsProvider, SandboxFsProvider};
use std::{
    fs::{self, File, OpenOptions, ReadDir},
    io::{self, ErrorKind, Read, Write},
    path::{Path, PathBuf},
    sync::Arc,
};

pub(super) struct Staging {
    view: Arc<SandboxFsProvider>,
    current: PathBuf,
    original: PathBuf,
}

impl Staging {
    pub(super) fn new(logical_root: &Path, _maximum_resident_bytes: u64) -> io::Result<Self> {
        let directory = StagingDirectory(
            tempfile::Builder::new()
                .prefix("runmat-workspace-stream-")
                .tempdir()?,
        );
        let original = directory.0.path().join("original");
        // The view owns the staged tree. A read view returned from a capture
        // outlives its transaction, and every scope opened on the view holds
        // the tree until that scope closes.
        let view = Arc::new(SandboxFsProvider::for_private_workspace_staging(
            directory.0.path().join("view"),
            logical_root,
            Arc::new(directory),
        )?);
        let mut current = view.root().to_path_buf();
        for part in logical_root.components() {
            if let std::path::Component::Normal(name) = part {
                relative(
                    name.to_str()
                        .ok_or_else(|| invalid("workspace root must be UTF-8"))?,
                )?;
                current.push(name);
            }
        }
        fs::create_dir_all(&current)?;
        fs::create_dir(&original)?;
        Ok(Self {
            view,
            current,
            original,
        })
    }

    pub(super) fn view(&self) -> Arc<dyn FsProvider> {
        self.view.clone()
    }

    pub(super) fn create_file(
        &mut self,
        entry: &WorkspaceManifestEntry,
    ) -> io::Result<Box<dyn FileHandle>> {
        let path = self.current.join(relative(&entry.path)?);
        crate::workspace_native::protected(&self.current, &path)?;
        Ok(Box::new(create(&path)?))
    }

    pub(super) fn accept_file(&mut self, entry: WorkspaceManifestEntry) -> io::Result<()> {
        let relative_path = relative(&entry.path)?;
        let path = self.current.join(relative_path);
        if entry.readonly {
            let mut permissions = fs::metadata(&path)?.permissions();
            permissions.set_readonly(true);
            fs::set_permissions(path, permissions)?;
        }
        let mut metadata = create(&self.original.join(relative_path))?;
        metadata.write_all(&entry.content.size.to_be_bytes())?;
        metadata.write_all(&entry.content.sha256.0)?;
        Ok(())
    }

    pub(super) async fn open_file(&self, path: &str) -> io::Result<Box<dyn FileHandle>> {
        let path = self.current.join(relative(path)?);
        crate::workspace_native::protected(&self.current, &path)?;
        Ok(Box::new(File::open(path)?))
    }

    pub(super) fn exists(&self, path: &str) -> io::Result<bool> {
        let path = self.current.join(relative(path)?);
        crate::workspace_native::protected(&self.current, &path)?;
        match fs::symlink_metadata(path) {
            Ok(metadata) => Ok(metadata.is_file()),
            Err(error) if error.kind() == ErrorKind::NotFound => Ok(false),
            Err(error) => Err(error),
        }
    }

    pub(super) fn original(&self, path: &str) -> io::Result<Option<WorkspaceContentIdentity>> {
        let mut input = match File::open(self.original.join(relative(path)?)) {
            Ok(file) if file.metadata()?.is_file() => file,
            Ok(_) => return Ok(None),
            Err(error)
                if error.kind() == ErrorKind::NotFound
                    || error.kind() == ErrorKind::NotADirectory =>
            {
                return Ok(None)
            }
            Err(error) => return Err(error),
        };
        let mut size = [0; 8];
        let mut sha = [0; 32];
        input.read_exact(&mut size)?;
        input.read_exact(&mut sha)?;
        Ok(Some(WorkspaceContentIdentity {
            size: u64::from_be_bytes(size),
            sha256: WorkspaceContentDigest(sha),
        }))
    }

    /// Keep only one directory iterator per ancestor; neither walk retains
    /// a list of the workspace's files or allocates buffers for their contents.
    pub(super) fn paths(
        &self,
        baseline: bool,
    ) -> io::Result<impl Iterator<Item = io::Result<String>>> {
        Files::new(
            if baseline {
                &self.original
            } else {
                &self.current
            },
            !baseline,
        )
    }
}

/// The exclusively owned temporary tree behind one stage: the staged view and
/// the original content identities. It is removed when its last holder drops.
struct StagingDirectory(tempfile::TempDir);

#[cfg(windows)]
impl Drop for StagingDirectory {
    #[allow(clippy::permissions_set_readonly_false)] // Clears the Windows read-only attribute; it does not broaden ACLs.
    fn drop(&mut self) {
        // Read-only source files must not leave the owned staging directory
        // behind. Do not change permissions anywhere outside this scratch.
        let view = self.0.path().join("view");
        if let Ok(paths) = Files::new(&view, true) {
            for path in paths.filter_map(Result::ok) {
                let path = view.join(path);
                if let Ok(metadata) = fs::symlink_metadata(&path) {
                    let mut permissions = metadata.permissions();
                    if metadata.is_file() && permissions.readonly() {
                        permissions.set_readonly(false);
                        let _ = fs::set_permissions(path, permissions);
                    }
                }
            }
        }
    }
}

fn create(path: &Path) -> io::Result<File> {
    let parent = path
        .parent()
        .ok_or_else(|| invalid("workspace staging file has no parent"))?;
    fs::create_dir_all(parent)?;
    OpenOptions::new().create_new(true).write(true).open(path)
}

fn relative(path: &str) -> io::Result<&Path> {
    validate_relative_path(path).map_err(invalid)?;
    #[cfg(windows)]
    {
        for component in path.split('/') {
            let base = component
                .split('.')
                .next()
                .unwrap_or("")
                .to_ascii_uppercase();
            if component.ends_with(['.', ' '])
                || component.contains(['<', '>', '"', '|', '?', '*'])
                || matches!(
                    base.as_str(),
                    "CON" | "PRN" | "AUX" | "NUL" | "CONIN$" | "CONOUT$"
                )
                || base
                    .strip_prefix("COM")
                    .or_else(|| base.strip_prefix("LPT"))
                    .is_some_and(|suffix| {
                        matches!(
                            suffix,
                            "1" | "2" | "3" | "4" | "5" | "6" | "7" | "8" | "9" | "¹" | "²" | "³"
                        )
                    })
            {
                return Err(invalid(
                    "workspace path is reserved on the Windows staging volume",
                ));
            }
        }
    }
    Ok(Path::new(path))
}

struct Files {
    root: PathBuf,
    open: Vec<ReadDir>,
    skip_journal: bool,
}

impl Files {
    fn new(root: &Path, skip_journal: bool) -> io::Result<Self> {
        Ok(Self {
            root: root.to_path_buf(),
            open: vec![fs::read_dir(root)?],
            skip_journal,
        })
    }

    fn entry(&mut self) -> io::Result<Option<String>> {
        loop {
            let Some(directory) = self.open.last_mut() else {
                return Ok(None);
            };
            let Some(entry) = directory.next() else {
                self.open.pop();
                continue;
            };
            let entry = entry?;
            let path = entry.path();
            let path_relative = path
                .strip_prefix(&self.root)
                .map_err(|_| invalid("workspace staging path escaped its root"))?;
            // Each scope opened inside the stage keeps its journal under its
            // own root. Journals are local bookkeeping, never published.
            if self.skip_journal
                && crate::workspace_access::within_publication_journal(path_relative)
            {
                continue;
            }
            let relative = path_relative
                .components()
                .map(|part| match part {
                    std::path::Component::Normal(name) => name
                        .to_str()
                        .ok_or_else(|| invalid("workspace path is not UTF-8")),
                    _ => Err(invalid("workspace staging path is not relative")),
                })
                .collect::<io::Result<Vec<_>>>()?
                .join("/");
            self::relative(&relative)?;
            let kind = entry.file_type()?;
            if kind.is_dir() {
                self.open.push(fs::read_dir(path)?);
            } else if kind.is_file() {
                return Ok(Some(relative));
            } else {
                return Err(invalid(
                    "workspace staging tree contains a non-regular file",
                ));
            }
        }
    }
}

impl Iterator for Files {
    type Item = io::Result<String>;

    fn next(&mut self) -> Option<Self::Item> {
        self.entry().transpose()
    }
}
