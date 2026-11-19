//! The browser's synchronous artifact algorithms require an in-memory view.
//! Capture charges that private view to the host's resident staging budget.
use super::{invalid, validate_relative_path, WorkspaceContentIdentity, WorkspaceManifestEntry};
use crate::{
    workspace_access::WorkspaceResourceLimit, FileHandle, FsBoundedInput, FsProvider,
    MemoryFsProvider, OpenFlags,
};
use std::{
    collections::BTreeMap,
    io::{self, ErrorKind, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    sync::Arc,
};

pub(super) struct Staging {
    view: Arc<MemoryFsProvider>,
    root: PathBuf,
    original: BTreeMap<String, WorkspaceContentIdentity>,
    held: u64,
    maximum: u64,
}

impl Staging {
    pub(super) fn new(root: &Path, maximum_resident_bytes: u64) -> io::Result<Self> {
        let view = crate::memory::scope::private_transaction(root)?;
        Ok(Self {
            view: Arc::new(view),
            root: root.to_owned(),
            original: BTreeMap::new(),
            held: 0,
            maximum: maximum_resident_bytes,
        })
    }
    pub(super) fn view(&self) -> Arc<dyn FsProvider> {
        self.view.clone()
    }

    fn path(&self, path: &str) -> io::Result<PathBuf> {
        validate_relative_path(path).map_err(invalid)?;
        Ok(self.root.join(path))
    }

    fn retained_bytes(entry: &WorkspaceManifestEntry) -> u64 {
        // Include the baseline key, tree nodes, owned absolute path and
        // directory path metadata as the browser materializes the view.
        entry.content.size.saturating_add(
            (entry.path.len() as u64)
                .saturating_mul(8)
                .saturating_add(512),
        )
    }

    pub(super) fn create_file(
        &mut self,
        entry: &WorkspaceManifestEntry,
    ) -> io::Result<Box<dyn FileHandle>> {
        // The memory file handle and its committed buffer can be live at
        // the same time. Budget their conservative growth/copy allowance.
        let required = self
            .held
            .saturating_add(Self::retained_bytes(entry))
            .saturating_add(entry.content.size.saturating_mul(2));
        if required > self.maximum {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                WorkspaceResourceLimit {
                    required_bytes: required,
                    maximum_bytes: self.maximum,
                },
            ));
        }
        self.view.open(
            &self.path(&entry.path)?,
            &OpenFlags {
                create_new: true,
                write: true,
                truncate: true,
                ..Default::default()
            },
        )
    }

    pub(super) fn accept_file(&mut self, entry: WorkspaceManifestEntry) -> io::Result<()> {
        self.view
            .set_readonly_project_path(self.path(&entry.path)?, entry.readonly)?;
        self.held = self.held.saturating_add(Self::retained_bytes(&entry));
        self.original.insert(entry.path, entry.content);
        Ok(())
    }

    pub(super) async fn open_file(&self, path: &str) -> io::Result<Box<dyn FileHandle>> {
        let input = self
            .view
            .open_bounded_input(&self.path(path)?)
            .await?
            .ok_or_else(|| invalid("workspace staging has no pinned file handle"))?;
        Ok(Box::new(ReadHandle(input)))
    }

    pub(super) fn original(&self, path: &str) -> io::Result<Option<WorkspaceContentIdentity>> {
        Ok(self.original.get(path).copied())
    }

    pub(super) fn exists(&self, path: &str) -> io::Result<bool> {
        match self.view.metadata_project_path(self.path(path)?) {
            Ok(metadata) => Ok(metadata.is_file()),
            Err(error) if error.kind() == ErrorKind::NotFound => Ok(false),
            Err(error) => Err(error),
        }
    }

    pub(super) fn paths(
        &self,
        baseline: bool,
    ) -> io::Result<impl Iterator<Item = io::Result<String>> + '_> {
        let mut after = self.root.clone();
        let iterator: Box<dyn Iterator<Item = io::Result<String>> + '_> = if baseline {
            Box::new(self.original.keys().cloned().map(Ok))
        } else {
            Box::new(std::iter::from_fn(
                move || match crate::memory::scope::next_transaction_file(
                    &self.view, &self.root, &after,
                ) {
                    Ok(Some(path)) => {
                        after = path;
                        Some(
                            after
                                .strip_prefix(&self.root)
                                .ok()
                                .and_then(Path::to_str)
                                .map(str::to_owned)
                                .ok_or_else(|| invalid("workspace staging file escaped its root")),
                        )
                    }
                    Ok(None) => None,
                    Err(error) => Some(Err(error)),
                },
            ))
        };
        Ok(iterator)
    }
}

struct ReadHandle(FsBoundedInput);

impl Read for ReadHandle {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        self.0.read(buffer)
    }
}

impl Seek for ReadHandle {
    fn seek(&mut self, position: SeekFrom) -> io::Result<u64> {
        self.0.seek(position)
    }
}

impl Write for ReadHandle {
    fn write(&mut self, _: &[u8]) -> io::Result<usize> {
        Err(io::Error::new(
            ErrorKind::PermissionDenied,
            "workspace staging source is read-only",
        ))
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl FileHandle for ReadHandle {}
