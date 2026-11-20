//! Selected filesystem effects for one local documentation root.
use super::*;
use crate::builtins::common::path_state::SearchPath;
use crate::context::host_allocation::CapturedHostAllocation;
use crate::context::selected_file_input::CapturedFileInput;
use runmat_filesystem::{self as fs, FsFileType, FsProvider};
use std::{
    future::{poll_fn, Future},
    path::PathBuf,
    sync::{Arc, Weak},
    task::Poll,
};

const MAX_ENTRIES: usize = 16 * 1024;
const MAX_DEPTH: usize = 32;

pub(super) struct Directory {
    root: PathBuf,
    provider: Arc<dyn FsProvider>,
    input: CapturedFileInput,
    allocation: CapturedHostAllocation,
    cwd: Option<PathBuf>,
    search_path: Option<PathFence>,
}

pub(super) struct PathFence {
    pub(super) owner: Arc<SearchPath>,
    pub(super) generation: u64,
}

/// Identify the source of a result list without retaining filesystem access
/// or using the stored path to open any files.
pub(super) struct DirectoryOrigin {
    root: PathBuf,
    provider: Weak<dyn FsProvider>,
    resource_contract: Option<fs::FsResourceContract>,
    search_path: Weak<SearchPath>,
    generation: u64,
}

impl Directory {
    pub(super) async fn capture(runtime: &RuntimeContext, root: &Path) -> BuiltinResult<Self> {
        let allocation = capture_allocation(runtime)?;
        Self::capture_with_paths(runtime, allocation, root, &[root], None).await
    }

    pub(super) async fn capture_with_paths(
        runtime: &RuntimeContext,
        allocation: CapturedHostAllocation,
        root: &Path,
        known_paths: &[&Path],
        search_path: Option<PathFence>,
    ) -> BuiltinResult<Self> {
        runtime
            .service_ports()
            .require_selected_local_effect(runmat_types::EffectKind::FilesystemRead)?;
        let (provider, root, input, cwd) = {
            let _selected = runtime.enter();
            let (provider, cwd) = fs::capture_provider_for_paths(known_paths).map_err(failure)?;
            let root =
                resolve_path(provider.path_namespace(), cwd.as_deref(), root).map_err(failure)?;
            let input =
                CapturedFileInput::from_selected(provider.clone(), root.clone(), "documentation")
                    .map_err(failure)?;
            (provider, root, input, cwd)
        };
        let mut selected = Self {
            root,
            provider,
            input,
            allocation,
            cwd,
            search_path,
        };
        // Admit an ordinary directory. Use its canonical path for subsequent
        // exact member checks, never the process CWD or a different provider.
        let metadata = selected
            .io(runtime, selected.provider.symlink_metadata(&selected.root))
            .await
            .map_err(failure)?;
        if !metadata.is_dir() {
            return Err(limit("documentation root must be an ordinary directory"));
        }
        let canonical = selected
            .io(runtime, selected.provider.canonicalize(&selected.root))
            .await
            .map_err(failure)?;
        selected.root = canonical;
        selected.check(runtime)?;
        Ok(selected)
    }

    pub(super) fn check(&self, runtime: &RuntimeContext) -> BuiltinResult<()> {
        self.allocation
            .check(runtime)
            .map_err(|error| failure(io::Error::other(error.to_string())))?;
        self.input.check().map_err(failure)?;
        if self.search_path.as_ref().is_some_and(|fence| {
            runtime
                .search_path()
                .is_none_or(|owner| !Arc::ptr_eq(owner, &fence.owner))
                || fence.owner.generation() != fence.generation
                || !fence.owner.source_authority_current()
        }) {
            return Err(failure(io::Error::new(
                io::ErrorKind::Interrupted,
                "selected toolbox search path changed during documentation indexing",
            )));
        }
        Ok(())
    }

    pub(super) fn root(&self) -> &Path {
        &self.root
    }

    pub(super) fn origin(&self) -> Option<DirectoryOrigin> {
        let path = self.search_path.as_ref()?;
        Some(DirectoryOrigin {
            root: self.root.clone(),
            provider: Arc::downgrade(&self.provider),
            resource_contract: self.input.resource_contract(),
            search_path: Arc::downgrade(&path.owner),
            generation: path.generation,
        })
    }

    pub(super) fn matches_origin(&self, origin: &DirectoryOrigin) -> bool {
        self.root == origin.root
            && origin.provider.ptr_eq(&Arc::downgrade(&self.provider))
            && self.input.resource_contract() == origin.resource_contract
            && self.search_path.as_ref().is_some_and(|path| {
                path.generation == origin.generation
                    && origin.search_path.ptr_eq(&Arc::downgrade(&path.owner))
            })
    }

    pub(super) fn namespace(&self) -> fs::FsPathNamespace {
        self.provider.path_namespace()
    }

    pub(super) async fn search_root(
        &self,
        runtime: &RuntimeContext,
        path: &Path,
        protect_alias: bool,
    ) -> BuiltinResult<Option<PathBuf>> {
        let path = resolve_path(self.namespace(), self.cwd.as_deref(), path).map_err(failure)?;
        let metadata = match self
            .io(runtime, self.provider.symlink_metadata(&path))
            .await
        {
            Ok(metadata) => metadata,
            Err(error)
                if matches!(
                    error.kind(),
                    io::ErrorKind::NotFound | io::ErrorKind::NotADirectory
                ) =>
            {
                return Ok(None)
            }
            Err(error) if !protect_alias && error.kind() == io::ErrorKind::PermissionDenied => {
                return Ok(None)
            }
            Err(error) => return Err(failure(error)),
        };
        if !metadata.is_dir() && !(protect_alias && metadata.is_symlink()) {
            return Ok(None);
        }
        self.io(runtime, self.provider.canonicalize(&path))
            .await
            .map(Some)
            .map_err(failure)
    }

    pub(super) async fn read_info_xml(
        &self,
        runtime: &RuntimeContext,
        toolbox: &Path,
        maximum: usize,
    ) -> BuiltinResult<Option<Vec<u8>>> {
        self.check_member(runtime, toolbox, FsFileType::Directory)
            .await?;
        let metadata = toolbox.join("info.xml");
        match self
            .io(runtime, self.provider.symlink_metadata(&metadata))
            .await
        {
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(failure(error)),
            Ok(source) if source.is_file() => {
                self.check_member(runtime, &metadata, FsFileType::File)
                    .await?;
                self.bounded_read(runtime, &metadata, maximum)
                    .await
                    .map(Some)
            }
            Ok(_) => Err(limit("selected info.xml must be an ordinary file")),
        }
    }

    pub(super) fn require_atomic_replace(&self) -> BuiltinResult<()> {
        if self.provider.supports_atomic_replace() {
            return Ok(());
        }
        Err(failure(io::Error::new(
            io::ErrorKind::Unsupported,
            "selected documentation filesystem cannot atomically publish an index",
        )))
    }

    pub(super) async fn html_sources(
        &self,
        runtime: &RuntimeContext,
    ) -> BuiltinResult<Vec<(String, PathBuf)>> {
        let mut pending = vec![(0, String::new(), self.root.clone())];
        let mut files = Vec::new();
        let mut count = 0;
        while let Some((depth, prefix, directory)) = pending.pop() {
            self.check_member(runtime, &directory, FsFileType::Directory)
                .await?;
            let entries = self
                .io(runtime, self.provider.read_dir(&directory))
                .await
                .map_err(failure)?;
            if entries.len() > MAX_ENTRIES - count {
                return Err(limit(
                    "documentation tree exceeds the directory inventory limit",
                ));
            }
            count += entries.len();
            for entry in entries {
                self.check(runtime)?;
                let name = entry
                    .file_name()
                    .to_str()
                    .filter(|name| valid_component(name))
                    .ok_or_else(|| {
                        limit("documentation tree contains an invalid UTF-8 path component")
                    })?;
                let kind = entry.file_type();
                if kind != FsFileType::Directory && (kind != FsFileType::File || !is_html(name)) {
                    continue;
                }
                // MATLAB and RunMat's generated index data are not sources.
                if kind == FsFileType::Directory && name.starts_with("helpsearch-v") {
                    continue;
                }
                let relative = if prefix.is_empty() {
                    name.to_owned()
                } else {
                    format!("{prefix}/{name}")
                };
                if !valid_relative_path(&relative) {
                    return Err(limit("local documentation path exceeds the index limit"));
                }
                let path = directory.join(name);
                if kind == FsFileType::Directory {
                    if depth == MAX_DEPTH {
                        return Err(limit(
                            "documentation tree exceeds the supported nesting depth",
                        ));
                    }
                    pending.push((depth + 1, relative, path));
                } else {
                    if files.len() == MAX_PAGES {
                        return Err(limit("documentation tree exceeds the HTML page limit"));
                    }
                    files.push((relative, path));
                }
            }
        }
        files.sort_by(|a, b| a.0.cmp(&b.0));
        if files.windows(2).any(|pair| pair[0].0 == pair[1].0) {
            return Err(limit(
                "selected documentation inventory contains duplicate page paths",
            ));
        }
        Ok(files)
    }

    pub(super) async fn read_html(
        &self,
        runtime: &RuntimeContext,
        path: &Path,
        max: usize,
    ) -> BuiltinResult<Option<Vec<u8>>> {
        let metadata = self.check_member(runtime, path, FsFileType::File).await?;
        if metadata.is_empty() {
            return Ok(None);
        }
        self.bounded_read(runtime, path, max).await.map(Some)
    }

    pub(super) async fn load_index(&self, runtime: &RuntimeContext) -> BuiltinResult<Vec<u8>> {
        let path = self.root.join(INDEX_FILE_NAME);
        self.check_member(runtime, &path, FsFileType::File).await?;
        self.bounded_read(runtime, &path, MAX_INDEX_BYTES).await
    }

    pub(super) async fn publish(
        &self,
        runtime: &RuntimeContext,
        payload: &[u8],
    ) -> BuiltinResult<AtomicReplaceOutcome> {
        self.check_member(runtime, &self.root, FsFileType::Directory)
            .await?;
        let path = self.root.join(INDEX_FILE_NAME);
        match self
            .io(runtime, self.provider.symlink_metadata(&path))
            .await
        {
            Ok(metadata) if metadata.is_file() => {}
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Ok(_) => return Err(limit("local index destination is not an ordinary file")),
            Err(error) => return Err(failure(error)),
        }
        self.io(runtime, self.provider.atomic_replace(&path, payload))
            .await
            .map_err(failure)
    }

    async fn check_member(
        &self,
        runtime: &RuntimeContext,
        path: &Path,
        kind: FsFileType,
    ) -> BuiltinResult<fs::FsMetadata> {
        let selected = self
            .io(runtime, self.provider.symlink_metadata(path))
            .await
            .map_err(failure)?;
        if selected.file_type() != kind
            || self
                .io(runtime, self.provider.canonicalize(path))
                .await
                .map_err(failure)?
                != path
        {
            return Err(limit("local documentation member changed or is an alias"));
        }
        Ok(selected)
    }

    async fn bounded_read(
        &self,
        runtime: &RuntimeContext,
        path: &Path,
        max: usize,
    ) -> BuiltinResult<Vec<u8>> {
        self.io(
            runtime,
            self.input.read_direct_at(path, max, || {
                self.check(runtime)
                    .map_err(|error| io::Error::other(error.to_string()))
            }),
        )
        .await
        .map_err(failure)
    }

    async fn io<T>(
        &self,
        runtime: &RuntimeContext,
        operation: impl Future<Output = io::Result<T>>,
    ) -> io::Result<T> {
        let mut pending = std::pin::pin!(operation);
        let mut terminal = None;
        let interrupted = runtime
            .cpu_cooperation()
            .await_cancellable(poll_fn(|cx| {
                self.check(runtime)
                    .map_err(|error| io::Error::other(error.to_string()))?;
                let _selected = runtime.enter();
                match pending.as_mut().poll(cx) {
                    Poll::Pending => Poll::Pending,
                    Poll::Ready(result) => {
                        terminal = Some(result);
                        Poll::Ready(Ok::<(), io::Error>(()))
                    }
                }
            }))
            .await;
        if let Some(result) = terminal {
            // A terminal provider receipt remains authoritative if
            // cancellation is observed just after an atomic publication.
            return result;
        }
        interrupted
            .map_err(|error| io::Error::new(io::ErrorKind::Interrupted, error.to_string()))??;
        Err(io::Error::other(
            "local documentation filesystem returned no completion",
        ))
    }
}

pub(super) fn is_html(name: &str) -> bool {
    Path::new(name)
        .extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| {
            extension.eq_ignore_ascii_case("html") || extension.eq_ignore_ascii_case("htm")
        })
}

pub(super) fn capture_allocation(
    runtime: &RuntimeContext,
) -> BuiltinResult<CapturedHostAllocation> {
    let allocation = CapturedHostAllocation::capture(runtime)
        .map_err(|error| failure(io::Error::other(error.to_string())))?;
    if allocation.is_managed() {
        return Err(failure(io::Error::new(
            io::ErrorKind::Unsupported,
            "local documentation index has no managed parser and cursor accounting",
        )));
    }
    Ok(allocation)
}

fn resolve_path(
    namespace: fs::FsPathNamespace,
    cwd: Option<&Path>,
    path: &Path,
) -> io::Result<PathBuf> {
    use std::path::Component;
    if path.as_os_str().is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "expected a nonempty folder path",
        ));
    }
    if namespace.is_absolute(path) {
        return Ok(path.to_path_buf());
    }
    if path
        .components()
        .any(|component| matches!(component, Component::Prefix(_) | Component::RootDir))
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "folder path is not absolute in the selected filesystem",
        ));
    }
    let cwd = cwd.ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::Unsupported,
            "selected filesystem has no working directory",
        )
    })?;
    Ok(cwd.join(path))
}
