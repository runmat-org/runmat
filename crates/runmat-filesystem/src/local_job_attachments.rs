//! The filesystem of one local batch Script job that received attached files.
//!
//! MATLAB workers of a local cluster share the client's filesystem, so the
//! job keeps the native filesystem. The staged attachment root is the one
//! exception: it is served read-only from the host's exact staged inventory,
//! and the root's parent (the host's private staging area, which also holds
//! other jobs' attachments) is hidden. Routing is decided on the lexically
//! normalized path and, for native paths that exist, on their canonical path,
//! so neither `root/..` nor a symlink into the staging area reaches it.

#[cfg(not(target_arch = "wasm32"))]
use crate::NativePathIntent;
use crate::{
    workspace, workspace_access, AtomicCreateResult, AtomicReplaceOutcome, DirEntry, FileHandle,
    FsBoundedInput, FsManagedReadContract, FsMappedBacking, FsMetadata, FsPathNamespace,
    FsProvider, FsResourceLease, FsResourceLeaseHandle, FsStagedOutput, OpenFlags, ReadManyEntry,
};
use async_trait::async_trait;
use std::{
    io,
    path::{Component, Path, PathBuf},
    sync::Arc,
};

pub struct LocalJobAttachmentFilesystem {
    native: Arc<dyn FsProvider>,
    attached: Arc<dyn FsProvider>,
    root: PathBuf,
    staging: Vec<PathBuf>,
    roots: Vec<PathBuf>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Route {
    Native,
    Attached,
}

impl LocalJobAttachmentFilesystem {
    /// `attached` serves exactly the staged tree under the absolute `root`.
    pub fn new(
        native: Arc<dyn FsProvider>,
        attached: Arc<dyn FsProvider>,
        root: &Path,
    ) -> io::Result<Self> {
        let root = lexical(root)?;
        let parent = root
            .parent()
            .filter(|parent| parent.parent().is_some())
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "attachment root must sit inside a private staging folder",
                )
            })?
            .to_path_buf();
        let mut staging = vec![parent.clone()];
        let mut roots = vec![root.clone()];
        #[cfg(not(target_arch = "wasm32"))]
        {
            if let Ok(canonical) = std::fs::canonicalize(&parent) {
                if canonical != parent {
                    staging.push(canonical);
                }
            }
            if let Ok(canonical) = std::fs::canonicalize(&root) {
                if canonical != root {
                    roots.push(canonical);
                }
            }
        }
        Ok(Self {
            native,
            attached,
            root,
            staging,
            roots,
        })
    }

    fn classify(&self, path: &Path) -> Option<(Route, PathBuf)> {
        for root in &self.roots {
            if let Ok(relative) = path.strip_prefix(root) {
                return Some((Route::Attached, self.root.join(relative)));
            }
        }
        if self.staging.iter().any(|staging| path.starts_with(staging)) {
            return None;
        }
        Some((Route::Native, path.to_path_buf()))
    }

    /// The provider and path for one absolute path; hidden paths do not exist.
    fn route(&self, path: &Path) -> io::Result<(Route, PathBuf)> {
        let normalized = lexical(path)?;
        let (route, routed) = self.classify(&normalized).ok_or_else(hidden)?;
        if route == Route::Attached {
            return Ok((route, routed));
        }
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(canonical) = canonical_existing(&normalized) {
            if let (Route::Attached, routed) = self.classify(&canonical).ok_or_else(hidden)? {
                return Ok((Route::Attached, routed));
            }
        }
        Ok((Route::Native, path.to_path_buf()))
    }

    fn provider(&self, route: Route) -> &dyn FsProvider {
        match route {
            Route::Native => self.native.as_ref(),
            Route::Attached => self.attached.as_ref(),
        }
    }

    /// Workspace transactions and roots never cover the staging area.
    fn require_native(&self, path: &Path) -> io::Result<()> {
        let normalized = lexical(path)?;
        if self
            .staging
            .iter()
            .any(|staging| normalized.starts_with(staging) || staging.starts_with(&normalized))
        {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "a workspace root may not contain the job's attachment staging folder",
            ));
        }
        Ok(())
    }

    fn visible(&self, entries: Vec<DirEntry>) -> Vec<DirEntry> {
        entries
            .into_iter()
            .filter(|entry| {
                lexical(entry.path())
                    .map(|path| self.classify(&path).is_some())
                    .unwrap_or(false)
            })
            .collect()
    }
}

fn hidden() -> io::Error {
    io::Error::new(io::ErrorKind::NotFound, "no such file or directory")
}

/// Absolute path with `.` and `..` removed lexically.
fn lexical(path: &Path) -> io::Result<PathBuf> {
    if !path.is_absolute() && !path.has_root() {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "selected filesystem operation must use an invocation-resolved absolute path",
        ));
    }
    let mut out = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                if out.parent().is_some() {
                    out.pop();
                }
            }
            other => out.push(other.as_os_str()),
        }
    }
    Ok(out)
}

/// Canonical path of the deepest existing ancestor, with the rest appended.
#[cfg(not(target_arch = "wasm32"))]
fn canonical_existing(path: &Path) -> Option<PathBuf> {
    let mut existing = path;
    let mut rest = Vec::new();
    loop {
        if let Ok(canonical) = std::fs::canonicalize(existing) {
            let mut out = canonical;
            for part in rest.iter().rev() {
                out.push(part);
            }
            return Some(out);
        }
        rest.push(existing.file_name()?.to_owned());
        existing = existing.parent()?;
    }
}

fn same_route(a: (Route, PathBuf), b: (Route, PathBuf)) -> io::Result<(Route, PathBuf, PathBuf)> {
    if a.0 != b.0 {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "attached files are read-only",
        ));
    }
    Ok((a.0, a.1, b.1))
}

#[async_trait(?Send)]
impl FsProvider for LocalJobAttachmentFilesystem {
    fn local_workspace_authority(
        &self,
    ) -> Option<&dyn crate::workspace_access::LocalWorkspaceAuthority> {
        self.native.local_workspace_authority()
    }

    fn open_workspace_transfer(
        &self,
        scope: workspace::streaming::WorkspaceTransferScope,
        writable: bool,
    ) -> io::Result<Option<workspace::streaming::WorkspaceTransferAccess<'_>>> {
        self.require_native(Path::new(&scope.root))?;
        self.native.open_workspace_transfer(scope, writable)
    }

    fn supports_workspace_transactions(&self) -> bool {
        self.native.supports_workspace_transactions()
    }

    fn supports_local_async_workspace(&self) -> bool {
        self.native.supports_local_async_workspace()
    }

    fn path_namespace(&self) -> FsPathNamespace {
        self.native.path_namespace()
    }

    fn current_dir_override(&self) -> Option<PathBuf> {
        None
    }

    fn supports_read(&self) -> bool {
        self.native.supports_read()
    }

    fn workspace_access(
        &self,
        root: &Path,
        writable: bool,
        maximum_resident_bytes: u64,
    ) -> io::Result<Box<dyn workspace_access::WorkspaceAccess>> {
        self.require_native(root)?;
        self.native
            .workspace_access(root, writable, maximum_resident_bytes)
    }

    async fn capture_workspace(
        &self,
        request: workspace::WorkspaceCaptureRequest,
    ) -> io::Result<workspace::WorkspaceSnapshot> {
        self.require_native(&request.root)?;
        self.native.capture_workspace(request).await
    }

    async fn lookup_workspace_publication(
        &self,
        request: &workspace::WorkspacePublicationRequest,
    ) -> io::Result<Option<workspace::WorkspacePublicationOutcome>> {
        self.require_native(&request.root)?;
        self.native.lookup_workspace_publication(request).await
    }

    async fn publish_workspace(
        &self,
        request: workspace::WorkspacePublicationRequest,
        budget: crate::workspace::WorkspaceBudget,
    ) -> io::Result<workspace::WorkspacePublicationOutcome> {
        self.require_native(&request.root)?;
        self.native.publish_workspace(request, budget).await
    }

    async fn open_mapped_backing(
        &self,
        path: &Path,
        writable: bool,
    ) -> io::Result<Option<Box<dyn FsMappedBacking>>> {
        let (route, path) = self.route(path)?;
        self.provider(route)
            .open_mapped_backing(&path, writable)
            .await
    }

    fn begin_staged_replace(&self, path: &Path) -> io::Result<Option<Box<dyn FsStagedOutput>>> {
        let (route, path) = self.route(path)?;
        self.provider(route).begin_staged_replace(&path)
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn acquire_native_path(
        &self,
        path: &Path,
        intent: NativePathIntent,
    ) -> io::Result<Option<crate::NativePathGrant>> {
        let (route, path) = self.route(path)?;
        self.provider(route).acquire_native_path(&path, intent)
    }

    async fn open_bounded_input(&self, path: &Path) -> io::Result<Option<FsBoundedInput>> {
        let (route, path) = self.route(path)?;
        self.provider(route).open_bounded_input(&path).await
    }

    fn managed_read_contract(&self) -> Option<FsManagedReadContract> {
        self.native.managed_read_contract()
    }

    fn resource_lease(&self) -> Option<Arc<dyn FsResourceLease>> {
        self.native.resource_lease()
    }

    fn resource_lease_handle(&self) -> Option<FsResourceLeaseHandle> {
        self.native.resource_lease_handle()
    }

    fn open(&self, path: &Path, flags: &OpenFlags) -> io::Result<Box<dyn FileHandle>> {
        let (route, path) = self.route(path)?;
        self.provider(route).open(&path, flags)
    }

    async fn open_async(&self, path: &Path, flags: &OpenFlags) -> io::Result<Box<dyn FileHandle>> {
        let (route, path) = self.route(path)?;
        self.provider(route).open_async(&path, flags).await
    }

    async fn read(&self, path: &Path) -> io::Result<Vec<u8>> {
        let (route, path) = self.route(path)?;
        self.provider(route).read(&path).await
    }

    async fn write(&self, path: &Path, data: &[u8]) -> io::Result<()> {
        let (route, path) = self.route(path)?;
        self.provider(route).write(&path, data).await
    }

    async fn publish_output(
        &self,
        path: &Path,
        data: &[u8],
        expected: Option<&str>,
    ) -> io::Result<String> {
        let (route, path) = self.route(path)?;
        self.provider(route)
            .publish_output(&path, data, expected)
            .await
    }

    async fn remove_output(&self, path: &Path, expected: &str) -> io::Result<()> {
        let (route, path) = self.route(path)?;
        self.provider(route).remove_output(&path, expected).await
    }

    async fn remove_file(&self, path: &Path) -> io::Result<()> {
        let (route, path) = self.route(path)?;
        self.provider(route).remove_file(&path).await
    }

    async fn metadata(&self, path: &Path) -> io::Result<FsMetadata> {
        let (route, path) = self.route(path)?;
        self.provider(route).metadata(&path).await
    }

    async fn symlink_metadata(&self, path: &Path) -> io::Result<FsMetadata> {
        let (route, path) = self.route(path)?;
        self.provider(route).symlink_metadata(&path).await
    }

    async fn read_dir(&self, path: &Path) -> io::Result<Vec<DirEntry>> {
        let (route, path) = self.route(path)?;
        let entries = self.provider(route).read_dir(&path).await?;
        Ok(self.visible(entries))
    }

    async fn unique_directory_entry_with_extension(
        &self,
        directory: &Path,
        extension: &str,
        maximum_entries: usize,
    ) -> io::Result<Option<DirEntry>> {
        let (route, directory) = self.route(directory)?;
        let found = self
            .provider(route)
            .unique_directory_entry_with_extension(&directory, extension, maximum_entries)
            .await?;
        Ok(found.and_then(|entry| self.visible(vec![entry]).pop()))
    }

    async fn read_dir_bounded(
        &self,
        directory: &Path,
        maximum_entries: usize,
    ) -> io::Result<Vec<DirEntry>> {
        let (route, directory) = self.route(directory)?;
        let entries = self
            .provider(route)
            .read_dir_bounded(&directory, maximum_entries)
            .await?;
        Ok(self.visible(entries))
    }

    async fn canonicalize(&self, path: &Path) -> io::Result<PathBuf> {
        let (route, path) = self.route(path)?;
        self.provider(route).canonicalize(&path).await
    }

    async fn create_dir(&self, path: &Path) -> io::Result<()> {
        let (route, path) = self.route(path)?;
        self.provider(route).create_dir(&path).await
    }

    async fn create_dir_all(&self, path: &Path) -> io::Result<()> {
        let (route, path) = self.route(path)?;
        self.provider(route).create_dir_all(&path).await
    }

    async fn remove_dir(&self, path: &Path) -> io::Result<()> {
        let (route, path) = self.route(path)?;
        self.provider(route).remove_dir(&path).await
    }

    async fn remove_dir_all(&self, path: &Path) -> io::Result<()> {
        let (route, path) = self.route(path)?;
        if route == Route::Native {
            self.require_native(&path)?;
        }
        self.provider(route).remove_dir_all(&path).await
    }

    async fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        let (route, from, to) = same_route(self.route(from)?, self.route(to)?)?;
        self.provider(route).rename(&from, &to).await
    }

    async fn rename_replace(&self, from: &Path, to: &Path) -> io::Result<()> {
        let (route, from, to) = same_route(self.route(from)?, self.route(to)?)?;
        self.provider(route).rename_replace(&from, &to).await
    }

    async fn set_readonly(&self, path: &Path, readonly: bool) -> io::Result<()> {
        let (route, path) = self.route(path)?;
        self.provider(route).set_readonly(&path, readonly).await
    }

    async fn atomic_create_new(&self, path: &Path, bytes: &[u8]) -> io::Result<AtomicCreateResult> {
        let (route, path) = self.route(path)?;
        self.provider(route).atomic_create_new(&path, bytes).await
    }

    async fn atomic_replace(&self, path: &Path, bytes: &[u8]) -> io::Result<AtomicReplaceOutcome> {
        let (route, path) = self.route(path)?;
        self.provider(route).atomic_replace(&path, bytes).await
    }

    fn supports_atomic_replace(&self) -> bool {
        self.native.supports_atomic_replace()
    }

    async fn read_many(&self, paths: &[PathBuf]) -> io::Result<Vec<ReadManyEntry>> {
        let mut out = Vec::with_capacity(paths.len());
        for path in paths {
            let (route, routed) = self.route(path)?;
            let mut entries = self
                .provider(route)
                .read_many(std::slice::from_ref(&routed))
                .await?;
            out.append(&mut entries);
        }
        Ok(out)
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use crate::NativeFsProvider;

    fn block<T>(future: impl std::future::Future<Output = T>) -> T {
        futures::executor::block_on(future)
    }

    #[test]
    fn staged_root_reads_through_the_attachment_tree_and_its_parent_is_hidden() {
        let scratch = tempfile::tempdir().unwrap();
        let base = std::fs::canonicalize(scratch.path()).unwrap();
        let staging = base.join("staging");
        let root = staging.join("attempt");
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(root.join("payload.bin"), [1u8, 2, 3]).unwrap();
        std::fs::write(staging.join("other-job.bin"), [9u8]).unwrap();
        let outside = base.join("outside.txt");
        std::fs::write(&outside, b"native").unwrap();
        let attached = crate::sandbox::SelectedAttachmentReadTree::capture(
            &root,
            &[root.join("payload.bin")],
            || true,
        )
        .unwrap();
        let fs = LocalJobAttachmentFilesystem::new(
            Arc::new(NativeFsProvider),
            Arc::new(attached),
            &root,
        )
        .unwrap();

        assert_eq!(
            block(fs.read(&root.join("payload.bin"))).unwrap(),
            [1, 2, 3]
        );
        assert_eq!(block(fs.read(&outside)).unwrap(), b"native");
        let hidden = |result: io::Result<FsMetadata>| matches!(result, Err(error) if error.kind() == io::ErrorKind::NotFound);
        assert!(hidden(block(fs.metadata(&staging))));
        assert!(hidden(block(fs.metadata(&staging.join("other-job.bin")))));
        assert!(hidden(block(
            fs.metadata(&root.join("..").join("other-job.bin"))
        )));
        let write = OpenFlags {
            write: true,
            create: true,
            ..OpenFlags::default()
        };
        assert!(fs.open(&root.join("payload.bin"), &write).is_err());
        assert!(fs.open(&root.join("new.bin"), &write).is_err());
        assert!(!root.join("new.bin").exists());
        assert!(block(fs.write(&staging.join("planted.bin"), b"x")).is_err());
        assert!(!staging.join("planted.bin").exists());
        let listed = block(fs.read_dir(&base)).unwrap();
        assert!(listed.iter().all(|entry| entry.path() != staging.as_path()));
        assert!(listed.iter().any(|entry| entry.path() == outside.as_path()));

        let link = base.join("link-to-staging");
        std::os::unix::fs::symlink(&staging, &link).unwrap();
        assert!(hidden(block(fs.metadata(&link.join("other-job.bin")))));
    }
}
