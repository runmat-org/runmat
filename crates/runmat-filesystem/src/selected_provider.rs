//! Read/write attenuation for one already-authenticated selected provider.
//! This wrapper never creates authority: the native host constructs it only
//! after joining the exact reached effect issuers to its live provider.

#[cfg(not(target_arch = "wasm32"))]
use crate::NativePathIntent;
use crate::{
    data_contract::{
        DataChunkUploadRequest, DataChunkUploadTarget, DataManifestDescriptor, DataManifestRequest,
    },
    execution, workspace, workspace_access, AtomicCreateResult, AtomicReplaceOutcome, DirEntry,
    FileHandle, FsBoundedInput, FsManagedReadContract, FsMappedBacking, FsMetadata,
    FsPathNamespace, FsProvider, FsResourceLease, FsResourceLeaseHandle, FsStagedOutput, OpenFlags,
    ReadManyEntry,
};
use async_trait::async_trait;
use std::{
    io,
    path::{Path, PathBuf},
    sync::Arc,
};

pub struct SelectedFsProvider {
    inner: Arc<dyn FsProvider>,
    read: bool,
    write: bool,
}

impl SelectedFsProvider {
    pub fn new(inner: Arc<dyn FsProvider>, read: bool, write: bool) -> io::Result<Self> {
        if !read && !write {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "selected filesystem has no admitted operation",
            ));
        }
        Ok(Self { inner, read, write })
    }

    fn require_read(&self) -> io::Result<()> {
        if self.read {
            Ok(())
        } else {
            Err(denied())
        }
    }

    fn require_write(&self) -> io::Result<()> {
        if self.write {
            Ok(())
        } else {
            Err(denied())
        }
    }

    fn require_absolute(&self, path: &Path) -> io::Result<()> {
        if self.inner.path_namespace().is_absolute(path) {
            Ok(())
        } else {
            Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "selected filesystem operation must use an invocation-resolved absolute path",
            ))
        }
    }

    fn require_workspace_paths(&self, root: &Path, excluded: &[PathBuf]) -> io::Result<()> {
        self.require_absolute(root)?;
        for path in excluded {
            require_workspace_relative(path)?;
        }
        Ok(())
    }

    fn require_publication_paths(
        &self,
        request: &workspace::WorkspacePublicationRequest,
    ) -> io::Result<()> {
        self.require_workspace_paths(&request.root, &request.excluded_subtrees)?;
        for edit in &request.edits {
            match edit {
                workspace::WorkspaceEdit::Write { path, .. }
                | workspace::WorkspaceEdit::Remove { path } => require_workspace_relative(path)?,
                workspace::WorkspaceEdit::Rename { from, to } => {
                    require_workspace_relative(from)?;
                    require_workspace_relative(to)?;
                }
            }
        }
        Ok(())
    }
}

fn require_workspace_relative(path: &Path) -> io::Result<()> {
    if path.as_os_str().is_empty()
        || path
            .components()
            .any(|part| !matches!(part, std::path::Component::Normal(_)))
    {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "workspace edit or exclusion must remain relative to its admitted root",
        ));
    }
    Ok(())
}

fn denied() -> io::Error {
    io::Error::new(
        io::ErrorKind::PermissionDenied,
        "selected filesystem effect is not admitted",
    )
}

impl crate::workspace_access::LocalWorkspaceAuthority for SelectedFsProvider {
    fn capture_local(
        &self,
        request: workspace::WorkspaceCaptureRequest,
    ) -> io::Result<workspace::WorkspaceSnapshot> {
        self.require_read()?;
        self.require_workspace_paths(&request.root, &request.excluded_subtrees)?;
        self.inner
            .local_workspace_authority()
            .ok_or_else(denied)?
            .capture_local(request)
    }

    fn publish_local(
        &self,
        request: workspace::WorkspacePublicationRequest,
        budget: workspace::WorkspaceBudget,
    ) -> io::Result<workspace::WorkspacePublicationOutcome> {
        self.require_read()?;
        self.require_write()?;
        self.require_publication_paths(&request)?;
        self.inner
            .local_workspace_authority()
            .ok_or_else(denied)?
            .publish_local(request, budget)
    }

    fn lookup_local(
        &self,
        request: &workspace::WorkspacePublicationRequest,
    ) -> io::Result<Option<workspace::WorkspacePublicationOutcome>> {
        self.require_read()?;
        self.require_publication_paths(request)?;
        self.inner
            .local_workspace_authority()
            .ok_or_else(denied)?
            .lookup_local(request)
    }
}

#[async_trait(?Send)]
impl FsProvider for SelectedFsProvider {
    fn local_workspace_authority(
        &self,
    ) -> Option<&dyn crate::workspace_access::LocalWorkspaceAuthority> {
        self.inner.local_workspace_authority()?;
        Some(self)
    }

    fn open_workspace_transfer(
        &self,
        scope: workspace::streaming::WorkspaceTransferScope,
        writable: bool,
    ) -> io::Result<Option<workspace::streaming::WorkspaceTransferAccess<'_>>> {
        self.require_read()?;
        if writable {
            self.require_write()?;
        }
        workspace::streaming::validate_scope(&scope)?;
        self.require_absolute(Path::new(&scope.root))?;
        let opened = self
            .inner
            .open_workspace_transfer(scope.clone(), writable)?;
        if opened
            .as_ref()
            .is_some_and(|bound| !bound.matches(&scope, writable))
        {
            return Err(denied());
        }
        Ok(opened)
    }

    fn supports_workspace_transactions(&self) -> bool {
        self.read && self.write && self.inner.supports_workspace_transactions()
    }

    fn supports_local_async_workspace(&self) -> bool {
        self.read && self.write && self.inner.supports_local_async_workspace()
    }

    fn path_namespace(&self) -> FsPathNamespace {
        self.inner.path_namespace()
    }
    fn current_dir_override(&self) -> Option<PathBuf> {
        // InvocationFilesystem owns the selected working directory and gates
        // its visibility with EnvironmentRead. Never expose the underlying
        // provider's ambient/default directory through this attenuated owner.
        None
    }
    fn supports_read(&self) -> bool {
        self.read && self.inner.supports_read()
    }

    fn workspace_access(
        &self,
        root: &Path,
        writable: bool,
        maximum_resident_bytes: u64,
    ) -> io::Result<Box<dyn workspace_access::WorkspaceAccess>> {
        self.require_absolute(root)?;
        if writable {
            self.require_read()?;
            self.require_write()?;
        } else {
            self.require_read()?;
        }
        self.inner
            .workspace_access(root, writable, maximum_resident_bytes)
    }
    async fn capture_workspace(
        &self,
        request: workspace::WorkspaceCaptureRequest,
    ) -> io::Result<workspace::WorkspaceSnapshot> {
        self.require_read()?;
        self.require_workspace_paths(&request.root, &request.excluded_subtrees)?;
        self.inner.capture_workspace(request).await
    }
    async fn lookup_workspace_publication(
        &self,
        request: &workspace::WorkspacePublicationRequest,
    ) -> io::Result<Option<workspace::WorkspacePublicationOutcome>> {
        self.require_read()?;
        self.require_publication_paths(request)?;
        self.inner.lookup_workspace_publication(request).await
    }
    async fn publish_workspace(
        &self,
        request: workspace::WorkspacePublicationRequest,
        budget: crate::workspace::WorkspaceBudget,
    ) -> io::Result<workspace::WorkspacePublicationOutcome> {
        self.require_write()?;
        self.require_publication_paths(&request)?;
        self.inner.publish_workspace(request, budget).await
    }
    async fn transition_execution(
        &self,
        work: &execution::ExecutionWorkId,
        command: execution::ExecutionLeaseCommand,
    ) -> io::Result<execution::ExecutionLeaseOutcome> {
        self.require_write()?;
        self.inner.transition_execution(work, command).await
    }
    async fn publish_workspace_fenced(
        &self,
        request: workspace::WorkspacePublicationRequest,
        lease: &execution::ExecutionLease,
        budget: crate::workspace::WorkspaceBudget,
    ) -> io::Result<execution::FencedWorkspacePublicationOutcome> {
        self.require_write()?;
        self.require_publication_paths(&request)?;
        self.inner
            .publish_workspace_fenced(request, lease, budget)
            .await
    }
    async fn open_mapped_backing(
        &self,
        path: &Path,
        writable: bool,
    ) -> io::Result<Option<Box<dyn FsMappedBacking>>> {
        self.require_absolute(path)?;
        if writable {
            self.require_read()?;
            self.require_write()?;
        } else {
            self.require_read()?;
        }
        self.inner.open_mapped_backing(path, writable).await
    }
    fn begin_staged_replace(&self, path: &Path) -> io::Result<Option<Box<dyn FsStagedOutput>>> {
        self.require_write()?;
        self.require_absolute(path)?;
        self.inner.begin_staged_replace(path)
    }
    #[cfg(not(target_arch = "wasm32"))]
    fn acquire_native_path(
        &self,
        path: &Path,
        intent: NativePathIntent,
    ) -> io::Result<Option<crate::NativePathGrant>> {
        self.require_absolute(path)?;
        match intent {
            NativePathIntent::Read | NativePathIntent::ProcessWorkingDirectory => {
                self.require_read()?
            }
            NativePathIntent::ReadWriteCreate => {
                self.require_read()?;
                self.require_write()?;
            }
        }
        self.inner.acquire_native_path(path, intent)
    }
    async fn open_bounded_input(&self, path: &Path) -> io::Result<Option<FsBoundedInput>> {
        self.require_read()?;
        self.require_absolute(path)?;
        self.inner.open_bounded_input(path).await
    }
    #[cfg(target_os = "linux")]
    fn capture_scoped_input_directory(
        &self,
        directory: &Path,
    ) -> io::Result<Option<Arc<crate::FsScopedInputDirectory>>> {
        self.require_read()?;
        self.require_absolute(directory)?;
        self.inner.capture_scoped_input_directory(directory)
    }
    fn managed_read_contract(&self) -> Option<FsManagedReadContract> {
        self.read
            .then(|| self.inner.managed_read_contract())
            .flatten()
    }
    fn resource_lease(&self) -> Option<Arc<dyn FsResourceLease>> {
        (self.read || self.write)
            .then(|| self.inner.resource_lease())
            .flatten()
    }
    fn resource_lease_handle(&self) -> Option<FsResourceLeaseHandle> {
        (self.read || self.write)
            .then(|| self.inner.resource_lease_handle())
            .flatten()
    }
    fn open(&self, path: &Path, flags: &OpenFlags) -> io::Result<Box<dyn FileHandle>> {
        self.require_absolute(path)?;
        let writable =
            flags.write || flags.append || flags.truncate || flags.create || flags.create_new;
        if flags.read || !writable {
            self.require_read()?;
        }
        if writable {
            self.require_write()?;
        }
        self.inner.open(path, flags)
    }
    async fn open_async(&self, path: &Path, flags: &OpenFlags) -> io::Result<Box<dyn FileHandle>> {
        self.require_absolute(path)?;
        let writable =
            flags.write || flags.append || flags.truncate || flags.create || flags.create_new;
        if flags.read || !writable {
            self.require_read()?;
        }
        if writable {
            self.require_write()?;
        }
        self.inner.open_async(path, flags).await
    }
    async fn read(&self, path: &Path) -> io::Result<Vec<u8>> {
        self.require_read()?;
        self.require_absolute(path)?;
        self.inner.read(path).await
    }
    async fn read_version(
        &self,
        path: &Path,
        version: &str,
        size: u64,
        snapshot: &str,
    ) -> io::Result<Vec<u8>> {
        self.require_read()?;
        self.require_absolute(path)?;
        self.inner.read_version(path, version, size, snapshot).await
    }
    fn supports_sync_version_ranges(&self) -> bool {
        self.read && self.inner.supports_sync_version_ranges()
    }

    fn read_version_range_sync(
        &self,
        path: &Path,
        version: &str,
        size: u64,
        snapshot: &str,
        offset: u64,
        length: usize,
    ) -> io::Result<Vec<u8>> {
        self.require_read()?;
        self.require_absolute(path)?;
        self.inner
            .read_version_range_sync(path, version, size, snapshot, offset, length)
    }

    async fn read_version_range(
        &self,
        path: &Path,
        version: &str,
        size: u64,
        snapshot: &str,
        offset: u64,
        length: usize,
    ) -> io::Result<Vec<u8>> {
        self.require_read()?;
        self.require_absolute(path)?;
        self.inner
            .read_version_range(path, version, size, snapshot, offset, length)
            .await
    }

    fn supports_version_range_into(&self) -> bool {
        self.read && self.inner.supports_version_range_into()
    }

    fn read_version_range_into(
        &self,
        path: &Path,
        version: &str,
        size: u64,
        snapshot: &str,
        offset: u64,
        destination: &mut [u8],
    ) -> io::Result<()> {
        self.require_read()?;
        self.require_absolute(path)?;
        self.inner
            .read_version_range_into(path, version, size, snapshot, offset, destination)
    }
    async fn write(&self, path: &Path, data: &[u8]) -> io::Result<()> {
        self.require_write()?;
        self.require_absolute(path)?;
        self.inner.write(path, data).await
    }
    async fn publish_output(
        &self,
        path: &Path,
        data: &[u8],
        expected: Option<&str>,
    ) -> io::Result<String> {
        self.require_write()?;
        self.require_absolute(path)?;
        self.inner.publish_output(path, data, expected).await
    }
    async fn remove_output(&self, path: &Path, expected: &str) -> io::Result<()> {
        self.require_write()?;
        self.require_absolute(path)?;
        self.inner.remove_output(path, expected).await
    }
    async fn remove_file(&self, path: &Path) -> io::Result<()> {
        self.require_write()?;
        self.require_absolute(path)?;
        self.inner.remove_file(path).await
    }
    async fn metadata(&self, path: &Path) -> io::Result<FsMetadata> {
        self.require_read()?;
        self.require_absolute(path)?;
        self.inner.metadata(path).await
    }
    async fn symlink_metadata(&self, path: &Path) -> io::Result<FsMetadata> {
        self.require_read()?;
        self.require_absolute(path)?;
        self.inner.symlink_metadata(path).await
    }
    async fn read_link(&self, path: &Path) -> io::Result<PathBuf> {
        self.require_read()?;
        self.require_absolute(path)?;
        self.inner.read_link(path).await
    }
    async fn read_dir(&self, path: &Path) -> io::Result<Vec<DirEntry>> {
        self.require_read()?;
        self.require_absolute(path)?;
        self.inner.read_dir(path).await
    }
    async fn unique_directory_entry_with_extension(
        &self,
        directory: &Path,
        extension: &str,
        maximum_entries: usize,
    ) -> io::Result<Option<DirEntry>> {
        self.require_read()?;
        self.require_absolute(directory)?;
        self.inner
            .unique_directory_entry_with_extension(directory, extension, maximum_entries)
            .await
    }
    async fn read_dir_bounded(
        &self,
        directory: &Path,
        maximum_entries: usize,
    ) -> io::Result<Vec<DirEntry>> {
        self.require_read()?;
        self.require_absolute(directory)?;
        self.inner
            .read_dir_bounded(directory, maximum_entries)
            .await
    }
    async fn canonicalize(&self, path: &Path) -> io::Result<PathBuf> {
        self.require_read()?;
        self.require_absolute(path)?;
        self.inner.canonicalize(path).await
    }
    async fn create_dir(&self, path: &Path) -> io::Result<()> {
        self.require_write()?;
        self.require_absolute(path)?;
        self.inner.create_dir(path).await
    }
    async fn create_dir_all(&self, path: &Path) -> io::Result<()> {
        self.require_write()?;
        self.require_absolute(path)?;
        self.inner.create_dir_all(path).await
    }
    async fn remove_dir(&self, path: &Path) -> io::Result<()> {
        self.require_write()?;
        self.require_absolute(path)?;
        self.inner.remove_dir(path).await
    }
    async fn remove_dir_all(&self, path: &Path) -> io::Result<()> {
        self.require_write()?;
        self.require_absolute(path)?;
        self.inner.remove_dir_all(path).await
    }
    async fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        self.require_write()?;
        self.require_absolute(from)?;
        self.require_absolute(to)?;
        self.inner.rename(from, to).await
    }
    async fn rename_replace(&self, from: &Path, to: &Path) -> io::Result<()> {
        self.require_write()?;
        self.require_absolute(from)?;
        self.require_absolute(to)?;
        self.inner.rename_replace(from, to).await
    }
    async fn set_readonly(&self, path: &Path, readonly: bool) -> io::Result<()> {
        self.require_write()?;
        self.require_absolute(path)?;
        self.inner.set_readonly(path, readonly).await
    }
    async fn atomic_create_new(&self, path: &Path, bytes: &[u8]) -> io::Result<AtomicCreateResult> {
        self.require_write()?;
        self.require_absolute(path)?;
        self.inner.atomic_create_new(path, bytes).await
    }
    async fn atomic_replace(&self, path: &Path, bytes: &[u8]) -> io::Result<AtomicReplaceOutcome> {
        self.require_write()?;
        self.require_absolute(path)?;
        self.inner.atomic_replace(path, bytes).await
    }
    fn supports_atomic_replace(&self) -> bool {
        self.write && self.inner.supports_atomic_replace()
    }
    async fn read_many(&self, paths: &[PathBuf]) -> io::Result<Vec<ReadManyEntry>> {
        self.require_read()?;
        for path in paths {
            self.require_absolute(path)?;
        }
        self.inner.read_many(paths).await
    }
    async fn data_manifest_descriptor(
        &self,
        _request: &DataManifestRequest,
    ) -> io::Result<DataManifestDescriptor> {
        self.require_read()?;
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "dataset metadata requires a separate selected remote service",
        ))
    }
    async fn data_chunk_upload_targets(
        &self,
        _request: &DataChunkUploadRequest,
    ) -> io::Result<Vec<DataChunkUploadTarget>> {
        self.require_read()?;
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "dataset upload targets require a separate selected remote service",
        ))
    }
    async fn data_upload_chunk(
        &self,
        _target: &DataChunkUploadTarget,
        _data: &[u8],
    ) -> io::Result<()> {
        self.require_write()?;
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "dataset chunk upload requires a separate selected remote service",
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn read_and_write_issuers_attenuate_the_actual_provider() {
        let memory = crate::MemoryFsProvider::new();
        memory.write_project_path("/sample", b"original").unwrap();
        let source: Arc<dyn FsProvider> = Arc::new(memory.clone());
        let read_only = SelectedFsProvider::new(Arc::clone(&source), true, false).unwrap();
        assert_eq!(
            futures::executor::block_on(read_only.read(Path::new("/sample"))).unwrap(),
            b"original"
        );
        assert_eq!(
            futures::executor::block_on(read_only.write(Path::new("/sample"), b"changed"))
                .unwrap_err()
                .kind(),
            io::ErrorKind::PermissionDenied
        );
        assert_eq!(memory.read_project_path("/sample").unwrap(), b"original");

        let write_only = SelectedFsProvider::new(source, false, true).unwrap();
        assert_eq!(
            futures::executor::block_on(write_only.read(Path::new("/sample")))
                .unwrap_err()
                .kind(),
            io::ErrorKind::PermissionDenied
        );
        futures::executor::block_on(write_only.write(Path::new("/sample"), b"changed")).unwrap();
        assert_eq!(memory.read_project_path("/sample").unwrap(), b"changed");
    }

    #[test]
    fn write_flags_require_write_issuer_even_when_read_is_requested() {
        let source: Arc<dyn FsProvider> = Arc::new(crate::MemoryFsProvider::new());
        let read_only = SelectedFsProvider::new(source, true, false).unwrap();
        let flags = OpenFlags {
            read: true,
            create: true,
            ..OpenFlags::default()
        };
        assert_eq!(
            read_only
                .open(Path::new("/missing"), &flags)
                .err()
                .expect("write-including open must be rejected")
                .kind(),
            io::ErrorKind::PermissionDenied
        );
    }

    #[test]
    fn direct_relative_provider_calls_cannot_inherit_process_working_directory() {
        let memory = crate::MemoryFsProvider::new();
        memory.write_project_path("/input", b"original").unwrap();
        let selected = SelectedFsProvider::new(Arc::new(memory.clone()), true, true).unwrap();
        assert_eq!(
            futures::executor::block_on(selected.read(Path::new("input")))
                .unwrap_err()
                .kind(),
            io::ErrorKind::PermissionDenied
        );
        assert_eq!(
            futures::executor::block_on(selected.write(Path::new("input"), b"changed"))
                .unwrap_err()
                .kind(),
            io::ErrorKind::PermissionDenied
        );
        assert_eq!(memory.read_project_path("/input").unwrap(), b"original");
    }

    #[test]
    fn selected_workspace_transaction_preserves_relative_members_and_effect_rights() {
        use workspace::{
            WorkspaceCaptureRequest, WorkspaceEdit, WorkspacePublicationId,
            WorkspacePublicationOutcome, WorkspacePublicationRequest,
        };
        let memory = crate::MemoryFsProvider::new();
        memory
            .write_project_path("/project/model.m", b"old")
            .unwrap();
        memory
            .write_project_path("/project/build/cache", b"ignored")
            .unwrap();
        memory
            .write_project_path("/unrelated.m", b"outside")
            .unwrap();
        let source: Arc<dyn FsProvider> = Arc::new(memory.clone());
        let selected = SelectedFsProvider::new(Arc::clone(&source), true, true).unwrap();
        let read_only = SelectedFsProvider::new(source, true, false).unwrap();
        futures::executor::block_on(async {
            let capture = WorkspaceCaptureRequest {
                root: "/project".into(),
                excluded_subtrees: vec!["build".into()],
                max_files: 1,
                max_bytes: 8,
            };
            let held = selected.capture_workspace(capture.clone()).await.unwrap();
            assert_eq!(held.files[0].path, Path::new("model.m"));
            let request = WorkspacePublicationRequest {
                id: WorkspacePublicationId::new(),
                root: capture.root,
                excluded_subtrees: capture.excluded_subtrees,
                expected_revision: held.revision,
                edits: vec![WorkspaceEdit::Write {
                    path: "model.m".into(),
                    bytes: b"new".to_vec(),
                }],
            };
            assert_eq!(
                read_only
                    .publish_workspace(
                        request.clone(),
                        crate::workspace::WorkspaceBudget::admitted(1 << 30, 0).unwrap()
                    )
                    .await
                    .unwrap_err()
                    .kind(),
                io::ErrorKind::PermissionDenied
            );
            for path in ["../unrelated.m", "/unrelated.m"] {
                let mut invalid = request.clone();
                invalid.edits = vec![WorkspaceEdit::Remove { path: path.into() }];
                assert_eq!(
                    selected
                        .publish_workspace(
                            invalid,
                            crate::workspace::WorkspaceBudget::admitted(1 << 30, 0).unwrap()
                        )
                        .await
                        .unwrap_err()
                        .kind(),
                    io::ErrorKind::PermissionDenied
                );
            }
            let result = selected
                .publish_workspace(
                    request.clone(),
                    crate::workspace::WorkspaceBudget::admitted(1 << 30, 0).unwrap(),
                )
                .await
                .unwrap();
            assert!(matches!(
                result,
                WorkspacePublicationOutcome::Published { .. }
            ));
            assert_eq!(
                selected
                    .lookup_workspace_publication(&request)
                    .await
                    .unwrap(),
                Some(result)
            );
        });
        assert_eq!(
            memory.read_project_path("/project/model.m").unwrap(),
            b"new"
        );
        assert_eq!(
            memory.read_project_path("/unrelated.m").unwrap(),
            b"outside"
        );
    }

    #[test]
    fn selected_provider_never_exposes_the_underlying_default_directory() {
        let source: Arc<dyn FsProvider> = Arc::new(crate::MemoryFsProvider::with_current_dir(
            PathBuf::from("/private"),
        ));
        let selected = SelectedFsProvider::new(source, true, false).unwrap();
        assert_eq!(selected.current_dir_override(), None);
    }
}
