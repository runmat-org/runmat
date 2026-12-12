use runmat_filesystem::{
    workspace::{
        WorkspaceCaptureRequest, WorkspacePublicationOutcome, WorkspacePublicationRequest,
        WorkspaceSnapshot,
    },
    workspace_access::{LocalWorkspaceAuthority, WorkspaceTransaction},
    FsProvider, MemoryFsProvider, SelectedFsProvider,
};
use std::{
    io,
    path::Path,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
};

#[test]
fn asynchronous_transaction_keeps_private_changes_invisible_and_reopens_results() {
    futures::executor::block_on(async {
        let provider = Arc::new(MemoryFsProvider::new());
        provider
            .create_dir_all(Path::new("/results"))
            .await
            .unwrap();
        provider
            .write(Path::new("/results/old"), b"old")
            .await
            .unwrap();
        let transaction = WorkspaceTransaction::capture(
            provider.clone(),
            "/results".into(),
            true,
            4096,
            &mut || Ok(()),
        )
        .await
        .unwrap();
        let scope = transaction
            .view()
            .workspace_access(Path::new("/results"), true, 4096)
            .unwrap();
        scope
            .atomic_create_new(Path::new("new"), b"complete", 4096)
            .unwrap();
        scope.remove_file(Path::new("old")).unwrap();
        assert!(provider.read(Path::new("/results/new")).await.is_err());
        assert_eq!(
            provider.read(Path::new("/results/old")).await.unwrap(),
            b"old"
        );
        assert!(matches!(
            transaction.commit(&mut || Ok(())).await.unwrap(),
            Some(WorkspacePublicationOutcome::Published { .. })
        ));
        let read_only = Arc::new(SelectedFsProvider::new(provider, true, false).unwrap());
        let refused = WorkspaceTransaction::capture(
            read_only.clone(),
            "/results".into(),
            true,
            4096,
            &mut || Ok(()),
        )
        .await
        .err()
        .expect("selection must not grant local publication");
        assert_eq!(refused.kind(), io::ErrorKind::PermissionDenied);
        let reopened = WorkspaceTransaction::capture(
            read_only,
            "/results".into(),
            false,
            4096,
            &mut || Ok(()),
        )
        .await
        .unwrap();
        let scope = reopened
            .view()
            .workspace_access(Path::new("/results"), false, 4096)
            .unwrap();
        assert_eq!(scope.read(Path::new("new"), 4096).unwrap(), b"complete");
        assert!(scope.metadata(Path::new("old")).is_err());
        assert!(scope.read(Path::new("../outside"), 4096).is_err());
        assert!(scope
            .atomic_create_new(Path::new("denied"), b"x", 4096)
            .is_err());
        assert!(scope.read(Path::new("new"), 1).is_err());
    });
}

#[test]
fn concurrent_changes_conflict_without_exposing_any_staged_file() {
    futures::executor::block_on(async {
        let provider = Arc::new(MemoryFsProvider::new());
        let transaction = WorkspaceTransaction::capture(
            provider.clone(),
            "/results".into(),
            true,
            4096,
            &mut || Ok(()),
        )
        .await
        .unwrap();
        transaction
            .view()
            .workspace_access(Path::new("/results"), true, 4096)
            .unwrap()
            .atomic_create_new(Path::new("private"), b"never visible", 4096)
            .unwrap();
        provider
            .write(Path::new("/results/concurrent"), b"other writer")
            .await
            .unwrap();
        assert!(matches!(
            transaction.commit(&mut || Ok(())).await.unwrap(),
            Some(WorkspacePublicationOutcome::Conflict { .. })
        ));
        assert!(provider.read(Path::new("/results/private")).await.is_err());
        assert_eq!(
            provider
                .read(Path::new("/results/concurrent"))
                .await
                .unwrap(),
            b"other writer"
        );
    });
}

#[test]
fn dropping_an_operation_aborts_and_capture_is_bounded() {
    futures::executor::block_on(async {
        let provider = Arc::new(MemoryFsProvider::new());
        let transaction = WorkspaceTransaction::capture(
            provider.clone(),
            "/results".into(),
            true,
            4096,
            &mut || Ok(()),
        )
        .await
        .unwrap();
        transaction
            .view()
            .workspace_access(Path::new("/results"), true, 4096)
            .unwrap()
            .atomic_create_new(Path::new("private"), b"discard", 4096)
            .unwrap();
        drop(transaction);
        assert!(provider.read(Path::new("/results/private")).await.is_err());
        assert!(provider.metadata(Path::new("/results")).await.is_err());
        let cancelled = WorkspaceTransaction::capture(
            provider.clone(),
            "/results".into(),
            true,
            4096,
            &mut || Ok(()),
        )
        .await
        .unwrap();
        cancelled
            .view()
            .workspace_access(Path::new("/results"), true, 4096)
            .unwrap()
            .atomic_create_new(Path::new("private"), b"discard", 4096)
            .unwrap();
        let error = cancelled
            .commit(&mut || Err(io::Error::from(io::ErrorKind::Interrupted)))
            .await
            .unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::Interrupted);
        assert!(provider.metadata(Path::new("/results")).await.is_err());
        provider
            .write(Path::new("/results/large"), &[0; 32])
            .await
            .unwrap();
        assert!(
            WorkspaceTransaction::capture(provider, "/results".into(), false, 16, &mut || Ok(()))
                .await
                .is_err()
        );
    });
}

// Simulate a caller losing the result after the in-process authority commits.
struct LostAcknowledgement {
    base: MemoryFsProvider,
    local: bool,
    /// Declares an in-process journal reached through the asynchronous
    /// capture, publish and lookup callbacks, as a browser workspace does.
    local_async: bool,
    publications: AtomicUsize,
    lookups: AtomicUsize,
    legacy_captures: AtomicUsize,
}

impl LostAcknowledgement {
    fn new(local: bool) -> Self {
        Self {
            base: MemoryFsProvider::new(),
            local,
            local_async: false,
            publications: AtomicUsize::new(0),
            lookups: AtomicUsize::new(0),
            legacy_captures: AtomicUsize::new(0),
        }
    }
}

impl LocalWorkspaceAuthority for LostAcknowledgement {
    fn capture_local(&self, request: WorkspaceCaptureRequest) -> io::Result<WorkspaceSnapshot> {
        self.base
            .local_workspace_authority()
            .unwrap()
            .capture_local(request)
    }

    fn publish_local(
        &self,
        request: WorkspacePublicationRequest,
        budget: runmat_filesystem::workspace::WorkspaceBudget,
    ) -> io::Result<WorkspacePublicationOutcome> {
        self.publications.fetch_add(1, Ordering::SeqCst);
        self.base
            .local_workspace_authority()
            .unwrap()
            .publish_local(request, budget)?;
        Err(io::Error::other("acknowledgement lost"))
    }

    fn lookup_local(
        &self,
        request: &WorkspacePublicationRequest,
    ) -> io::Result<Option<WorkspacePublicationOutcome>> {
        self.lookups.fetch_add(1, Ordering::SeqCst);
        self.base
            .local_workspace_authority()
            .unwrap()
            .lookup_local(request)
    }
}
#[async_trait::async_trait(?Send)]
impl FsProvider for LostAcknowledgement {
    fn local_workspace_authority(&self) -> Option<&dyn LocalWorkspaceAuthority> {
        if self.local {
            Some(self)
        } else {
            None
        }
    }
    fn supports_workspace_transactions(&self) -> bool {
        true
    }
    fn supports_local_async_workspace(&self) -> bool {
        self.local_async
    }
    fn path_namespace(&self) -> runmat_filesystem::FsPathNamespace {
        runmat_filesystem::FsPathNamespace::VirtualRooted
    }
    fn open(
        &self,
        path: &Path,
        flags: &runmat_filesystem::OpenFlags,
    ) -> std::io::Result<Box<dyn runmat_filesystem::FileHandle>> {
        self.base.open(path, flags)
    }
    async fn capture_workspace(
        &self,
        request: runmat_filesystem::workspace::WorkspaceCaptureRequest,
    ) -> std::io::Result<runmat_filesystem::workspace::WorkspaceSnapshot> {
        self.legacy_captures.fetch_add(1, Ordering::SeqCst);
        self.base.capture_workspace(request).await
    }
    async fn publish_workspace(
        &self,
        request: runmat_filesystem::workspace::WorkspacePublicationRequest,
        budget: runmat_filesystem::workspace::WorkspaceBudget,
    ) -> std::io::Result<WorkspacePublicationOutcome> {
        self.publications.fetch_add(1, Ordering::SeqCst);
        self.base.publish_workspace(request, budget).await?;
        Err(std::io::Error::other("acknowledgement lost"))
    }
    async fn lookup_workspace_publication(
        &self,
        request: &runmat_filesystem::workspace::WorkspacePublicationRequest,
    ) -> std::io::Result<Option<WorkspacePublicationOutcome>> {
        self.lookups.fetch_add(1, Ordering::SeqCst);
        self.base.lookup_workspace_publication(request).await
    }
    async fn read(&self, path: &Path) -> std::io::Result<Vec<u8>> {
        self.base.read(path).await
    }
    async fn write(&self, path: &Path, data: &[u8]) -> std::io::Result<()> {
        self.base.write(path, data).await
    }
    async fn remove_file(&self, path: &Path) -> std::io::Result<()> {
        self.base.remove_file(path).await
    }
    async fn metadata(&self, path: &Path) -> std::io::Result<runmat_filesystem::FsMetadata> {
        self.base.metadata(path).await
    }
    async fn symlink_metadata(
        &self,
        path: &Path,
    ) -> std::io::Result<runmat_filesystem::FsMetadata> {
        self.base.symlink_metadata(path).await
    }
    async fn read_dir(&self, path: &Path) -> std::io::Result<Vec<runmat_filesystem::DirEntry>> {
        self.base.read_dir(path).await
    }
    async fn canonicalize(&self, path: &Path) -> std::io::Result<std::path::PathBuf> {
        self.base.canonicalize(path).await
    }
    async fn create_dir(&self, path: &Path) -> std::io::Result<()> {
        self.base.create_dir(path).await
    }
    async fn create_dir_all(&self, path: &Path) -> std::io::Result<()> {
        self.base.create_dir_all(path).await
    }
    async fn remove_dir(&self, path: &Path) -> std::io::Result<()> {
        self.base.remove_dir(path).await
    }
    async fn remove_dir_all(&self, path: &Path) -> std::io::Result<()> {
        self.base.remove_dir_all(path).await
    }
    async fn rename(&self, from: &Path, to: &Path) -> std::io::Result<()> {
        self.base.rename(from, to).await
    }
    async fn set_readonly(&self, path: &Path, readonly: bool) -> std::io::Result<()> {
        self.base.set_readonly(path, readonly).await
    }
}
#[test]
fn lost_acknowledgement_recovers_the_original_receipt_without_replaying_edits() {
    futures::executor::block_on(async {
        let provider = Arc::new(LostAcknowledgement::new(true));
        let transaction = WorkspaceTransaction::capture(
            provider.clone(),
            "/results".into(),
            true,
            4096,
            &mut || Ok(()),
        )
        .await
        .unwrap();
        transaction
            .view()
            .workspace_access(Path::new("/results"), true, 4096)
            .unwrap()
            .atomic_create_new(Path::new("saved"), b"once", 4096)
            .unwrap();
        assert!(matches!(
            transaction.commit(&mut || Ok(())).await.unwrap(),
            Some(WorkspacePublicationOutcome::Published { .. })
        ));
        assert_eq!(
            provider.read(Path::new("/results/saved")).await.unwrap(),
            b"once"
        );
        assert_eq!(provider.publications.load(Ordering::SeqCst), 1);
        assert_eq!(provider.lookups.load(Ordering::SeqCst), 1);
        assert_eq!(provider.legacy_captures.load(Ordering::SeqCst), 0);
    });
}

#[test]
fn legacy_transaction_methods_cannot_substitute_for_scoped_authority() {
    futures::executor::block_on(async {
        let provider = Arc::new(LostAcknowledgement::new(false));
        provider
            .create_dir_all(Path::new("/results"))
            .await
            .unwrap();
        let error = WorkspaceTransaction::capture(
            provider.clone(),
            "/results".into(),
            true,
            4096,
            &mut || Ok(()),
        )
        .await
        .err()
        .expect("a provider needs an explicit local or mapped streaming authority");
        assert_eq!(error.kind(), io::ErrorKind::Unsupported);
        assert_eq!(provider.legacy_captures.load(Ordering::SeqCst), 0);
    });
}

#[test]
fn asynchronous_local_journal_publishes_atomically_and_recovers_a_lost_acknowledgement() {
    futures::executor::block_on(async {
        let provider = Arc::new(LostAcknowledgement {
            local_async: true,
            ..LostAcknowledgement::new(false)
        });
        // The result root does not exist yet; a writable capture creates it empty.
        let transaction = WorkspaceTransaction::capture(
            provider.clone(),
            "/results".into(),
            true,
            4096,
            &mut || Ok(()),
        )
        .await
        .expect("a declared in-process journal captures through its callbacks");
        assert!(provider.legacy_captures.load(Ordering::SeqCst) >= 1);
        transaction
            .view()
            .workspace_access(Path::new("/results"), true, 4096)
            .unwrap()
            .atomic_create_new(Path::new("saved"), b"once", 4096)
            .unwrap();
        assert!(
            provider.read(Path::new("/results/saved")).await.is_err(),
            "staged results stay private until the commit"
        );
        assert!(matches!(
            transaction.commit(&mut || Ok(())).await.unwrap(),
            Some(WorkspacePublicationOutcome::Published { .. })
        ));
        assert_eq!(
            provider.read(Path::new("/results/saved")).await.unwrap(),
            b"once"
        );
        assert_eq!(provider.publications.load(Ordering::SeqCst), 1);
        assert_eq!(provider.lookups.load(Ordering::SeqCst), 1);
    });
}

#[test]
fn asynchronous_local_journal_commits_nothing_after_a_concurrent_change() {
    futures::executor::block_on(async {
        let provider = Arc::new(LostAcknowledgement {
            local_async: true,
            ..LostAcknowledgement::new(false)
        });
        provider
            .create_dir_all(Path::new("/results"))
            .await
            .unwrap();
        let transaction = WorkspaceTransaction::capture(
            provider.clone(),
            "/results".into(),
            true,
            4096,
            &mut || Ok(()),
        )
        .await
        .unwrap();
        transaction
            .view()
            .workspace_access(Path::new("/results"), true, 4096)
            .unwrap()
            .atomic_create_new(Path::new("saved"), b"stale", 4096)
            .unwrap();
        provider
            .write(Path::new("/results/other"), b"other writer")
            .await
            .unwrap();
        let outcome = transaction.commit(&mut || Ok(())).await;
        assert!(
            matches!(
                outcome,
                Ok(Some(WorkspacePublicationOutcome::Conflict { .. })) | Err(_)
            ),
            "{outcome:?}"
        );
        assert!(provider.read(Path::new("/results/saved")).await.is_err());
    });
}
