//! A cloud project run on this computer publishes its results through the
//! project mount's local cache. The mount opens no scoped stream for a local
//! run; it declares an in-process journal, commits in the cache directory and
//! queues the committed edits for upload. These tests hold that route to the
//! shape of the Desktop's cache-backed mount: an inner sandbox with captured
//! (server) IO that refuses coherent access, and a plain sandbox over the same
//! directory that owns capture, publication and receipt lookup.
#![cfg(not(target_arch = "wasm32"))]

use async_trait::async_trait;
use runmat_filesystem::{
    sandbox::{CapturedIo, SandboxFsProvider},
    workspace::{
        streaming::{WorkspaceTransferAccess, WorkspaceTransferScope},
        WorkspaceBudget, WorkspaceCaptureRequest, WorkspaceEdit, WorkspacePublicationId,
        WorkspacePublicationOutcome, WorkspacePublicationRequest, WorkspaceSnapshot,
    },
    workspace_access::{WorkspaceAccess, WorkspaceTransaction},
    DirEntry, FileHandle, FsMetadata, FsPathNamespace, FsProvider, OpenFlags,
};
use std::{
    collections::BTreeMap,
    io,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
};

/// The server side of the mount. A local run never reaches it.
struct ServerIo;

#[async_trait(?Send)]
impl CapturedIo for ServerIo {
    async fn read_version(&self, _: &Path, _: &str, _: u64, _: &str) -> io::Result<Vec<u8>> {
        Err(io::Error::other("a local run read the server"))
    }
    async fn publish_output(&self, _: &Path, _: &[u8], _: Option<&str>) -> io::Result<String> {
        Err(io::Error::other("a local run wrote the server"))
    }
    async fn remove_output(&self, _: &Path, _: &str) -> io::Result<()> {
        Err(io::Error::other("a local run removed on the server"))
    }
}

/// The window's selection of the cloud project. A failed publication must not
/// revoke it: the next project the window opens is checked against it.
#[derive(Default)]
struct Selection {
    revoked: AtomicBool,
}

impl Selection {
    fn checkpoint(&self) -> io::Result<()> {
        if self.revoked.load(Ordering::SeqCst) {
            Err(io::Error::new(
                io::ErrorKind::Interrupted,
                "cloud workspace selection expired",
            ))
        } else {
            Ok(())
        }
    }
}

struct CacheBackedCloudMount {
    inner: SandboxFsProvider,
    local: SandboxFsProvider,
    declares_journal: bool,
    uploads: Mutex<Vec<PathBuf>>,
}

impl CacheBackedCloudMount {
    fn new(root: &Path, declares_journal: bool) -> Self {
        Self {
            inner: SandboxFsProvider::new(root.to_path_buf())
                .unwrap()
                .with_captured_io(Arc::new(ServerIo)),
            local: SandboxFsProvider::new(root.to_path_buf()).unwrap(),
            declares_journal,
            uploads: Mutex::new(Vec::new()),
        }
    }
}

#[async_trait(?Send)]
impl FsProvider for CacheBackedCloudMount {
    fn open_workspace_transfer(
        &self,
        _scope: WorkspaceTransferScope,
        _writable: bool,
    ) -> io::Result<Option<WorkspaceTransferAccess<'_>>> {
        Ok(None)
    }
    fn supports_workspace_transactions(&self) -> bool {
        self.local.supports_workspace_transactions()
    }
    fn supports_local_async_workspace(&self) -> bool {
        self.declares_journal && self.local.supports_local_async_workspace()
    }
    fn workspace_access(
        &self,
        root: &Path,
        writable: bool,
        maximum_resident_bytes: u64,
    ) -> io::Result<Box<dyn WorkspaceAccess>> {
        self.inner
            .workspace_access(root, writable, maximum_resident_bytes)
    }
    async fn capture_workspace(
        &self,
        request: WorkspaceCaptureRequest,
    ) -> io::Result<WorkspaceSnapshot> {
        self.local.capture_workspace(request).await
    }
    async fn lookup_workspace_publication(
        &self,
        request: &WorkspacePublicationRequest,
    ) -> io::Result<Option<WorkspacePublicationOutcome>> {
        self.local.lookup_workspace_publication(request).await
    }
    async fn publish_workspace(
        &self,
        request: WorkspacePublicationRequest,
        budget: WorkspaceBudget,
    ) -> io::Result<WorkspacePublicationOutcome> {
        let root = request.root.clone();
        let edits = request.edits.clone();
        let outcome = self.local.publish_workspace(request, budget).await?;
        if matches!(outcome, WorkspacePublicationOutcome::Published { .. }) {
            let mut uploads = self.uploads.lock().unwrap();
            for edit in edits {
                if let WorkspaceEdit::Write { path, .. } = edit {
                    uploads.push(root.join(path));
                }
            }
        }
        Ok(outcome)
    }
    fn path_namespace(&self) -> FsPathNamespace {
        FsPathNamespace::VirtualRooted
    }
    fn current_dir_override(&self) -> Option<PathBuf> {
        Some(PathBuf::from("/"))
    }
    fn open(&self, path: &Path, flags: &OpenFlags) -> io::Result<Box<dyn FileHandle>> {
        self.local.open(path, flags)
    }
    async fn read(&self, path: &Path) -> io::Result<Vec<u8>> {
        self.local.read(path).await
    }
    async fn write(&self, path: &Path, data: &[u8]) -> io::Result<()> {
        self.local.write(path, data).await
    }
    async fn remove_file(&self, path: &Path) -> io::Result<()> {
        self.local.remove_file(path).await
    }
    async fn metadata(&self, path: &Path) -> io::Result<FsMetadata> {
        self.local.metadata(path).await
    }
    async fn symlink_metadata(&self, path: &Path) -> io::Result<FsMetadata> {
        self.local.symlink_metadata(path).await
    }
    async fn read_dir(&self, path: &Path) -> io::Result<Vec<DirEntry>> {
        self.local.read_dir(path).await
    }
    async fn canonicalize(&self, path: &Path) -> io::Result<PathBuf> {
        self.local.canonicalize(path).await
    }
    async fn create_dir(&self, path: &Path) -> io::Result<()> {
        self.local.create_dir(path).await
    }
    async fn create_dir_all(&self, path: &Path) -> io::Result<()> {
        self.local.create_dir_all(path).await
    }
    async fn remove_dir(&self, path: &Path) -> io::Result<()> {
        self.local.remove_dir(path).await
    }
    async fn remove_dir_all(&self, path: &Path) -> io::Result<()> {
        self.local.remove_dir_all(path).await
    }
    async fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        self.local.rename(from, to).await
    }
    async fn set_readonly(&self, path: &Path, readonly: bool) -> io::Result<()> {
        self.local.set_readonly(path, readonly).await
    }
}

const RESULTS: &str = "/.artifacts/fea";
const BUDGET: u64 = 1 << 20;

#[test]
fn a_local_run_of_a_cloud_project_publishes_through_the_cache_and_keeps_its_selection() {
    futures::executor::block_on(async {
        let cache = tempfile::tempdir().unwrap();
        let mount = Arc::new(CacheBackedCloudMount::new(cache.path(), true));
        let selection = Selection::default();
        // The result store asks for coherent access first; the server-backed sandbox refuses,
        // which sends the publication to a captured transaction.
        assert_eq!(
            mount
                .workspace_access(Path::new(RESULTS), true, BUDGET)
                .err()
                .unwrap()
                .kind(),
            io::ErrorKind::Unsupported
        );
        let transaction =
            WorkspaceTransaction::capture(mount.clone(), RESULTS.into(), true, BUDGET, &mut || {
                selection.checkpoint()
            })
            .await
            .expect("a cache-backed mount captures through its in-process journal");
        transaction
            .view()
            .workspace_access(Path::new(RESULTS), true, BUDGET)
            .unwrap()
            .atomic_create_new(Path::new("manifest.json"), b"{\"run\":1}", BUDGET)
            .unwrap();
        assert!(
            mount
                .read(Path::new("/.artifacts/fea/manifest.json"))
                .await
                .is_err(),
            "staged results stay private until the commit"
        );
        assert!(matches!(
            transaction
                .commit(&mut || selection.checkpoint())
                .await
                .unwrap(),
            Some(WorkspacePublicationOutcome::Published { .. })
        ));
        assert_eq!(
            mount
                .read(Path::new("/.artifacts/fea/manifest.json"))
                .await
                .unwrap(),
            b"{\"run\":1}"
        );
        assert_eq!(
            *mount.uploads.lock().unwrap(),
            vec![PathBuf::from("/.artifacts/fea/manifest.json")],
            "the committed edits queue for upload to the project"
        );
        // The selection is still valid, and the results read back through the same route.
        selection.checkpoint().unwrap();
        let view =
            WorkspaceTransaction::capture_read_view_blocking(mount.clone(), RESULTS.into(), BUDGET)
                .unwrap();
        assert_eq!(
            view.read(Path::new("/.artifacts/fea/manifest.json"))
                .await
                .unwrap(),
            b"{\"run\":1}"
        );
    });
}

#[test]
fn a_mount_with_neither_route_refuses_before_any_effect_and_keeps_its_selection() {
    futures::executor::block_on(async {
        let cache = tempfile::tempdir().unwrap();
        let mount = Arc::new(CacheBackedCloudMount::new(cache.path(), false));
        let selection = Selection::default();
        let error =
            WorkspaceTransaction::capture(mount.clone(), RESULTS.into(), true, BUDGET, &mut || {
                selection.checkpoint()
            })
            .await
            .err()
            .expect("a mount without a stream or a journal cannot publish");
        assert_eq!(error.kind(), io::ErrorKind::Unsupported);
        let message = error.to_string();
        assert!(message.contains("no scoped workspace streaming authority"));
        assert!(message.contains("no in-process workspace journal"));
        assert!(mount.uploads.lock().unwrap().is_empty());
        assert!(!cache.path().join(".artifacts").exists());
        selection.checkpoint().unwrap();
    });
}

/// The sandbox captures and publishes a scope inside its root, and refuses a scope that
/// leaves the root, enters the publication journal or crosses a symbolic link.
#[test]
fn the_local_sandbox_scopes_capture_inside_its_root_and_refuses_anything_outside() {
    futures::executor::block_on(async {
        let cache = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let sandbox = SandboxFsProvider::new(cache.path().to_path_buf()).unwrap();
        let capture = |root: &str| WorkspaceCaptureRequest {
            root: root.into(),
            excluded_subtrees: Vec::new(),
            max_files: 16,
            max_bytes: BUDGET,
        };
        assert_eq!(
            sandbox
                .capture_workspace(capture(RESULTS))
                .await
                .unwrap_err()
                .kind(),
            io::ErrorKind::NotFound,
            "an absent scope is reported, not created"
        );
        assert!(!cache.path().join(".artifacts").exists());
        sandbox.create_dir_all(Path::new(RESULTS)).await.unwrap();
        let snapshot = sandbox.capture_workspace(capture(RESULTS)).await.unwrap();
        assert_eq!(snapshot.root, Path::new(RESULTS));
        assert!(snapshot.files.is_empty() && snapshot.excluded_subtrees.is_empty());
        for refused in [
            "/../outside",
            "/.artifacts/workspace-publications",
            "/.artifacts/workspace-publications/lock",
            "/link",
        ] {
            if refused == "/link" {
                #[cfg(unix)]
                std::os::unix::fs::symlink(outside.path(), cache.path().join("link")).unwrap();
                #[cfg(not(unix))]
                continue;
            }
            let error = sandbox
                .capture_workspace(capture(refused))
                .await
                .unwrap_err();
            assert_eq!(
                error.kind(),
                io::ErrorKind::PermissionDenied,
                "{refused}: {error}"
            );
        }
        assert_eq!(std::fs::read_dir(outside.path()).unwrap().count(), 0);
    });
}

/// The Desktop's result store is scoped at `/.artifacts`, the directory that
/// holds the mount's publication journal.
const ARTIFACTS: &str = "/.artifacts";
const MOUNT_JOURNAL: &str = ".artifacts/workspace-publications";

/// Every file under the mount's journal with its bytes.
fn journal_files(mount: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    let journal = mount.join(MOUNT_JOURNAL);
    let mut files = BTreeMap::new();
    let mut pending = vec![journal.clone()];
    while let Some(directory) = pending.pop() {
        for entry in std::fs::read_dir(&directory).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                pending.push(path);
            } else {
                let bytes = std::fs::read(&path).unwrap();
                files.insert(path.strip_prefix(&journal).unwrap().to_path_buf(), bytes);
            }
        }
    }
    files
}

/// Give the mount's journal a committed record, as an earlier publication
/// at the mount root leaves one.
async fn mount_journal_with_a_record(sandbox: &SandboxFsProvider) {
    let snapshot = sandbox
        .capture_workspace(WorkspaceCaptureRequest {
            root: "/".into(),
            excluded_subtrees: Vec::new(),
            max_files: 64,
            max_bytes: BUDGET,
        })
        .await
        .unwrap();
    assert!(matches!(
        sandbox
            .publish_workspace(
                WorkspacePublicationRequest {
                    id: WorkspacePublicationId::new(),
                    root: "/".into(),
                    excluded_subtrees: snapshot.excluded_subtrees,
                    expected_revision: snapshot.revision,
                    edits: vec![WorkspaceEdit::Write {
                        path: "model.fea".into(),
                        bytes: b"study".to_vec(),
                    }],
                },
                WorkspaceBudget::admitted(BUDGET, 0).unwrap(),
            )
            .await
            .unwrap(),
        WorkspacePublicationOutcome::Published { .. }
    ));
}

/// A local run of a cloud project publishes its study results into a store
/// scoped at `/.artifacts`. The scope contains the mount's journal: the
/// publication succeeds and leaves that journal byte for byte as it was.
#[test]
fn a_local_run_of_a_cloud_project_publishes_into_a_store_scoped_at_the_journal_parent() {
    futures::executor::block_on(async {
        let cache = tempfile::tempdir().unwrap();
        let mount = Arc::new(CacheBackedCloudMount::new(cache.path(), true));
        mount_journal_with_a_record(&mount.local).await;
        mount
            .write(Path::new("/.artifacts/runs/earlier.json"), b"{\"run\":0}")
            .await
            .unwrap();
        let journal = journal_files(cache.path());
        assert!(
            journal.len() > 1,
            "the mount journal holds a record: {journal:?}"
        );
        let selection = Selection::default();
        let transaction = WorkspaceTransaction::capture(
            mount.clone(),
            ARTIFACTS.into(),
            true,
            BUDGET,
            &mut || selection.checkpoint(),
        )
        .await
        .expect("a store scoped at the journal parent captures");
        let results = transaction
            .view()
            .workspace_access(Path::new(ARTIFACTS), true, BUDGET)
            .unwrap();
        results.create_dir_all(Path::new("runs")).unwrap();
        results
            .atomic_create_new(Path::new("runs/study.json"), b"{\"run\":1}", BUDGET)
            .unwrap();
        results.remove_file(Path::new("runs/earlier.json")).unwrap();
        drop(results);
        assert!(matches!(
            transaction
                .commit(&mut || selection.checkpoint())
                .await
                .unwrap(),
            Some(WorkspacePublicationOutcome::Published { .. })
        ));
        assert_eq!(
            mount
                .read(Path::new("/.artifacts/runs/study.json"))
                .await
                .unwrap(),
            b"{\"run\":1}"
        );
        assert!(!cache.path().join(".artifacts/runs/earlier.json").exists());
        assert_eq!(journal_files(cache.path()), journal);
        assert!(
            mount
                .uploads
                .lock()
                .unwrap()
                .iter()
                .all(|path| !path.starts_with("/.artifacts/workspace-publications")),
            "the mount journal never queues for upload"
        );
        selection.checkpoint().unwrap();
    });
}

/// Capture and publication of `/.artifacts` leave the mount's journal out:
/// it is not captured, a removal never reaches it, and an edit inside it is
/// refused before any effect.
#[test]
fn a_scope_holding_the_mount_journal_never_captures_or_publishes_it() {
    futures::executor::block_on(async {
        let cache = tempfile::tempdir().unwrap();
        let sandbox = SandboxFsProvider::new(cache.path().to_path_buf()).unwrap();
        mount_journal_with_a_record(&sandbox).await;
        sandbox
            .write(Path::new("/.artifacts/old.json"), b"old")
            .await
            .unwrap();
        // Ancestors of the journal stay usable.
        sandbox
            .create_dir_all(Path::new("/.artifacts"))
            .await
            .unwrap();
        sandbox.create_dir_all(Path::new("/")).await.unwrap();
        let journal = journal_files(cache.path());
        let request = WorkspaceCaptureRequest {
            root: ARTIFACTS.into(),
            excluded_subtrees: Vec::new(),
            max_files: 64,
            max_bytes: BUDGET,
        };
        let snapshot = sandbox.capture_workspace(request.clone()).await.unwrap();
        assert_eq!(snapshot.root, Path::new(ARTIFACTS));
        assert_eq!(
            snapshot
                .files
                .iter()
                .map(|file| file.path.clone())
                .collect::<Vec<_>>(),
            vec![PathBuf::from("old.json")],
            "the mount journal is not captured"
        );
        assert!(snapshot.excluded_subtrees.is_empty());
        assert_eq!(journal_files(cache.path()), journal);
        let budget = || WorkspaceBudget::admitted(BUDGET, 0).unwrap();
        for edit in [
            WorkspaceEdit::Remove {
                path: "workspace-publications/lock".into(),
            },
            WorkspaceEdit::Write {
                path: "workspace-publications/pending.json".into(),
                bytes: b"forged".to_vec(),
            },
            WorkspaceEdit::Rename {
                from: "old.json".into(),
                to: "workspace-publications/old.json".into(),
            },
        ] {
            let error = sandbox
                .publish_workspace(
                    WorkspacePublicationRequest {
                        id: WorkspacePublicationId::new(),
                        root: ARTIFACTS.into(),
                        excluded_subtrees: snapshot.excluded_subtrees.clone(),
                        expected_revision: snapshot.revision,
                        edits: vec![edit.clone()],
                    },
                    budget(),
                )
                .await
                .unwrap_err();
            assert_eq!(error.kind(), io::ErrorKind::PermissionDenied, "{edit:?}");
            assert_eq!(journal_files(cache.path()), journal, "{edit:?}");
        }
        let publication = WorkspacePublicationRequest {
            id: WorkspacePublicationId::new(),
            root: ARTIFACTS.into(),
            excluded_subtrees: snapshot.excluded_subtrees.clone(),
            expected_revision: snapshot.revision,
            edits: vec![
                WorkspaceEdit::Remove {
                    path: "old.json".into(),
                },
                WorkspaceEdit::Write {
                    path: "runs/study.json".into(),
                    bytes: b"new".to_vec(),
                },
            ],
        };
        assert!(matches!(
            sandbox
                .publish_workspace(publication.clone(), budget())
                .await
                .unwrap(),
            WorkspacePublicationOutcome::Published { .. }
        ));
        assert!(!cache.path().join(".artifacts/old.json").exists());
        assert_eq!(
            std::fs::read(cache.path().join(".artifacts/runs/study.json")).unwrap(),
            b"new"
        );
        assert_eq!(journal_files(cache.path()), journal);
        assert!(matches!(
            sandbox
                .lookup_workspace_publication(&publication)
                .await
                .unwrap(),
            Some(WorkspacePublicationOutcome::Published { .. })
        ));
        let after = sandbox.capture_workspace(request).await.unwrap();
        assert_eq!(
            after
                .files
                .iter()
                .map(|file| file.path.clone())
                .collect::<Vec<_>>(),
            vec![PathBuf::from("runs/study.json")]
        );
        // Removing or renaming a journal ancestor stays refused.
        for refused in [
            sandbox.remove_dir_all(Path::new("/.artifacts")).await,
            sandbox
                .rename(Path::new("/.artifacts"), Path::new("/moved"))
                .await,
            sandbox
                .rename(Path::new("/.artifacts/runs"), Path::new("/.artifacts"))
                .await,
        ] {
            assert_eq!(refused.unwrap_err().kind(), io::ErrorKind::PermissionDenied);
        }
        assert_eq!(journal_files(cache.path()), journal);
    });
}
