#![cfg(not(target_arch = "wasm32"))]
//! A checked study stays available to the Model view preview while the session
//! serves the same workspace and project revision, whichever provider object or
//! captured scope serves it. A different workspace or revision reports stale.
use async_trait::async_trait;
use runmat_core::{FeaWorkspaceCapture, FeaWorkspaceCheckRequest, RunMatSession};
use runmat_filesystem::{
    CapturedReadScope, DirEntry, FileHandle, FsMetadata, FsProvider, MemoryFsProvider, OpenFlags,
    WorkspaceToken,
};
use runmat_runtime::analysis::{FeaQueryError, FeaWorkspaceFile, LogicalSourcePath, SourceDigest};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;

fn path(value: &str) -> LogicalSourcePath {
    LogicalSourcePath::new(value).unwrap()
}

fn check_request() -> FeaWorkspaceCheckRequest {
    FeaWorkspaceCheckRequest {
        snapshot: FeaWorkspaceCapture {
            files: vec![FeaWorkspaceFile {
                path: path("main.fea"),
                version: "working:1".into(),
                bytes: b"model assembly {}\n".to_vec(),
            }],
        },
        dependencies: vec![],
        edits: vec![],
    }
}

fn check(session: &mut RunMatSession) -> SourceDigest {
    futures::executor::block_on(session.check_fea_workspace(check_request()))
        .unwrap()
        .roots
        .remove(0)
        .revision
}

fn stale() -> String {
    FeaQueryError::StaleRevision.to_string()
}

/// A provider object over a shared workspace, like the browser's provider
/// installed again over the same files or a package-mount view of them.
struct WorkspaceView(Arc<MemoryFsProvider>, WorkspaceToken);

#[async_trait(?Send)]
impl FsProvider for WorkspaceView {
    fn workspace_token(&self) -> Option<WorkspaceToken> {
        Some(self.1)
    }
    fn path_namespace(&self) -> runmat_filesystem::FsPathNamespace {
        self.0.path_namespace()
    }
    fn current_dir_override(&self) -> Option<PathBuf> {
        self.0.current_dir_override()
    }
    fn open(&self, path: &Path, flags: &OpenFlags) -> io::Result<Box<dyn FileHandle>> {
        self.0.open(path, flags)
    }
    async fn read(&self, path: &Path) -> io::Result<Vec<u8>> {
        self.0.read(path).await
    }
    async fn write(&self, path: &Path, data: &[u8]) -> io::Result<()> {
        self.0.write(path, data).await
    }
    async fn remove_file(&self, path: &Path) -> io::Result<()> {
        self.0.remove_file(path).await
    }
    async fn metadata(&self, path: &Path) -> io::Result<FsMetadata> {
        self.0.metadata(path).await
    }
    async fn symlink_metadata(&self, path: &Path) -> io::Result<FsMetadata> {
        self.0.symlink_metadata(path).await
    }
    async fn read_dir(&self, path: &Path) -> io::Result<Vec<DirEntry>> {
        self.0.read_dir(path).await
    }
    async fn canonicalize(&self, path: &Path) -> io::Result<PathBuf> {
        self.0.canonicalize(path).await
    }
    async fn create_dir(&self, path: &Path) -> io::Result<()> {
        self.0.create_dir(path).await
    }
    async fn create_dir_all(&self, path: &Path) -> io::Result<()> {
        self.0.create_dir_all(path).await
    }
    async fn remove_dir(&self, path: &Path) -> io::Result<()> {
        self.0.remove_dir(path).await
    }
    async fn remove_dir_all(&self, path: &Path) -> io::Result<()> {
        self.0.remove_dir_all(path).await
    }
    async fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        self.0.rename(from, to).await
    }
    async fn set_readonly(&self, path: &Path, readonly: bool) -> io::Result<()> {
        self.0.set_readonly(path, readonly).await
    }
}

/// The scope each `previewFeaStudyGeometry` call enters: the original provider
/// captured with the working directory.
fn simulation_scope() -> runmat_filesystem::CapturedExecutionScope {
    CapturedReadScope::capture(&[Path::new("main.fea"), Path::new(".")], None)
        .unwrap()
        .0
        .execution()
        .unwrap()
}

#[test]
fn study_checked_in_one_captured_scope_previews_in_another() {
    let _lock = runmat_filesystem::provider_override_lock();
    let provider = Arc::new(MemoryFsProvider::with_current_dir("/"));
    runmat_filesystem::with_provider_override(provider, || {
        let mut session = RunMatSession::with_options(false, false).unwrap();
        let revision = futures::executor::block_on(
            simulation_scope().run(async { session.check_fea_workspace(check_request()).await }),
        )
        .unwrap()
        .unwrap()
        .roots
        .remove(0)
        .revision;
        let preview = futures::executor::block_on(
            simulation_scope().run(async { session.checked_fea_source(revision).map(|_| ()) }),
        )
        .unwrap();
        assert_eq!(preview, Ok(()));
        // A check made outside any captured scope previews inside one, too.
        let ambient = check(&mut session);
        let preview = futures::executor::block_on(
            simulation_scope().run(async { session.checked_fea_source(ambient).map(|_| ()) }),
        )
        .unwrap();
        assert_eq!(preview, Ok(()));
    });
}

#[test]
fn provider_installed_again_over_the_same_workspace_keeps_the_checked_study() {
    let _lock = runmat_filesystem::provider_override_lock();
    let files = Arc::new(MemoryFsProvider::with_current_dir("/"));
    let workspace = WorkspaceToken::unique();
    let view = |token: WorkspaceToken| {
        Arc::new(WorkspaceView(files.clone(), token)) as Arc<dyn FsProvider>
    };
    let mut session = RunMatSession::with_options(false, false).unwrap();
    let revision =
        runmat_filesystem::with_provider_override(view(workspace), || check(&mut session));
    runmat_filesystem::with_provider_override(view(workspace), || {
        let preview = futures::executor::block_on(
            simulation_scope().run(async { session.checked_fea_source(revision).map(|_| ()) }),
        )
        .unwrap();
        assert_eq!(preview, Ok(()));
    });
    // Another workspace over the very same files is still another workspace.
    runmat_filesystem::with_provider_override(view(WorkspaceToken::unique()), || {
        assert_eq!(session.checked_fea_source(revision).err(), Some(stale()));
    });
    runmat_filesystem::with_provider_override(files.clone(), || {
        assert_eq!(session.checked_fea_source(revision).err(), Some(stale()));
    });
    runmat_filesystem::with_provider_override(view(workspace), || {
        assert!(session.checked_fea_source(revision).is_ok());
    });
}

const MANIFEST: &str =
    "[package]\nname = \"preview-scope\"\nversion = \"1.0.0\"\n\n[sources]\nroots = [\"src\"]\n";

/// A check inside a project captures the project's manifest with the sources.
fn check_in_project(session: &mut RunMatSession) -> SourceDigest {
    let mut request = check_request();
    request.snapshot.files.push(FeaWorkspaceFile {
        path: path("runmat.toml"),
        version: "working:1".into(),
        bytes: MANIFEST.as_bytes().to_vec(),
    });
    futures::executor::block_on(session.check_fea_workspace(request))
        .unwrap()
        .roots
        .remove(0)
        .revision
}

fn frozen_project(root: &Path, functions: &[&str]) -> runmat_package::FrozenProjectHandoff {
    std::fs::create_dir_all(root.join("src")).unwrap();
    std::fs::write(root.join("runmat.toml"), MANIFEST).unwrap();
    for name in functions {
        std::fs::write(
            root.join("src").join(format!("{name}.m")),
            format!("function value = {name}(input)\nvalue = input;\nend\n"),
        )
        .unwrap();
    }
    runmat_package::FrozenProjectHandoff::new(
        runmat_package::build_frozen_project(
            &root.join("runmat.toml"),
            std::collections::BTreeSet::new(),
        )
        .unwrap(),
    )
}

#[test]
fn project_resolved_again_keeps_the_checked_study_and_other_revisions_report_stale() {
    let _lock = runmat_filesystem::provider_override_lock();
    let first = tempfile::tempdir().unwrap();
    let second = tempfile::tempdir().unwrap();
    let project = frozen_project(first.path(), &["scale"]);
    let other = frozen_project(second.path(), &["scale", "offset"]);
    assert_ne!(project.revision(), other.revision());
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let files = Arc::new(MemoryFsProvider::with_current_dir("/"));
    let workspace = WorkspaceToken::unique();
    let view = || Arc::new(WorkspaceView(files.clone(), workspace)) as Arc<dyn FsProvider>;
    let mut session = RunMatSession::with_options(false, false).unwrap();
    runtime
        .block_on(session.install_project_handoff(project.clone()))
        .unwrap();
    let revision =
        runmat_filesystem::with_provider_override(view(), || check_in_project(&mut session));

    // The browser resolves the project again before planning a run: it clears
    // the project, installs a new provider object and installs the same revision.
    runtime.block_on(session.clear_project_handoff()).unwrap();
    runmat_filesystem::with_provider_override(view(), || {
        assert_eq!(session.checked_fea_source(revision).err(), Some(stale()));
    });
    runtime
        .block_on(session.install_project_handoff(project.clone()))
        .unwrap();
    runmat_filesystem::with_provider_override(view(), || {
        let preview = futures::executor::block_on(
            simulation_scope().run(async { session.checked_fea_source(revision).map(|_| ()) }),
        )
        .unwrap();
        assert_eq!(preview, Ok(()));
    });

    // A different project revision never reaches the product.
    runtime
        .block_on(session.install_project_handoff(other))
        .unwrap();
    runmat_filesystem::with_provider_override(view(), || {
        assert_eq!(session.checked_fea_source(revision).err(), Some(stale()));
    });
}

#[test]
fn clearing_a_session_without_a_project_retires_its_checked_studies() {
    let _lock = runmat_filesystem::provider_override_lock();
    let provider = Arc::new(MemoryFsProvider::with_current_dir("/"));
    runmat_filesystem::with_provider_override(provider, || {
        let mut session = RunMatSession::with_options(false, false).unwrap();
        let revision = check(&mut session);
        assert!(session.checked_fea_source(revision).is_ok());
        futures::executor::block_on(session.clear_project_handoff()).unwrap();
        assert_eq!(session.checked_fea_source(revision).err(), Some(stale()));
    });
}
