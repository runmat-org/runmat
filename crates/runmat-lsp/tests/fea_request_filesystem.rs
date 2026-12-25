//! A study is checked through the filesystem its request sees. The test replaces the filesystem of
//! the whole process, so it has a program of its own: no other test may open a project meanwhile.
#![cfg(feature = "native")]

use std::path::Path;
use std::sync::Arc;

use runmat_filesystem::{FsProvider, MemoryFsProvider, NativeFsProvider};
use tower_lsp::lsp_types::{
    DidOpenTextDocumentParams, InitializeParams, TextDocumentItem, Url, WorkspaceSymbolParams,
};
use tower_lsp::LanguageServer;

const STEEL: &str = "material steel = {\n    mass_density = 7850 kg/m^3\n    elastic = {\n        youngs_modulus = 200 GPa\n        poisson_ratio = 0.3\n    }\n}\n";

/// Whether `project/simulation/study.fea` read its import `../materials.module`, checked while
/// `process` is the process-wide provider and, when given, `pinned` is the provider pinned to the
/// thread that polls the server.
fn reads_its_import(
    project: &Path,
    process: Arc<dyn FsProvider>,
    pinned: Option<Arc<dyn FsProvider>>,
) -> bool {
    let _lock = runmat_filesystem::provider_override_lock();
    let _process = runmat_filesystem::replace_provider(process);
    let _pinned = pinned.map(runmat_filesystem::pin_thread_provider);
    tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap()
        .block_on(async {
            let (service, _socket) = runmat_lsp::native::service();
            let server = service.inner();
            server
                .initialize(InitializeParams {
                    root_uri: Some(Url::from_directory_path(project).unwrap()),
                    ..InitializeParams::default()
                })
                .await
                .unwrap();
            server
                .did_open(DidOpenTextDocumentParams {
                    text_document: TextDocumentItem {
                        uri: Url::from_file_path(project.join("simulation/study.fea")).unwrap(),
                        language_id: "runmat-fea".into(),
                        version: 1,
                        text: "import { steel } from \"../materials.module\"\n".into(),
                    },
                })
                .await;
            server
                .symbol(WorkspaceSymbolParams {
                    query: "steel".into(),
                    work_done_progress_params: Default::default(),
                    partial_result_params: Default::default(),
                })
                .await
                .unwrap()
                .unwrap_or_default()
                .iter()
                .any(|symbol| symbol.location.uri.path().ends_with("/materials.module"))
        })
}

#[test]
fn a_study_check_reads_through_the_filesystem_its_request_sees() {
    let temporary = tempfile::tempdir().unwrap();
    let project = temporary.path().join("project");
    std::fs::create_dir_all(project.join("simulation")).unwrap();
    std::fs::write(project.join("materials.module"), STEEL).unwrap();
    let native: Arc<dyn FsProvider> = Arc::new(NativeFsProvider);
    // Another owner's provider (a run's project sandbox) holds the process-wide slot; it has none
    // of the project's files.
    let other: Arc<dyn FsProvider> = Arc::new(MemoryFsProvider::new());
    assert!(reads_its_import(&project, native.clone(), None));
    assert!(
        !reads_its_import(&project, other.clone(), None),
        "the process-wide provider should decide an unpinned check"
    );
    assert!(reads_its_import(&project, other, Some(native)));
}
