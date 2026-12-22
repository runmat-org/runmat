pub use crate::backend::RunMatLanguageServer;
use tower_lsp::{ClientSocket, LspService};

pub type RunMatLspService = LspService<RunMatLanguageServer>;

pub fn service() -> (RunMatLspService, ClientSocket) {
    LspService::build(RunMatLanguageServer::new)
        .custom_method("runmat/discoverTests", RunMatLanguageServer::discover_tests)
        .custom_method(
            "runmat/quickInformation",
            RunMatLanguageServer::quick_information,
        )
        .custom_method("runmat/semanticFacts", RunMatLanguageServer::semantic_facts)
        .custom_method("runmat/designValues", RunMatLanguageServer::design_values)
        .finish()
}

tokio::task_local! {
    pub(crate) static IMPORT_FILESYSTEM: std::sync::Arc<dyn runmat_filesystem::FsProvider>;
}

/// Run a request whose script and design URIs are relative to a project filesystem rooted
/// at `/`. Other documents (for example, local FEA studies) retain their native paths.
pub async fn with_import_filesystem<F: std::future::Future>(
    provider: std::sync::Arc<dyn runmat_filesystem::FsProvider>,
    request: F,
) -> F::Output {
    IMPORT_FILESYSTEM.scope(provider, request).await
}
