//! `.m` imports of design files and modules on the native server
//! ([`crate::core::m_imports`]): hover, completion, go to definition and diagnostics, resolved
//! against open documents and then the disk.

use std::collections::BTreeMap;

use tower_lsp::lsp_types::{CompletionItem, Diagnostic, Hover, Location, Position, Url};

use crate::core::m_imports::{self, ImportFiles};
use crate::core::workspace::uri_to_path;

use super::RunMatLanguageServer;

impl RunMatLanguageServer {
    /// Open documents by path, and the path of `uri` (the importer).
    async fn import_context(&self, uri: &Url) -> (BTreeMap<String, String>, String) {
        let state = self.state.read().await;
        let open = state
            .documents
            .iter()
            .filter_map(|(u, d)| {
                Some((
                    uri_to_path(u)?.to_string_lossy().into_owned(),
                    d.text.clone(),
                ))
            })
            .collect();
        let importer = uri_to_path(uri)
            .map(|p| p.to_string_lossy().replace('\\', "/"))
            .unwrap_or_default();
        (open, importer)
    }

    pub(super) async fn m_import_hover(
        &self,
        uri: &Url,
        text: &str,
        position: &Position,
    ) -> Option<Hover> {
        let (open, importer) = self.import_context(uri).await;
        m_imports::lsp_hover(text, position, &importer, &ImportFiles { open: &open })
    }

    pub(super) async fn m_import_completion(
        &self,
        uri: &Url,
        text: &str,
        position: &Position,
    ) -> Vec<CompletionItem> {
        let (open, importer) = self.import_context(uri).await;
        m_imports::lsp_completion(text, position, &importer, &ImportFiles { open: &open })
    }

    pub(super) async fn m_import_definition(
        &self,
        uri: &Url,
        text: &str,
        position: &Position,
    ) -> Option<Location> {
        let (open, importer) = self.import_context(uri).await;
        m_imports::lsp_definition(text, position, &importer, &ImportFiles { open: &open })
    }

    pub(super) async fn m_import_diagnostics(&self, uri: &Url, text: &str) -> Vec<Diagnostic> {
        let (open, importer) = self.import_context(uri).await;
        m_imports::lsp_diagnostics(text, &importer, &ImportFiles { open: &open })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use tower_lsp::lsp_types::InitializeParams;
    use tower_lsp::LanguageServer;

    #[tokio::test]
    async fn unopened_project_part_resolves_from_root_and_subfolder() {
        let provider = runmat_filesystem::MemoryFsProvider::new();
        provider.write_project_path("/mechanical/parts/B01.part", b"part board {\n input width : length = 2 mm\n}\n").unwrap();
        let _pin = runmat_filesystem::pin_thread_provider(Arc::new(provider));
        let (service, _socket) = crate::native::service();
        let server = service.inner();
        server.initialize(InitializeParams {
            root_uri: Some(Url::parse("file:///").unwrap()),
            ..Default::default()
        }).await.unwrap();
        for (path, prefix) in [("P2_geometry.m", ""), ("scripts/check.m", "../")] {
            let uri = Url::parse(&format!("file:///{path}")).unwrap();
            let source = format!("import * as mainBoard from \"{prefix}mechanical/parts/B01.part\"\nmainBoard.volume");
            let diagnostics = server.m_import_diagnostics(&uri, &source).await;
            assert!(diagnostics.is_empty(), "{diagnostics:?}");
            let items = server.m_import_completion(&uri, &source, &Position::new(1, 10)).await;
            for field in ["inputs", "volume"] {
                assert!(items.iter().any(|item| item.label == field), "{items:?}");
            }
        }
        let uri = Url::parse("file:///scripts/check.m").unwrap();
        // A clamped path would accidentally find the real board at the root.
        let source = "import * as mainBoard from \"../../mechanical/parts/B01.part\"";
        assert_eq!(server.m_import_diagnostics(&uri, source).await.len(), 1);
    }
}
