//! `.m` imports of design files and modules on the native server
//! ([`crate::core::m_imports`]): hover, completion, go to definition and diagnostics, resolved
//! against open documents and then the project filesystem.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use runmat_language::semantic::workspace_path::{host_root_len, resolve_path};
use runmat_language::shared::resolve::ModuleFiles;
use runmat_language::{resolve_logical_path, LogicalSourcePath};

use tower_lsp::lsp_types::{CompletionItem, Diagnostic, Hover, Location, Position, Url};

use crate::core::m_imports::{self, ImportFiles};
use crate::core::workspace::uri_to_path;

use super::RunMatLanguageServer;

struct ProjectFiles<'a> {
    files: ImportFiles<'a>,
    root: Option<PathBuf>,
}

impl ModuleFiles for ProjectFiles<'_> {
    fn text(&self, path: &str) -> Option<String> {
        if self
            .root
            .as_ref()
            .is_some_and(|root| !Path::new(path).starts_with(root))
        {
            return None;
        }
        self.files.text(path)
    }

    fn locate(&self, importer: &str, from: &str) -> Option<String> {
        // Check before resolve_path normalizes away excess `..` at the filesystem root.
        if let Some(root) = &self.root {
            let relative = Path::new(importer).strip_prefix(root).ok()?;
            let source = LogicalSourcePath::new(relative.to_str()?.replace('\\', "/")).ok()?;
            if host_root_len(from) == 0 {
                resolve_logical_path(&LogicalSourcePath::root(), &source, from).ok()?;
            }
        }
        Some(resolve_path(importer, from))
    }
}

impl RunMatLanguageServer {
    async fn with_imports<T: Default + Send + 'static>(
        &self,
        uri: &Url,
        text: &str,
        analyze: impl FnOnce(&str, &str, &dyn ModuleFiles) -> T + Send + 'static,
    ) -> T {
        if !text.contains("import") {
            return T::default();
        }
        let Some(path) = uri_to_path(uri) else {
            return T::default();
        };
        let state = self.state.read().await;
        let (provider, root) = match crate::native::IMPORT_FILESYSTEM.try_with(Arc::clone) {
            Ok(project) => (project, Some(PathBuf::from("/"))),
            Err(_) => (
                runmat_filesystem::current_provider(),
                state
                    .workspace_roots
                    .iter()
                    .filter(|root| path.starts_with(root))
                    .max_by_key(|root| root.components().count())
                    .cloned(),
            ),
        };
        let open: BTreeMap<_, _> = state
            .documents
            .iter()
            .filter_map(|(uri, doc)| {
                Some((
                    uri_to_path(uri)?.to_string_lossy().replace('\\', "/"),
                    doc.text.clone(),
                ))
            })
            .collect();
        drop(state);
        let importer = path.to_string_lossy().replace('\\', "/");
        let text = text.to_owned();
        tokio::task::spawn_blocking(move || {
            let _reads = runmat_filesystem::pin_thread_provider(provider);
            let files = ProjectFiles {
                files: ImportFiles { open: &open },
                root,
            };
            analyze(&text, &importer, &files)
        })
        .await
        .unwrap_or_else(|error| {
            log::error!("script import analysis stopped: {error}");
            T::default()
        })
    }

    pub(super) async fn m_import_hover(
        &self,
        uri: &Url,
        text: &str,
        position: &Position,
    ) -> Option<Hover> {
        let position = *position;
        self.with_imports(uri, text, move |text, importer, files| {
            m_imports::lsp_hover(text, &position, importer, files)
        })
        .await
    }

    pub(super) async fn m_import_completion(
        &self,
        uri: &Url,
        text: &str,
        position: &Position,
    ) -> Vec<CompletionItem> {
        let position = *position;
        self.with_imports(uri, text, move |text, importer, files| {
            m_imports::lsp_completion(text, &position, importer, files)
        })
        .await
    }

    pub(super) async fn m_import_definition(
        &self,
        uri: &Url,
        text: &str,
        position: &Position,
    ) -> Option<Location> {
        let position = *position;
        self.with_imports(uri, text, move |text, importer, files| {
            m_imports::lsp_definition(text, &position, importer, files)
        })
        .await
    }

    pub(super) async fn m_import_diagnostics(&self, uri: &Url, text: &str) -> Vec<Diagnostic> {
        self.with_imports(uri, text, m_imports::lsp_diagnostics)
            .await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tower_lsp::lsp_types::InitializeParams;
    use tower_lsp::LanguageServer;

    #[tokio::test]
    async fn unopened_project_part_resolves_from_root_and_subfolder() {
        let provider = runmat_filesystem::MemoryFsProvider::new();
        provider
            .write_project_path(
                "/mechanical/parts/B01.part",
                b"part B01 {\n    input width : length = 2 mm\n}\n",
            )
            .unwrap();
        let _pin = runmat_filesystem::pin_thread_provider(Arc::new(provider));
        let (service, _socket) = crate::native::service();
        let server = service.inner();
        server
            .initialize(InitializeParams {
                root_uri: Some(Url::parse("file:///").unwrap()),
                ..Default::default()
            })
            .await
            .unwrap();
        for (path, prefix) in [("P2_geometry.m", ""), ("scripts/check.m", "../")] {
            let uri = Url::parse(&format!("file:///{path}")).unwrap();
            let source = format!("import * as mainBoard from \"{prefix}mechanical/parts/B01.part\"\nmainBoard.volume");
            let diagnostics = server.m_import_diagnostics(&uri, &source).await;
            assert!(diagnostics.is_empty(), "{diagnostics:?}");
            let items = server
                .m_import_completion(&uri, &source, &Position::new(1, 10))
                .await;
            for field in ["inputs", "volume"] {
                assert!(items.iter().any(|item| item.label == field), "{items:?}");
            }
        }
        let uri = Url::parse("file:///scripts/check.m").unwrap();
        let source =
            "import * as mainBoard from \"../mechanical/parts/B01.part\"\nmainBoard.inputs.width";
        let position = Position::new(1, 19);
        let location = server
            .m_import_definition(&uri, source, &position)
            .await
            .unwrap();
        assert_eq!(location.uri.as_str(), "file:///mechanical/parts/B01.part");
        assert!(server
            .m_import_hover(&uri, source, &position)
            .await
            .is_some());

        // An unsaved edit takes precedence over the provider's copy.
        server
            .state
            .write()
            .await
            .documents
            .entry(location.uri)
            .or_default()
            .text = "part B01 {\n    input height : length = 4 mm\n}\n".into();
        let items = server.m_import_completion(&uri, source, &position).await;
        assert!(items.iter().any(|item| item.label == "height"), "{items:?}");
        assert!(!items.iter().any(|item| item.label == "width"));

        // A clamped path would accidentally find the real board at the root.
        let source = "import * as mainBoard from \"../../mechanical/parts/B01.part\"";
        assert_eq!(server.m_import_diagnostics(&uri, source).await.len(), 1);
    }

    /// `C:/…` and `/…` name a file as written. A leading `//` names the project root, the folder
    /// that holds `runmat.toml`, so `//server/share/…` is a folder of the project, not a network
    /// share.
    #[test]
    fn a_typed_drive_path_is_located_as_written() {
        let part = "part B01 {\n    input width : length = 2 mm\n}\n";
        let open = BTreeMap::from([
            ("/w/runmat.toml".to_string(), String::new()),
            ("/w/B01.part".to_string(), part.to_string()),
            ("/w/server/share/B01.part".to_string(), part.to_string()),
        ]);
        // The importer and the root share one form, so the check runs the same on every platform.
        let files = ProjectFiles {
            files: ImportFiles { open: &open },
            root: Some(PathBuf::from("/w")),
        };
        let importer = "/w/scripts/check.m";
        for from in ["C:/parts/B01.part", "/w/B01.part"] {
            assert_eq!(files.locate(importer, from).as_deref(), Some(from));
        }
        for (from, file) in [
            ("/w/B01.part", "/w/B01.part"),
            ("//B01.part", "/w/B01.part"),
            ("//server/share/B01.part", "/w/server/share/B01.part"),
        ] {
            assert_eq!(
                runmat_cad::m_import::target(&files, importer, from).as_deref(),
                Ok(file)
            );
        }
        // A relative path still can't leave the project.
        assert_eq!(files.locate(importer, "../../B01.part"), None);
    }
}
