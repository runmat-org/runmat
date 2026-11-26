//! `.m` imports of design files and modules on the native server
//! ([`crate::core::m_imports`]): hover, completion, go to definition and diagnostics, resolved
//! against open documents and then the disk.

use std::collections::BTreeMap;

use tower_lsp::lsp_types::{
    CompletionItem, CompletionItemKind, Diagnostic, DiagnosticSeverity, Hover, HoverContents,
    Location, MarkupContent, MarkupKind, Position, Range, Url,
};

use crate::core::m_imports::{self, ImportFiles};
use crate::core::position::{offset_to_position, position_to_offset};
use crate::core::workspace::{path_to_uri, uri_to_path};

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
        let offset = position_to_offset(text, position);
        let markdown = m_imports::hover(text, offset, &importer, &ImportFiles { open: &open })?;
        Some(Hover {
            contents: HoverContents::Markup(MarkupContent {
                kind: MarkupKind::Markdown,
                value: markdown,
            }),
            range: None,
        })
    }

    pub(super) async fn m_import_completion(
        &self,
        uri: &Url,
        text: &str,
        position: &Position,
    ) -> Vec<CompletionItem> {
        let (open, importer) = self.import_context(uri).await;
        let offset = position_to_offset(text, position);
        m_imports::completion(text, offset, &importer, &ImportFiles { open: &open })
            .into_iter()
            .map(|(label, detail)| CompletionItem {
                label,
                kind: Some(CompletionItemKind::FIELD),
                detail: Some(detail),
                ..CompletionItem::default()
            })
            .collect()
    }

    pub(super) async fn m_import_definition(
        &self,
        uri: &Url,
        text: &str,
        position: &Position,
    ) -> Option<Location> {
        let (open, importer) = self.import_context(uri).await;
        let files = ImportFiles { open: &open };
        let offset = position_to_offset(text, position);
        let (file, at) = m_imports::definition(text, offset, &importer, &files)?;
        let range = match at {
            Some((start, end)) => {
                let target = runmat_language::shared::resolve::ModuleFiles::text(&files, &file)
                    .unwrap_or_default();
                Range::new(
                    offset_to_position(&target, start),
                    offset_to_position(&target, end),
                )
            }
            None => Range::default(),
        };
        Some(Location {
            uri: path_to_uri(std::path::Path::new(&file))?,
            range,
        })
    }

    pub(super) async fn m_import_diagnostics(&self, uri: &Url, text: &str) -> Vec<Diagnostic> {
        let (open, importer) = self.import_context(uri).await;
        m_imports::diagnostics(text, &importer, &ImportFiles { open: &open })
            .into_iter()
            .map(|((start, end), message)| Diagnostic {
                range: Range::new(
                    offset_to_position(text, start),
                    offset_to_position(text, end),
                ),
                severity: Some(DiagnosticSeverity::ERROR),
                source: Some("runmat".to_string()),
                code: Some(tower_lsp::lsp_types::NumberOrString::String(
                    "import.not_resolved".to_string(),
                )),
                message,
                ..Diagnostic::default()
            })
            .collect()
    }
}
