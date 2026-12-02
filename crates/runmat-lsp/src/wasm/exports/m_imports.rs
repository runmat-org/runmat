//! `.m` imports of design files and modules in the browser language server
//! ([`crate::core::m_imports`]): hover, completion, go to definition and diagnostics.
//!
//! The browser server reads no disk. Imports resolve against open documents and the files the
//! host supplied with `setDesignFiles`; `designDependencies` on an `.m` document lists the files
//! its imports read, so the host supplies them as it does a design document's.

use lsp_types::{CompletionItem, Diagnostic, Hover, Location, Position, Url};

use crate::core::m_imports;

use super::{design_files, wasm_file_path};

/// The path of the `.m` document `uri` (the importer), when it is one.
fn importer(uri: &str) -> Option<String> {
    let parsed = Url::parse(uri).ok()?;
    if !parsed.path().ends_with(".m") {
        return None;
    }
    let path = wasm_file_path(&parsed)?;
    Some(path.to_string_lossy().replace('\\', "/"))
}

pub(super) fn hover(uri: &str, text: &str, position: &Position) -> Option<Hover> {
    let importer = importer(uri)?;
    m_imports::lsp_hover(text, position, &importer, &design_files())
}

pub(super) fn completion(uri: &str, text: &str, position: &Position) -> Vec<CompletionItem> {
    let Some(importer) = importer(uri) else {
        return Vec::new();
    };
    m_imports::lsp_completion(text, position, &importer, &design_files())
}

pub(super) fn definition(uri: &str, text: &str, position: &Position) -> Option<Location> {
    let importer = importer(uri)?;
    m_imports::lsp_definition(text, position, &importer, &design_files())
}

pub(super) fn diagnostics(uri: &str, text: &str) -> Vec<Diagnostic> {
    let Some(importer) = importer(uri) else {
        return Vec::new();
    };
    m_imports::lsp_diagnostics(text, &importer, &design_files())
}

/// The files the imports of the `.m` document `uri` read; empty for any other document.
pub(super) fn dependencies(uri: &str, text: &str) -> Option<Vec<String>> {
    let importer = importer(uri)?;
    Some(m_imports::dependencies(text, &importer))
}
