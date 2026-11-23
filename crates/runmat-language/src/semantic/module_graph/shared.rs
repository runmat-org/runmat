//! The `.module` files a study imports materials from (0.7.4 language §3.3). The graph loads
//! each `.module` an import names, and the modules and parts those files import or re-export
//! from in turn, through the host that loads `.fea` modules. Binding and lowering resolve a
//! material through [`crate::shared::resolve`] over these files ([`SharedFiles`]), so `extends`,
//! `private`, re-exports and a part that passes a material on behave as they do in a design.
//!
//! Each file the graph loads here enters [`super::FeaModuleGraph::source_digests`]: a changed
//! material changes the study's identity.

use super::resolve_logical_path;
use crate::document::import_items;
use crate::semantic::workspace_path::resolve_path;
use crate::shared::resolve::ModuleFiles;
use crate::{
    Dialect, FeaDiagnostic, FeaDiagnosticLocation, FeaDiagnosticPhase, FeaSyntaxDiagnostic,
    LogicalSourcePath, SourceAvailability, SourceModule,
};
use std::collections::BTreeMap;

/// The shared files of a graph as [`ModuleFiles`]: texts by logical path, and a written `from`
/// resolved the way `.fea` imports resolve.
pub struct SharedFiles<'a> {
    pub source_root: &'a LogicalSourcePath,
    pub files: &'a BTreeMap<LogicalSourcePath, SourceModule>,
}

impl ModuleFiles for SharedFiles<'_> {
    fn text(&self, path: &str) -> Option<String> {
        let path = LogicalSourcePath::new(path).ok()?;
        let file = self.files.get(&path)?;
        String::from_utf8(file.source.clone()).ok()
    }

    fn locate(&self, importer: &str, from: &str) -> Option<String> {
        match LogicalSourcePath::new(importer) {
            Ok(importer) => resolve_logical_path(self.source_root, &importer, from)
                .ok()
                .map(|path| path.as_str().to_string()),
            Err(_) => Some(resolve_path(importer, from)),
        }
    }
}

/// Whether a path is one the shared-file loader follows: a `.module`, or a `.part` that passes
/// on the materials it imports.
fn is_shared_source(path: &str) -> bool {
    matches!(
        Dialect::for_path(path),
        Some(Dialect::Module | Dialect::Part)
    )
}

/// The paths a loaded shared file reads in turn, and its own diagnostics (a `.module`'s syntax
/// and shape errors; a part's errors are its editor's to report).
pub(super) fn read_shared(
    path: &LogicalSourcePath,
    source: &SourceModule,
) -> (Vec<String>, Vec<FeaDiagnostic>) {
    let Ok(text) = String::from_utf8(source.source.clone()) else {
        return (
            Vec::new(),
            vec![FeaDiagnostic::error(
                "fea.source.encoding",
                format!("`{path}` is not valid UTF-8"),
                FeaDiagnosticPhase::Syntax,
                Some(FeaDiagnosticLocation {
                    path: path.clone(),
                    span: runmat_types::Span { start: 0, end: 0 },
                }),
            )],
        );
    };
    match Dialect::for_path(path.as_str()) {
        Some(Dialect::Module) => {
            let module = crate::shared::read_module(&text);
            let from = module
                .imports
                .iter()
                .chain(&module.reexports)
                .map(|item| item.from.clone())
                .filter(|from| is_shared_source(from))
                .collect();
            let diagnostics = module
                .diagnostics
                .iter()
                .map(|diagnostic| module_diagnostic(path, diagnostic))
                .collect();
            (from, diagnostics)
        }
        Some(Dialect::Part) => {
            let syntax = crate::parse_source(Dialect::Part, text);
            let from = syntax
                .file()
                .items()
                .into_iter()
                .filter_map(|item| match item {
                    crate::ast::Item::Import(import) => Some(import_items(&import)),
                    _ => None,
                })
                .flatten()
                .map(|item| item.from)
                .filter(|from| is_shared_source(from))
                .collect();
            (from, Vec::new())
        }
        _ => (Vec::new(), Vec::new()),
    }
}

/// A `.module` diagnostic, located in the module and under the code the module reader gives it.
fn module_diagnostic(path: &LogicalSourcePath, diagnostic: &FeaSyntaxDiagnostic) -> FeaDiagnostic {
    FeaDiagnostic {
        code: diagnostic.stable_code().to_string(),
        message: diagnostic.message.clone(),
        severity: crate::FeaDiagnosticSeverity::Error,
        phase: FeaDiagnosticPhase::Syntax,
        location: Some(FeaDiagnosticLocation {
            path: path.clone(),
            span: diagnostic.span,
        }),
        label: None,
        related: Vec::new(),
        availability: SourceAvailability::Available,
    }
}
