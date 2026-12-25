//! Language support for the design formats: `.part`, `.assembly`, `.drawing`, `.circuit` and
//! `.circuit.layout`, served on the same path as `.fea`.
//!
//! - Highlighting: lexer tokens take the classes of the dialect's generated TextMate grammar
//!   (`runmat_language::textmate_grammar`), the one grammar docs, the site and Desktop use;
//!   declared names carry the `declaration` modifier and uses of them read as variables.
//! - Diagnostics: the real compilers. A part regenerates on the reference kernel and its
//!   regeneration diagnostics land on the text they are about; assemblies and drawings report
//!   their front ends' syntax and model errors; circuits and layouts run
//!   `runmat_circuit::runtime::check` (reading, elaboration and ERC).
//! - Hover: the statement as written, with the compiler's resolved values (an input's value in
//!   SI units, a feature's status and references, a component's part, value and instances, a
//!   net's class and pins).
//! - Completion, definition, references, rename and document symbols from the file's symbol
//!   table ([`symbols`]); formatting with the shared design formatter.

use runmat_language::semantic::workspace_path;
use std::collections::BTreeMap;

use lsp_types::{
    CompletionItem, CompletionItemKind, Diagnostic, DiagnosticSeverity, DocumentSymbol, Hover,
    HoverContents, Location, MarkupContent, MarkupKind, NumberOrString, Position, Range,
    SemanticToken, SemanticTokens, SymbolKind, TextEdit, Url, WorkspaceEdit,
};
use runmat_language::{parse_source, Dialect, SourceSyntax};
use runmat_types::Span;
use serde_json::Value;

use super::fea::highlight::{self, class, TokenClass, FUNCTION, KEYWORD, NAMESPACE, VARIABLE};
use super::position::{offset_to_position, position_to_offset};

mod calls;
mod circuit_values;
mod compile;
mod help;
mod material_complete;
mod modules;
mod pending;
pub mod symbols;
mod words;
use compile::compile;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod help_tests;

use symbols::SymbolTable;

/// Workspace path → text: the files a design source reads (its circuit, lock, parts).
pub type DesignFiles = BTreeMap<String, String>;

/// `.m` call results by call key (`runmat_cad::value::m_table::call_key`), as the host ran them
/// in the RunMat runtime. The editor runs no `.m` code: a value appears in the hover once the
/// host has run its call and supplied the result.
pub type DesignValues = BTreeMap<String, runmat_cad::value::m_table::TableResult>;

/// What a host sends about the calls it ran: a result by call key, or `null` for a call whose
/// result no longer holds.
pub type DesignValueUpdates = BTreeMap<String, Option<runmat_cad::value::m_table::TableResult>>;

/// The most call results a server keeps. Keys carry the sources' text, so edits leave old results
/// behind; past this many, the first keys go.
const DESIGN_VALUES_LIMIT: usize = 4096;

/// Takes `updates` over the results supplied before.
pub fn update_design_values(values: &mut DesignValues, updates: DesignValueUpdates) {
    for (key, result) in updates {
        match result {
            Some(result) => values.insert(key, result),
            None => values.remove(&key),
        };
    }
    while values.len() > DESIGN_VALUES_LIMIT {
        values.pop_first();
    }
}

/// Semantic-token modifier bit 0 (`declaration`, `semantic_tokens::legend`).
const DECLARATION: u32 = 1;

/// The design dialect of a document, by its file name; `.fea` is served by [`super::fea`].
pub fn design_dialect(uri: &Url) -> Option<Dialect> {
    let path = uri.path();
    Dialect::for_path(path).filter(|dialect| *dialect != Dialect::Fea)
}

#[cfg_attr(not(feature = "wasm"), allow(dead_code))] // the browser server's exports
pub fn is_design_uri(uri: &Url) -> bool {
    design_dialect(uri).is_some()
}

/// The files `path` needs beyond itself, as workspace paths: a layout's circuit and lock, a
/// circuit's used circuits, lock and layout, an assembly's parts, a drawing's models.
pub fn design_dependencies(dialect: Dialect, path: &str, text: &str) -> Vec<String> {
    match dialect {
        Dialect::Circuit | Dialect::CircuitLayout | Dialect::Module => {
            runmat_circuit::runtime::dependencies(path, text)
        }
        // The folders it names designs through (`<folder>/`, listed by the host) and the
        // design files it names by path.
        Dialect::Assembly | Dialect::Drawing => runmat_cad::modules::dependencies(path, text),
        // The folders its values' `.m` functions can be in, as the Desktop's compile lists them:
        // without them the browser server has no `.m` file to resolve a call to. And the files
        // its imports name (`import { oak } from "../materials.module"`): without them an
        // imported name resolves to no declaration, so hover has no properties and Go to
        // Definition has no line to open.
        // And the STEP files its `import(source = …)` features read, its library files and its
        // gauge and bend tables: the check reads only the files it is passed.
        Dialect::Part => {
            let document = runmat_cad::syntax::parse_part(path, text).document;
            let mut out = document
                .as_ref()
                .map(|doc| runmat_cad::value::m_functions::call_folders(path, text, doc))
                .unwrap_or_default();
            for feature in document.iter().flat_map(|doc| &doc.features) {
                if let runmat_cad::model::FeatureKind::Import(import) = &feature.kind {
                    let file = workspace_path::resolve_path(path, &import.source);
                    if !out.contains(&file) {
                        out.push(file);
                    }
                }
            }
            for file in document.iter().flat_map(part_files) {
                let file = workspace_path::resolve_path(path, &file);
                if !out.contains(&file) {
                    out.push(file);
                }
            }
            for file in import_files(dialect, path, text) {
                if !out.contains(&file) {
                    out.push(file);
                }
            }
            out
        }
        _ => Vec::new(),
    }
}

/// The library files and the gauge and bend tables a part names, as it writes them.
fn part_files(document: &runmat_cad::model::PartDocument) -> Vec<String> {
    let mut out = runmat_cad::model::library::files(document);
    if let Some(defaults) = &document.sheet_metal {
        out.extend(runmat_cad::model::sheet_metal::tables::files(defaults));
    }
    out
}

/// The design files a document's `import { … } from "<file>"` lines name, as workspace paths
/// (`//lib/shop.module` is `/lib/shop.module`; a relative path is resolved from the document).
fn import_files(dialect: Dialect, path: &str, text: &str) -> Vec<String> {
    let syntax = parse_source(dialect, text);
    let mut out = Vec::new();
    for node in syntax.syntax().descendants() {
        let Some(import) = runmat_language::ast::Import::cast(node) else {
            continue;
        };
        let Some(from) = import.path() else { continue };
        if Dialect::for_path(&from).is_none() {
            continue;
        }
        let file = match from.strip_prefix("//") {
            Some(rooted) => format!("/{rooted}"),
            None => workspace_path::resolve_path(path, &from),
        };
        if !out.contains(&file) {
            out.push(file);
        }
    }
    out
}

/// A compiler problem at a byte range of this file.
#[derive(Debug, Clone, PartialEq)]
struct Problem {
    span: Span,
    severity: DiagnosticSeverity,
    code: Option<String>,
    message: String,
}

#[derive(Clone)]
pub struct DesignDocumentAnalysis {
    dialect: Dialect,
    uri: Url,
    syntax: SourceSyntax,
    symbols: SymbolTable,
    problems: Vec<Problem>,
    /// The compiler's projection (`runmat_cad::index` or `runmat_circuit::index`), for hover.
    projection: Option<Value>,
    /// `use` lines naming designs by symbol, by symbol index, with where each resolved.
    uses: std::collections::BTreeMap<usize, modules::Resolved>,
    /// The files the host supplied: the folders this file can name designs in.
    files: DesignFiles,
    /// The `///` doc comments and the statements they document.
    docs: Vec<runmat_language::doc_comment::DocComment>,
}

impl DesignDocumentAnalysis {
    /// Reads, compiles and indexes one design document. `files` holds the texts of the files
    /// [`design_dependencies`] named (open editors first, then the workspace); `values` the
    /// `.m` call results the host has run.
    pub fn analyze(
        uri: &Url,
        dialect: Dialect,
        text: &str,
        files: &DesignFiles,
        values: &DesignValues,
    ) -> Self {
        let syntax = parse_source(dialect, text);
        let symbols = SymbolTable::build(&syntax);
        let path = uri.path().to_string();
        let mut problems: Vec<Problem> = syntax
            .diagnostics
            .iter()
            .map(|d| Problem {
                span: d.span,
                severity: DiagnosticSeverity::ERROR,
                code: Some(d.stable_code().to_string()),
                message: d.message.clone(),
            })
            .collect();
        let mut projection = None;
        let uses = modules::resolve_uses(&syntax, &symbols, &path, text, files);
        if syntax.diagnostics.is_empty() {
            let (more, compiled) = compile(dialect, &path, text, files, values, &symbols);
            problems.extend(more);
            projection = compiled;
            if dialect == Dialect::Module {
                let errors = runmat_design_tools::module::diagnostics(&path, text, files)
                    .into_iter()
                    .map(|d| (DiagnosticSeverity::ERROR, d));
                let warnings = runmat_design_tools::module::warnings(text)
                    .into_iter()
                    .map(|d| (DiagnosticSeverity::WARNING, d));
                problems.extend(errors.chain(warnings).map(|(severity, d)| Problem {
                    span: d.span,
                    severity,
                    code: Some(d.stable_code().to_string()),
                    message: d.message,
                }));
            }
        }
        DesignDocumentAnalysis {
            dialect,
            uri: uri.clone(),
            syntax,
            symbols,
            problems,
            projection,
            uses,
            files: files.clone(),
            docs: runmat_language::doc_comment::doc_comments(text),
        }
    }

    /// The `///` doc comment written above symbol `symbol`'s statement (a modifier such as
    /// `private` or `export` may start the statement's line).
    fn doc_of(&self, symbol: usize) -> Option<&str> {
        let start = self.symbols.symbols[symbol].span.start;
        let source = self.source();
        self.docs
            .iter()
            .find(|doc| {
                doc.target <= start
                    && source
                        .get(doc.target..start)
                        .is_some_and(|between| !between.contains('\n'))
            })
            .map(|doc| doc.text.as_str())
    }

    /// The first line of a symbol's doc comment, for the outline and completion details.
    fn doc_summary(&self, symbol: usize) -> Option<&str> {
        self.doc_of(symbol).and_then(|doc| doc.lines().next())
    }

    #[cfg_attr(not(feature = "wasm"), allow(dead_code))] // the browser server's exports
    pub fn dialect(&self) -> Dialect {
        self.dialect
    }

    fn source(&self) -> &str {
        self.syntax.source()
    }

    fn range(&self, span: Span) -> Range {
        let source = self.source();
        let start = span.start.min(source.len());
        let end = span.end.max(start).min(source.len());
        Range::new(
            offset_to_position(source, start),
            offset_to_position(source, end),
        )
    }

    pub fn status_message(&self) -> String {
        let errors = self
            .problems
            .iter()
            .filter(|p| p.severity == DiagnosticSeverity::ERROR)
            .count();
        let label = self.dialect.spec().label;
        if errors == 0 {
            format!("{label} compiles")
        } else {
            format!("{label} has {errors} error(s)")
        }
    }

    /// The range a problem marks. A note or warning about a whole declaration (an assembly's
    /// unlocked items, an unused input) marks the declaration's first line: underlining the
    /// block would underline every line in it. Errors keep their full span.
    fn marked_range(&self, p: &Problem) -> Range {
        let range = self.range(p.span);
        if p.severity == DiagnosticSeverity::ERROR || range.start.line == range.end.line {
            return range;
        }
        let source = self.source();
        let start = p.span.start.min(source.len());
        let end = source[start..]
            .find('\n')
            .map_or(source.len(), |i| start + i);
        Range::new(range.start, offset_to_position(source, end))
    }

    pub fn diagnostics(&self) -> Vec<Diagnostic> {
        self.problems
            .iter()
            .map(|p| Diagnostic {
                range: self.marked_range(p),
                severity: Some(p.severity),
                code: p.code.clone().map(NumberOrString::String),
                source: Some(source_label(self.dialect).into()),
                message: p.message.clone(),
                ..Diagnostic::default()
            })
            .collect()
    }

    /// Quick fixes for the problems in `range`: units of the expected kind for a wrong unit,
    /// the replacement a message states, the nearest name a message suggests, and a declaration
    /// in the project's `materials.module` for an undeclared material, a local name for an
    /// import that repeats one, and an export for an import of a private name.
    pub fn code_actions(&self, range: Range) -> Vec<lsp_types::CodeActionOrCommand> {
        let diagnostics = self.diagnostics();
        let mut actions =
            super::unit_fixes::unit_code_actions(&self.uri, self.source(), &diagnostics, range);
        actions.extend(super::suggestion_fixes::suggestion_code_actions(
            &self.uri,
            self.source(),
            &diagnostics,
            range,
        ));
        actions.extend(super::import_fixes::import_code_actions(
            &self.uri,
            self.source(),
            &diagnostics,
            range,
        ));
        actions.extend(super::import_fixes::export_code_actions(
            &self.uri,
            &self.files,
            &diagnostics,
            range,
        ));
        actions.extend(super::material_fixes::material_code_actions(
            &self.uri,
            self.source(),
            &self.files,
            &diagnostics,
            range,
        ));
        actions
    }

    /// Tokens with the grammar's classes, before any compile: the first paint.
    #[cfg_attr(not(feature = "wasm"), allow(dead_code))] // the browser server's exports
    pub fn lexical_semantic_tokens(dialect: Dialect, text: &str) -> SemanticTokens {
        let syntax = parse_source(dialect, text);
        encode(text, classify(&syntax, None))
    }

    pub fn semantic_tokens(&self) -> SemanticTokens {
        encode(self.source(), classify(&self.syntax, Some(&self.symbols)))
    }

    /// The canonical formatter's edit (`runmat fmt`): the file's printed form with its
    /// comments kept. A file with errors is left as it is.
    pub fn formatting_edits(&self) -> Vec<TextEdit> {
        let source = self.source();
        let path = self.uri.path();
        let Ok(formatted) = runmat_design_tools::format::format_design(path, source, &self.files)
        else {
            return Vec::new();
        };
        if formatted == source {
            return Vec::new();
        }
        vec![TextEdit {
            range: Range::new(
                Position::new(0, 0),
                offset_to_position(source, source.len()),
            ),
            new_text: formatted,
        }]
    }

    /// Every declaration as `kind.name` (`feature.boss`, `net.VCC`, `footprint.U1`), for
    /// workspace symbol search across open design files.
    pub fn workspace_symbols(&self, query: Option<&str>) -> Vec<lsp_types::SymbolInformation> {
        let query = query.map(str::to_ascii_lowercase);
        let table = &self.symbols;
        table
            .symbols
            .iter()
            .filter_map(|s| {
                let name = format!("{}.{}", s.kind, s.name);
                if query
                    .as_deref()
                    .is_some_and(|q| !q.is_empty() && !name.to_ascii_lowercase().contains(q))
                {
                    return None;
                }
                let container = s.parent.map(|p| {
                    let p = &table.symbols[p];
                    format!("{}.{}", p.kind, p.name)
                });
                serde_json::from_value(serde_json::json!({
                    "name": name,
                    "kind": symbol_kind(&s.kind),
                    "location": { "uri": self.uri.clone(), "range": self.range(s.name_span) },
                    "containerName": container,
                }))
                .ok()
            })
            .collect()
    }

    pub fn document_symbols(&self) -> Vec<DocumentSymbol> {
        fn build(analysis: &DesignDocumentAnalysis, parent: Option<usize>) -> Vec<DocumentSymbol> {
            let table = &analysis.symbols;
            (0..table.symbols.len())
                .filter(|&i| table.symbols[i].parent == parent)
                .map(|i| {
                    let s = &table.symbols[i];
                    let children = build(analysis, Some(i));
                    #[allow(deprecated)]
                    DocumentSymbol {
                        name: s.name.clone(),
                        detail: Some(match analysis.doc_summary(i) {
                            Some(doc) => format!("{} · {doc}", s.kind),
                            None => s.kind.clone(),
                        }),
                        kind: symbol_kind(&s.kind),
                        tags: None,
                        deprecated: None,
                        range: analysis.range(s.span),
                        selection_range: analysis.range(s.name_span),
                        children: (!children.is_empty()).then_some(children),
                    }
                })
                .collect()
        }
        build(self, None)
    }

    /// The design the cursor names: a `use` line's design name or this file's declaration.
    fn design_at(&self, offset: usize) -> Option<(String, String, String)> {
        modules::design_at(
            &self.syntax,
            self.uri.path(),
            self.source(),
            &self.files,
            offset,
        )
    }

    /// Renames the design under the cursor in every file the host supplied: its declaration
    /// and each `use` or `import` line that resolves to it. An import without an alias gains
    /// one, so the importing file's references keep their local name.
    fn rename_design(
        &self,
        offset: usize,
        new_name: &str,
    ) -> Result<Option<WorkspaceEdit>, String> {
        let Some((kind, name, file)) = self.design_at(offset) else {
            return Ok(None);
        };
        if !is_identifier(new_name) {
            return Err(format!("`{new_name}` isn't a design name"));
        }
        let path = self.uri.path().to_string();
        let mut files = self.files.clone();
        files.insert(path.clone(), self.source().to_string());
        let mut changes = std::collections::HashMap::new();
        for (at, spans) in modules::design_references(&kind, &name, &file, &files) {
            let text = &files[&at];
            let mut uri = self.uri.clone();
            uri.set_path(&at);
            let edits = spans
                .into_iter()
                .map(|r| TextEdit {
                    range: Range::new(
                        offset_to_position(text, r.start),
                        offset_to_position(text, r.end),
                    ),
                    new_text: match r.keeps_local {
                        Some(local) => format!("{new_name} as {local}"),
                        None => new_name.to_string(),
                    },
                })
                .collect();
            changes.insert(uri, edits);
        }
        Ok(Some(WorkspaceEdit {
            changes: Some(changes),
            ..WorkspaceEdit::default()
        }))
    }

    fn symbol_at(&self, position: &Position) -> Option<(usize, Span)> {
        let offset = position_to_offset(self.source(), position);
        self.symbols.at(offset)
    }

    pub fn definition(&self, position: &Position) -> Option<Location> {
        let offset = position_to_offset(self.source(), position);
        if let Some(location) = self.use_target(offset) {
            return Some(location);
        }
        if let Some((r, _)) = self.material_reference(offset) {
            return Some(self.resolved_location(r));
        }
        // A design named by symbol (anywhere on its `use` line): its declaration, in whichever
        // file of its folder holds it.
        let on_use = self.uses.iter().find(|(i, _)| {
            let span = self.symbols.symbols[**i].span;
            span.start <= offset && offset <= span.end
        });
        if let Some((_, r)) = on_use {
            return Some(self.resolved_location(r));
        }
        let (symbol, _) = self.symbols.at(offset)?;
        // A use of an imported name: the declaration the import resolved to.
        if let Some(r) = self.uses.get(&symbol) {
            return Some(self.resolved_location(r));
        }
        let s = &self.symbols.symbols[symbol];
        if let Some(path) = s.path.as_deref() {
            if let Some(location) = self.file_location(path) {
                return Some(location);
            }
        }
        Some(Location::new(self.uri.clone(), self.range(s.name_span)))
    }

    /// Where an imported or `use`d name is declared: its name in the file that declares it.
    fn resolved_location(&self, r: &modules::Resolved) -> Location {
        let mut uri = self.uri.clone();
        uri.set_path(&if r.file.starts_with('/') {
            r.file.clone()
        } else {
            format!("/{}", r.file)
        });
        Location::new(uri, r.at.unwrap_or_default())
    }

    /// A `material.<name>` reference under the cursor whose name a module import gives: the
    /// material it resolved to and the name's byte range.
    fn material_reference(&self, offset: usize) -> Option<(&modules::Resolved, (usize, usize))> {
        let source = self.source();
        let is_word = |c: u8| c.is_ascii_alphanumeric() || c == b'_';
        let bytes = source.as_bytes();
        let mut start = offset.min(bytes.len());
        while start > 0 && is_word(bytes[start - 1]) {
            start -= 1;
        }
        let mut end = offset.min(bytes.len());
        while end < bytes.len() && is_word(bytes[end]) {
            end += 1;
        }
        if start == end || !source[..start].ends_with("material.") {
            return None;
        }
        let name = &source[start..end];
        let (_, r) = self
            .uses
            .iter()
            .find(|(i, r)| r.kind == "material" && self.symbols.symbols[**i].name == name)?;
        Some((r, (start, end)))
    }

    /// A `use … from "<path>"` string under the cursor: the file it names.
    fn use_target(&self, offset: usize) -> Option<Location> {
        let s = self.symbols.symbols.iter().find(|s| {
            s.path.is_some()
                && s.span.start <= offset
                && offset <= s.span.end
                && !(s.name_span.start <= offset && offset <= s.name_span.end)
        })?;
        let text = self.source().get(s.span.start..s.span.end)?;
        let quoted = format!("\"{}\"", s.path.as_deref()?);
        let at = text.find(&quoted)? + s.span.start;
        (at <= offset && offset <= at + quoted.len())
            .then(|| self.file_location(s.path.as_deref()?))
            .flatten()
    }

    fn file_location(&self, written: &str) -> Option<Location> {
        let mut target = workspace_path::resolve_path(self.uri.path(), written);
        // A path with no design extension (a folder) names no file.
        Dialect::for_path(&target)?;
        if !target.starts_with('/') {
            target = format!("/{target}");
        }
        let mut uri = self.uri.clone();
        uri.set_path(&target);
        Some(Location::new(uri, Range::default()))
    }

    pub fn references(&self, position: &Position, include_declaration: bool) -> Vec<Location> {
        let Some((symbol, _)) = self.symbol_at(position) else {
            return Vec::new();
        };
        let spans = self.symbols.spans_of(symbol);
        spans
            .into_iter()
            .skip(usize::from(!include_declaration))
            .map(|span| Location::new(self.uri.clone(), self.range(span)))
            .collect()
    }

    /// The range and current text of a renamable name under the cursor.
    pub fn prepare_rename(&self, position: &Position) -> Option<(Range, String)> {
        let offset = position_to_offset(self.source(), position);
        if let Some((_, name, _)) = self.design_at(offset) {
            // The design name the cursor is in.
            let source = self.source();
            let start = source[..offset]
                .rfind(|c: char| !(c.is_alphanumeric() || c == '_'))
                .map_or(0, |i| i + 1);
            return Some((
                self.range(Span {
                    start,
                    end: start + name.len(),
                }),
                name,
            ));
        }
        let (symbol, span) = self.symbol_at(position)?;
        Some((self.range(span), self.symbols.symbols[symbol].name.clone()))
    }

    /// Renames the symbol under the cursor at its declaration and every use. A name that
    /// isn't a plain identifier is written quoted where it stands as a declared name.
    pub fn rename(
        &self,
        position: &Position,
        new_name: &str,
    ) -> Result<Option<WorkspaceEdit>, String> {
        if new_name.is_empty() || new_name.contains(['"', '\\', '\n', '.']) {
            return Err(format!("`{new_name}` isn't a valid name"));
        }
        // A design's name: its declaration and every `use` that resolves to it, in any folder.
        if let Some(edit) =
            self.rename_design(position_to_offset(self.source(), position), new_name)?
        {
            return Ok(Some(edit));
        }
        let Some((symbol, _)) = self.symbol_at(position) else {
            return Ok(None);
        };
        let s = &self.symbols.symbols[symbol];
        if let Some(clash) = self.symbols.symbols.iter().find(|other| {
            other.name == new_name && other.kind == s.kind && other.parent == s.parent
        }) {
            return Err(format!("{} {} already exists", clash.kind, clash.name));
        }
        let identifier = is_identifier(new_name);
        let source = self.source();
        let edits: Vec<TextEdit> = self
            .symbols
            .spans_of(symbol)
            .into_iter()
            .map(|span| {
                let quoted = span.start > 0 && source.as_bytes()[span.start - 1] == b'"';
                let new_text = if quoted || identifier {
                    new_name.to_string()
                } else {
                    format!("\"{new_name}\"")
                };
                TextEdit {
                    range: self.range(span),
                    new_text,
                }
            })
            .collect();
        let mut changes = std::collections::HashMap::new();
        changes.insert(self.uri.clone(), edits);
        Ok(Some(WorkspaceEdit {
            changes: Some(changes),
            ..WorkspaceEdit::default()
        }))
    }

    pub fn hover(&self, position: &Position) -> Option<Hover> {
        let offset = position_to_offset(self.source(), position);
        let facts = self.reference_facts(offset);
        let with_facts = |mut text: String| {
            if let Some(facts) = &facts {
                text.push_str("\n\n");
                text.push_str(facts);
            }
            text
        };
        if let Some((r, (start, end))) = self.material_reference(offset) {
            let mut text = format!(
                "```{}\nmaterial {}\n```\n\n{}",
                fence(self.dialect),
                r.name,
                r.origin()
            );
            if !r.detail.is_empty() {
                text.push_str("\n\n");
                text.push_str(&r.detail.join("\n"));
            }
            return Some(Hover {
                contents: HoverContents::Markup(MarkupContent {
                    kind: MarkupKind::Markdown,
                    value: text,
                }),
                range: Some(self.range(Span { start, end })),
            });
        }
        let Some((symbol, span)) = self.symbol_at(position) else {
            let (text, (start, end)) = self.word_hover(offset)?;
            return Some(Hover {
                contents: HoverContents::Markup(MarkupContent {
                    kind: MarkupKind::Markdown,
                    value: with_facts(text),
                }),
                range: Some(self.range(Span { start, end })),
            });
        };
        let s = &self.symbols.symbols[symbol];
        let statement = self.source().get(s.span.start..s.span.end).unwrap_or("");
        let head = statement
            .lines()
            .next()
            .unwrap_or("")
            .trim_end_matches('{')
            .trim();
        let head = if head.chars().count() > 160 {
            format!("{}…", head.chars().take(160).collect::<String>())
        } else {
            head.to_string()
        };
        let mut text = format!("```{}\n{}\n```", fence(self.dialect), head);
        if let Some(doc) = self.doc_of(symbol) {
            text.push_str("\n\n");
            text.push_str(doc);
        }
        let mut facts = self.facts(symbol);
        if self.dialect == Dialect::Circuit && s.kind == "component" {
            facts.extend(self.computed_facts(symbol));
        }
        if let Some(r) = self.uses.get(&symbol) {
            facts.insert(0, r.origin());
            if !r.detail.is_empty() {
                facts.insert(1, r.detail.join("\n"));
            }
        }
        if !facts.is_empty() {
            text.push_str("\n\n");
            text.push_str(&facts.join("\n\n"));
        }
        Some(Hover {
            contents: HoverContents::Markup(MarkupContent {
                kind: MarkupKind::Markdown,
                value: with_facts(text),
            }),
            range: Some(self.range(span)),
        })
    }

    /// A circuit component's params computed by `.m` functions (circuit_values.rs).
    fn computed_facts(&self, symbol: usize) -> Vec<String> {
        let s = &self.symbols.symbols[symbol];
        let row = self.projection.as_ref().and_then(|p| {
            p["components"].as_array().and_then(|rows| {
                rows.iter().find(|row| {
                    row["path"].as_str().and_then(|p| p.rsplit('/').next()) == Some(s.name.as_str())
                })
            })
        });
        circuit_values::computed_lines(self.uri.path(), self.source(), &self.files, &s.name, row)
    }

    /// The compiler's resolved values for a symbol, as Markdown lines.
    fn facts(&self, symbol: usize) -> Vec<String> {
        let s = &self.symbols.symbols[symbol];
        let Some(projection) = &self.projection else {
            return Vec::new();
        };
        let mut out = Vec::new();
        match self.dialect {
            Dialect::Part => {
                let index = &projection["index"];
                let named = |list: &str, key: &str| {
                    index[list]
                        .as_array()
                        .into_iter()
                        .flatten()
                        .find(|row| row[key].as_str() == Some(s.name.as_str()))
                        .cloned()
                };
                match s.kind.as_str() {
                    "input" => {
                        if let Some(row) = named("inputs", "name") {
                            if let Some(error) = row["error"].as_str() {
                                out.push(format!("**Value:** doesn't evaluate: {error}"));
                            } else if let Some(display) = row["display"].as_str() {
                                let kind = row["kind"].as_str().unwrap_or("");
                                out.push(format!("**Value:** {display} ({kind})"));
                            }
                        }
                    }
                    "let" => {
                        if let Some(row) = named("lets", "name") {
                            match (row["display"].as_str(), row["error"].as_str()) {
                                (Some(display), _) => out.push(format!("**Value:** {display}")),
                                (None, Some(error)) if row["function"].is_null() => {
                                    out.push(format!("**Value:** doesn't evaluate: {error}"))
                                }
                                _ => {}
                            }
                            if let Some(function) = row["function"].as_str() {
                                let file = row["file"]
                                    .as_str()
                                    .map(|f| format!(" in `{}`", f.trim_start_matches('/')))
                                    .unwrap_or_default();
                                out.push(format!(
                                    "**Computed by** `{function}`{file}. The Desktop runs it in the RunMat runtime when the design compiles; Properties shows the result."
                                ));
                            }
                        }
                    }
                    "feature" => {
                        if let Some(row) = named("features", "id") {
                            let status = row["status"]["status"].as_str().unwrap_or("unknown");
                            let kind = row["kind"].as_str().unwrap_or("");
                            let mut line = format!("**{kind}**, {}", status.replace('_', " "));
                            if let Some(d) = row["status"]["diagnostic"].as_u64() {
                                if let Some(message) = index["diagnostics"]
                                    .as_array()
                                    .and_then(|ds| ds.iter().find(|x| x["id"].as_u64() == Some(d)))
                                    .and_then(|x| x["message"].as_str())
                                {
                                    line.push_str(&format!(": {message}"));
                                }
                            }
                            out.push(line);
                            let refs: Vec<String> = row["references"]
                                .as_array()
                                .into_iter()
                                .flatten()
                                .map(|r| {
                                    format!(
                                        "- `{}` → {} ({})",
                                        r["param"].as_str().unwrap_or(""),
                                        r["display"].as_str().unwrap_or(""),
                                        r["status"].as_str().unwrap_or("")
                                    )
                                })
                                .collect();
                            if !refs.is_empty() {
                                out.push(format!("**References**\n{}", refs.join("\n")));
                            }
                        }
                    }
                    "region" => {
                        if let Some(row) = named("regions", "name") {
                            let count = row["entities"].as_array().map_or(0, Vec::len);
                            out.push(format!(
                                "**{} region**, {count} {}{}",
                                row["kind"].as_str().unwrap_or(""),
                                if count == 1 { "entity" } else { "entities" },
                                if row["ok"].as_bool() == Some(false) {
                                    ", doesn't resolve"
                                } else {
                                    ""
                                }
                            ));
                        }
                    }
                    "export" => {
                        if let Some(row) = named("publishes", "name") {
                            out.push(if row["ok"].as_bool() == Some(false) {
                                "**Export**, doesn't resolve".into()
                            } else {
                                "**Export**, resolves".into()
                            });
                        }
                    }
                    "output" | "part" => {
                        if let Some(row) = named("parts", "name") {
                            let mut line = "**Part**".to_string();
                            if let Some(pn) = row["part_number"].as_str() {
                                line.push_str(&format!(" {pn}"));
                            }
                            if let Some(m) = row["material"].as_str() {
                                line.push_str(&format!(", material {m}"));
                            }
                            out.push(line);
                        }
                    }
                    _ => {}
                }
            }
            Dialect::Circuit | Dialect::CircuitLayout | Dialect::Module => {
                let components = projection["components"]
                    .as_array()
                    .cloned()
                    .unwrap_or_default();
                match s.kind.as_str() {
                    "component" | "footprint" => {
                        let sheet = s.parent.map(|p| self.symbols.symbols[p].name.clone());
                        let rows: Vec<&Value> = components
                            .iter()
                            .filter(|row| {
                                if s.kind == "footprint" {
                                    return row["designator"].as_str() == Some(s.name.as_str());
                                }
                                let path = row["path"].as_str().unwrap_or("");
                                path.rsplit('/').next() == Some(s.name.as_str())
                                    && sheet
                                        .as_deref()
                                        .is_none_or(|sh| row["sheet"].as_str() == Some(sh))
                            })
                            .collect();
                        if let Some(first) = rows.first() {
                            let mut line = String::new();
                            if let Some(part) = first["part"].as_str() {
                                line.push_str(&format!("**{part}**"));
                            }
                            if let Some(value) = first["value"].as_str() {
                                line.push_str(&format!(", {value}"));
                            }
                            if let Some(d) = first["description"].as_str() {
                                line.push_str(&format!(". {d}"));
                            }
                            if !line.is_empty() {
                                out.push(line);
                            }
                            let params: Vec<String> = first["params"]
                                .as_object()
                                .into_iter()
                                .flatten()
                                .map(|(k, v)| format!("{k} = {}", v.as_str().unwrap_or("")))
                                .collect();
                            if !params.is_empty() {
                                out.push(params.join(", "));
                            }
                            let instances: Vec<String> = rows
                                .iter()
                                .map(|row| {
                                    format!(
                                        "{} ({})",
                                        row["designator"].as_str().unwrap_or(""),
                                        row["path"].as_str().unwrap_or("")
                                    )
                                })
                                .collect();
                            out.push(format!("**Instances:** {}", instances.join(", ")));
                        }
                    }
                    "net" => {
                        let nets = projection["nets"].as_array().cloned().unwrap_or_default();
                        let rows: Vec<&Value> = nets
                            .iter()
                            .filter(|row| {
                                let name = row["name"].as_str().unwrap_or("");
                                name == s.name || name.rsplit('/').next() == Some(s.name.as_str())
                            })
                            .collect();
                        for row in rows.iter().take(4) {
                            let pins: Vec<&str> = row["pins"]
                                .as_array()
                                .into_iter()
                                .flatten()
                                .filter_map(Value::as_str)
                                .collect();
                            let class = row["class"]
                                .as_str()
                                .map(|c| format!(", class {c}"))
                                .unwrap_or_default();
                            let shown: Vec<&str> = pins.iter().take(12).copied().collect();
                            out.push(format!(
                                "**{}**{class}: {} pin{} ({}{})",
                                row["name"].as_str().unwrap_or(""),
                                pins.len(),
                                if pins.len() == 1 { "" } else { "s" },
                                shown.join(", "),
                                if pins.len() > shown.len() {
                                    ", …"
                                } else {
                                    ""
                                }
                            ));
                        }
                        if rows.len() > 4 {
                            out.push(format!("and {} more instances", rows.len() - 4));
                        }
                    }
                    "net_class" => {
                        if let Some(row) = projection["net_classes"]
                            .as_array()
                            .into_iter()
                            .flatten()
                            .find(|row| row["name"].as_str() == Some(s.name.as_str()))
                        {
                            let params: Vec<String> = row["params"]
                                .as_object()
                                .into_iter()
                                .flatten()
                                .map(|(k, v)| format!("{k} = {}", v.as_str().unwrap_or("")))
                                .collect();
                            out.push(format!(
                                "**{} nets**{}",
                                row["nets"].as_u64().unwrap_or(0),
                                if params.is_empty() {
                                    String::new()
                                } else {
                                    format!(": {}", params.join(", "))
                                }
                            ));
                        }
                    }
                    "sheet" => {
                        let paths: Vec<&str> = projection["hierarchy"]
                            .as_array()
                            .into_iter()
                            .flatten()
                            .filter(|row| row["sheet"].as_str() == Some(s.name.as_str()))
                            .filter_map(|row| row["path"].as_str())
                            .collect();
                        if !paths.is_empty() {
                            out.push(format!("**Instances:** {}", paths.join(", ")));
                        }
                    }
                    _ => {}
                }
            }
            _ => {}
        }
        out
    }

    pub fn completion_items(&self, position: &Position) -> Vec<CompletionItem> {
        let source = self.source();
        let offset = position_to_offset(source, position);
        let line_start = source[..offset].rfind('\n').map_or(0, |i| i + 1);
        let before = &source[line_start..offset];
        if let Some(items) = modules::use_completions(before, self.uri.path(), source, &self.files)
        {
            return items;
        }
        if let Some(items) = self.call_completions(offset, before) {
            return items;
        }
        if self.dialect == Dialect::Module && assigned_field(before).is_none() {
            if let Some(items) = material_completions(source, offset) {
                return items;
            }
        }
        let scope = self.symbols.scope_at(offset);
        if let Some(path) = dotted_prefix(before) {
            return self.member_completions(&path, scope);
        }
        let vocabulary = highlight::dialect_vocabulary(self.dialect);
        let after_number = before
            .trim_end_matches(|c: char| c.is_alphanumeric() || c == '_')
            .trim_end()
            .ends_with(|c: char| c.is_ascii_digit());
        let mut items = Vec::new();
        if after_number {
            let mut units: Vec<&String> = vocabulary.units.iter().collect();
            units.sort();
            items.extend(units.into_iter().map(|u| CompletionItem {
                label: u.clone(),
                kind: Some(CompletionItemKind::UNIT),
                ..CompletionItem::default()
            }));
            return items;
        }
        if let Some(field) = assigned_field(before) {
            items.extend(self.value_completions(field));
        } else if self.dialect == Dialect::Circuit && component_type_slot(before) {
            // `component U1 : ` takes a library entry as its type.
            items.extend(self.value_completions("device"));
        }
        let mut words: Vec<(&String, &TokenClass)> = vocabulary.words.iter().collect();
        words.sort_by_key(|(word, _)| *word);
        items.extend(words.into_iter().map(|(word, token)| CompletionItem {
            label: word.clone(),
            kind: Some(match token.token_type {
                KEYWORD => CompletionItemKind::KEYWORD,
                FUNCTION => CompletionItemKind::FUNCTION,
                NAMESPACE => CompletionItemKind::CLASS,
                _ => CompletionItemKind::ENUM_MEMBER,
            }),
            ..CompletionItem::default()
        }));
        let circuit = matches!(
            self.dialect,
            Dialect::Circuit | Dialect::CircuitLayout | Dialect::Module
        );
        for (index, s) in self.symbols.symbols.iter().enumerate() {
            let label = if circuit {
                s.name.clone()
            } else {
                format!("{}.{}", s.kind, s.name)
            };
            if !circuit
                && s.parent
                    .is_some_and(|p| self.symbols.symbols[p].parent.is_some())
            {
                continue;
            }
            items.push(CompletionItem {
                label,
                detail: Some(s.kind.clone()),
                kind: Some(completion_kind(&s.kind)),
                documentation: self.doc_of(index).map(|doc| {
                    lsp_types::Documentation::MarkupContent(MarkupContent {
                        kind: MarkupKind::Markdown,
                        value: doc.to_string(),
                    })
                }),
                ..CompletionItem::default()
            });
        }
        items.sort_by(|a, b| a.label.cmp(&b.label));
        items.dedup_by(|a, b| a.label == b.label);
        items
    }

    /// Completions after `<path>.`: the members a reference can take there.
    fn member_completions(&self, path: &[String], scope: Option<usize>) -> Vec<CompletionItem> {
        let table = &self.symbols;
        let words = |list: &[&str], kind: CompletionItemKind| -> Vec<CompletionItem> {
            list.iter()
                .map(|w| CompletionItem {
                    label: (*w).to_string(),
                    kind: Some(kind),
                    ..CompletionItem::default()
                })
                .collect()
        };
        let named = |indices: Vec<usize>| -> Vec<CompletionItem> {
            let mut items: Vec<CompletionItem> = indices
                .into_iter()
                .map(|i| {
                    let s = &table.symbols[i];
                    CompletionItem {
                        label: s.name.clone(),
                        detail: Some(s.kind.clone()),
                        kind: Some(completion_kind(&s.kind)),
                        documentation: self.doc_of(i).map(|doc| {
                            lsp_types::Documentation::MarkupContent(MarkupContent {
                                kind: MarkupKind::Markdown,
                                value: doc.to_string(),
                            })
                        }),
                        ..CompletionItem::default()
                    }
                })
                .collect();
            items.sort_by(|a, b| a.label.cmp(&b.label));
            items.dedup_by(|a, b| a.label == b.label);
            items
        };
        let head = path[0].as_str();
        if self.dialect == Dialect::Part || self.dialect == Dialect::Assembly {
            match path {
                [_] if head == "origin" => {
                    return words(
                        &["xy", "yz", "zx", "x", "y", "z", "point"],
                        CompletionItemKind::ENUM_MEMBER,
                    )
                }
                [f, _] if f == "feature" => {
                    return words(
                        runmat_cad::syntax::refs::TOPOLOGY,
                        CompletionItemKind::PROPERTY,
                    )
                }
                [f, _, topo] if f == "feature" && (topo == "face" || topo == "edge") => {
                    let mut roles: Vec<&str> = runmat_cad::syntax::refs::ROLES
                        .iter()
                        .map(|role| role.as_str())
                        .collect();
                    roles.sort_unstable();
                    roles.dedup();
                    return words(&roles, CompletionItemKind::ENUM_MEMBER);
                }
                _ => {}
            }
        }
        if path.len() == 1 && table.has_kind(head) {
            return named(
                (0..table.symbols.len())
                    .filter(|&i| table.symbols[i].kind == head)
                    .collect(),
            );
        }
        // A path through declared names: the last one's members.
        let probe = symbols::Path {
            segments: path.iter().map(|s| (s.clone(), Span::default())).collect(),
            scope,
        };
        let mut resolved = table.resolve(self.dialect, &probe);
        if resolved.is_empty() && path.len() == 1 {
            // `s1.` in a part: the sketch's entities (a bare name only resolves once dotted).
            resolved.extend(
                table
                    .lookup(None, head, scope)
                    .map(|s| (s, Span::default())),
            );
        }
        if let Some(&(last, _)) = resolved.last() {
            let consumed = resolved.len() + usize::from(table.has_kind(head) && path.len() >= 2);
            if consumed == path.len() {
                let children: Vec<usize> = table.children(last).collect();
                if !children.is_empty() {
                    return named(children);
                }
                if let Some(pins) = self.pins_of(last) {
                    return words(
                        &pins.iter().map(String::as_str).collect::<Vec<_>>(),
                        CompletionItemKind::FIELD,
                    );
                }
            }
        }
        Vec::new()
    }

    /// A component's pins, from the compiled netlist (`U.A.IN+` takes `A`, then `IN+`).
    fn pins_of(&self, symbol: usize) -> Option<Vec<String>> {
        let s = &self.symbols.symbols[symbol];
        if s.kind != "component" {
            return None;
        }
        let nets = self.projection.as_ref()?["nets"].as_array()?.clone();
        let components = self.projection.as_ref()?["components"].as_array()?.clone();
        let designators: Vec<String> = components
            .iter()
            .filter(|row| {
                row["path"]
                    .as_str()
                    .is_some_and(|p| p.rsplit('/').next() == Some(s.name.as_str()))
            })
            .filter_map(|row| row["designator"].as_str().map(str::to_string))
            .collect();
        let mut pins: Vec<String> = nets
            .iter()
            .flat_map(|row| row["pins"].as_array().cloned().unwrap_or_default())
            .filter_map(|pin| {
                let pin = pin.as_str()?;
                let (designator, name) = pin.split_once('.')?;
                designators
                    .iter()
                    .any(|d| d == designator)
                    .then(|| name.to_string())
            })
            .collect();
        pins.sort();
        pins.dedup();
        (!pins.is_empty()).then_some(pins)
    }

    /// Values for `<field> = `: library parts for `device` (and a component's type), packages for `package`, nets for `class`'s
    /// kin, sheets for `sheet`.
    fn value_completions(&self, field: &str) -> Vec<CompletionItem> {
        let item = |label: String, detail: &str, kind: CompletionItemKind| CompletionItem {
            label,
            detail: Some(detail.to_string()),
            kind: Some(kind),
            ..CompletionItem::default()
        };
        // The compile's pool: the standard library, declared parts and `use` libraries.
        let pool = || {
            self.pool()
                .unwrap_or_else(runmat_circuit::fixture::standard_pool)
        };
        match (self.dialect, field) {
            (Dialect::Circuit, "device") => {
                let pool = pool();
                pool.parts
                    .values()
                    .map(|p| item(p.mpn.clone(), &p.description, CompletionItemKind::CONSTANT))
                    .collect()
            }
            (Dialect::CircuitLayout, "package") => {
                let pool = pool();
                let mut items: Vec<CompletionItem> = pool
                    .packages
                    .values()
                    .map(|p| item(p.name.clone(), &p.description, CompletionItemKind::CONSTANT))
                    .collect();
                items.extend(
                    self.symbols
                        .symbols
                        .iter()
                        .filter(|s| s.kind == "package")
                        .map(|s| item(s.name.clone(), "package", CompletionItemKind::CONSTANT)),
                );
                items
            }
            (_, "class") => self.kind_items("net_class"),
            (_, "sheet") => self.kind_items("sheet"),
            (_, "members") => self.kind_items("footprint"),
            (Dialect::CircuitLayout, "net") => self.kind_items("net"),
            _ => Vec::new(),
        }
    }

    fn kind_items(&self, kind: &str) -> Vec<CompletionItem> {
        self.symbols
            .symbols
            .iter()
            .filter(|s| s.kind == kind)
            .map(|s| CompletionItem {
                label: s.name.clone(),
                detail: Some(kind.to_string()),
                kind: Some(completion_kind(kind)),
                ..CompletionItem::default()
            })
            .collect()
    }
}

/// The dotted path before the cursor when it ends in `.`, or a member being typed after one
/// (`feature.body.fa` → `feature`, `body`).
fn dotted_prefix(before: &str) -> Option<Vec<String>> {
    let tail_start = before
        .char_indices()
        .rev()
        .find(|(_, c)| !(c.is_alphanumeric() || matches!(c, '_' | '.' | '+' | '-')))
        .map_or(0, |(i, c)| i + c.len_utf8());
    let tail = &before[tail_start..];
    let (path, _partial) = tail.rsplit_once('.')?;
    if path.is_empty() || path.starts_with(|c: char| c.is_ascii_digit()) {
        return None;
    }
    let segments: Vec<String> = path.split('.').map(str::to_string).collect();
    (!segments.iter().any(String::is_empty)).then_some(segments)
}

/// The field a value is being written for (`part = ` → `part`).
fn assigned_field(before: &str) -> Option<&str> {
    let trimmed = before.trim_end_matches(|c: char| c.is_alphanumeric() || matches!(c, '_' | '-'));
    let trimmed = trimmed
        .trim_end()
        .trim_end_matches(['[', ',', ' '])
        .trim_end();
    let head = trimmed.strip_suffix('=')?.trim_end();
    let start = head
        .char_indices()
        .rev()
        .find(|(_, c)| !(c.is_alphanumeric() || *c == '_'))
        .map_or(0, |(i, c)| i + c.len_utf8());
    let field = &head[start..];
    (!field.is_empty()).then_some(field)
}

fn is_identifier(text: &str) -> bool {
    let mut chars = text.chars();
    chars
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// The Monaco language id a hover's code fence names (`design-language.ts`), so it colors.
fn fence(dialect: Dialect) -> &'static str {
    match dialect {
        Dialect::Part => "runmat-part",
        Dialect::Assembly => "runmat-assembly",
        Dialect::Drawing => "runmat-drawing",
        Dialect::Circuit => "runmat-circuit",
        Dialect::CircuitLayout => "runmat-circuit-layout",
        Dialect::Module => "runmat-module",
        // `.fea` files open in the `.m` language (`file-language.ts`).
        Dialect::Fea => "runmat",
    }
}

fn source_label(dialect: Dialect) -> &'static str {
    match dialect {
        Dialect::Circuit | Dialect::CircuitLayout | Dialect::Module => "runmat-circuit",
        _ => "runmat-cad",
    }
}

fn symbol_kind(kind: &str) -> SymbolKind {
    match kind {
        "part" | "assembly" | "drawing" | "circuit" | "layout" => SymbolKind::MODULE,
        "sheet" | "package" | "stackup" => SymbolKind::CLASS,
        "feature" | "feature_def" => SymbolKind::FUNCTION,
        "sketch" | "region" | "room" => SymbolKind::NAMESPACE,
        "input" | "let" | "property" | "param" => SymbolKind::VARIABLE,
        "net" | "bus" | "port" => SymbolKind::FIELD,
        "net_class" | "component_class" | "material" => SymbolKind::STRUCT,
        "component" | "footprint" | "instance" | "occurrence" => SymbolKind::OBJECT,
        "configuration" | "variant" => SymbolKind::ENUM,
        "export" | "output" => SymbolKind::INTERFACE,
        _ => SymbolKind::CONSTANT,
    }
}

fn completion_kind(kind: &str) -> CompletionItemKind {
    match symbol_kind(kind) {
        SymbolKind::MODULE => CompletionItemKind::MODULE,
        SymbolKind::CLASS => CompletionItemKind::CLASS,
        SymbolKind::FUNCTION => CompletionItemKind::FUNCTION,
        SymbolKind::VARIABLE => CompletionItemKind::VARIABLE,
        SymbolKind::FIELD => CompletionItemKind::FIELD,
        SymbolKind::STRUCT => CompletionItemKind::STRUCT,
        SymbolKind::ENUM => CompletionItemKind::ENUM,
        SymbolKind::INTERFACE => CompletionItemKind::INTERFACE,
        _ => CompletionItemKind::REFERENCE,
    }
}

/// Every token's class: the grammar's, then declared names and their uses from the table.
fn classify(syntax: &SourceSyntax, table: Option<&SymbolTable>) -> Vec<(Span, TokenClass)> {
    let source = syntax.source();
    let vocabulary = highlight::dialect_vocabulary(syntax.dialect);
    let mut out: Vec<(Span, TokenClass)> =
        highlight::classify_with(vocabulary, source, &syntax.tokens.tokens)
            .into_iter()
            .map(|(token, token_class)| (token.span, token_class))
            .collect();
    let Some(table) = table else {
        return out;
    };
    let mut marks: BTreeMap<usize, (Span, TokenClass)> = BTreeMap::new();
    for s in &table.symbols {
        marks.insert(
            s.name_span.start,
            (s.name_span, class(VARIABLE, DECLARATION)),
        );
    }
    for o in &table.occurrences {
        marks
            .entry(o.span.start)
            .or_insert((o.span, class(VARIABLE, 0)));
    }
    // A mark replaces the token it starts (a quoted name's mark sits inside its string token).
    for entry in out.iter_mut() {
        if let Some((span, mark)) = marks.get(&entry.0.start) {
            if span.end == entry.0.end {
                entry.1 = *mark;
            }
        }
    }
    let mut extra: Vec<(Span, TokenClass)> = Vec::new();
    for (span, mark) in marks.values() {
        if !out
            .iter()
            .any(|(s, _)| s.start == span.start && s.end == span.end)
        {
            extra.push((*span, *mark));
        }
    }
    if !extra.is_empty() {
        // Split string tokens around names inside them so tokens never overlap.
        let mut split = Vec::with_capacity(out.len() + extra.len() * 2);
        for (span, token_class) in out {
            let inside: Vec<&(Span, TokenClass)> = extra
                .iter()
                .filter(|(e, _)| e.start >= span.start && e.end <= span.end)
                .collect();
            if inside.is_empty() {
                split.push((span, token_class));
                continue;
            }
            let mut at = span.start;
            for (e, mark) in inside {
                if e.start > at {
                    split.push((
                        Span {
                            start: at,
                            end: e.start,
                        },
                        token_class,
                    ));
                }
                split.push((*e, *mark));
                at = e.end;
            }
            if at < span.end {
                split.push((
                    Span {
                        start: at,
                        end: span.end,
                    },
                    token_class,
                ));
            }
        }
        out = split;
    }
    out
}

fn encode(source: &str, tokens: Vec<(Span, TokenClass)>) -> SemanticTokens {
    let mut data = Vec::with_capacity(tokens.len());
    let mut previous = Position::new(0, 0);
    let mut first = true;
    for (span, token_class) in tokens {
        // A token spanning lines (a block comment, a long string) is sent line by line.
        let text = source.get(span.start..span.end).unwrap_or("");
        let mut start = span.start;
        for piece in text.split_inclusive('\n') {
            let content = piece.trim_end_matches(['\n', '\r']);
            if !content.is_empty() {
                let position = offset_to_position(source, start);
                let delta_line = if first {
                    position.line
                } else {
                    position.line - previous.line
                };
                let delta_start = if first || delta_line > 0 {
                    position.character
                } else {
                    position.character - previous.character
                };
                data.push(SemanticToken {
                    delta_line,
                    delta_start,
                    length: content.encode_utf16().count() as u32,
                    token_type: token_class.token_type,
                    token_modifiers_bitset: token_class.modifiers,
                });
                previous = position;
                first = false;
            }
            start += piece.len();
        }
    }
    SemanticTokens {
        result_id: None,
        data,
    }
}

/// The cursor sits in a component's type slot: `component U1 : ` or `component U1 : "LDO`.
fn component_type_slot(before: &str) -> bool {
    let line = before.trim_start();
    let Some(rest) = line.strip_prefix("component ") else {
        return false;
    };
    let Some((name, ty)) = rest.split_once(':') else {
        return false;
    };
    !name.trim().is_empty() && !name.contains('=') && !ty.contains('=')
}

/// Inside a module's `material … = { … }`: its fields and groups, or inside a group record the
/// group's properties, from the property registry.
fn material_completions(source: &str, offset: usize) -> Option<Vec<CompletionItem>> {
    use runmat_types::physical::materials::properties::{
        group_properties, MATERIAL_FIELDS, MATERIAL_GROUPS,
    };
    let module = runmat_language::shared::read_module(source);
    let decl = module.declarations.iter().find(|d| {
        d.kind == runmat_language::shared::SharedKind::Material
            && d.span.start <= offset
            && offset <= d.span.end
    })?;
    // The record keys open at the cursor: `material oak = {` opens "", `elastic = {` its group.
    let mut open: Vec<String> = Vec::new();
    let text = source.get(decl.span.start..offset)?;
    let mut last_key = String::new();
    let mut word = String::new();
    for c in text.chars() {
        if c.is_alphanumeric() || c == '_' {
            word.push(c);
            continue;
        }
        if !word.is_empty() {
            last_key = std::mem::take(&mut word);
        }
        match c {
            '{' => open.push(std::mem::take(&mut last_key)),
            '}' => {
                open.pop();
            }
            _ => {}
        }
    }
    let item = |label: &str, detail: &str, kind| CompletionItem {
        label: label.to_string(),
        detail: Some(detail.to_string()),
        kind: Some(kind),
        ..CompletionItem::default()
    };
    match open.as_slice() {
        [_] => {
            let mut items: Vec<CompletionItem> = group_properties(None)
                .map(|p| item(p.name, p.summary, CompletionItemKind::PROPERTY))
                .collect();
            items.extend(
                MATERIAL_GROUPS
                    .iter()
                    .map(|(g, d)| item(g, d, CompletionItemKind::MODULE)),
            );
            items.extend(
                MATERIAL_FIELDS
                    .iter()
                    .map(|(f, d)| item(f, d, CompletionItemKind::FIELD)),
            );
            Some(items)
        }
        [_, group] => Some(
            group_properties(Some(group.as_str()))
                .map(|p| item(p.name, p.summary, CompletionItemKind::PROPERTY))
                .collect(),
        ),
        _ => None,
    }
}
