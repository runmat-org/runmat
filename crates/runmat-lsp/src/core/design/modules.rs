//! Designs a file names by symbol, resolved through the folder scope (report 12 §3.8):
//! go-to-definition on `use part seat_frame as seat` or on `seat_frame` in
//! `import { seat_frame } from "./seat_frame.part"` opens the declaration in whichever file
//! holds it, and hover says where the name resolved from.

use runmat_language::semantic::workspace_path;
use std::collections::BTreeMap;

use runmat_language::ast::{Import, UseDeclaration, UseSource};
use runmat_language::tree::NodeKind;
use runmat_language::SourceSyntax;
use runmat_types::Span;

use super::super::position::offset_to_position;
use super::symbols::SymbolTable;
use super::DesignFiles;

/// Where a `use` line's design resolved.
#[derive(Clone, Debug, PartialEq)]
pub struct Resolved {
    pub kind: String,
    pub name: String,
    pub file: String,
    /// The module as written (`./cabin`, `hardware`), `None` for the file's own folder.
    pub from: Option<String>,
    /// The declaration's name in `file`, when its text is at hand.
    pub at: Option<lsp_types::Range>,
    /// What a module declaration holds, as Markdown lines for hover (a material's properties).
    pub detail: Vec<String>,
}

impl Resolved {
    /// "resolved from: …" for hover.
    pub fn origin(&self) -> String {
        let place = match &self.from {
            None => "this folder".to_string(),
            Some(f) if workspace_path::is_file_path(f) => format!("file `{f}`"),
            Some(f) if f.starts_with('.') || workspace_path::host_root_len(f) > 0 => {
                format!("folder `{f}`")
            }
            Some(f) => format!(
                "`{f}` (a folder alias or `+{}` package)",
                f.replace('.', "/+")
            ),
        };
        format!(
            "`{} {}` resolved from {place}: `{}`",
            self.kind, self.name, self.file
        )
    }
}

/// The `kind name` a `use` line names, with the folder, package or design file it is in.
fn named(u: &UseDeclaration) -> Option<(String, String, Option<String>)> {
    match (u.symbol(), u.source()) {
        (Some((k, n)), Some(UseSource::Path(p))) => {
            let p = if p.starts_with('.') || workspace_path::host_root_len(&p) > 0 {
                p
            } else {
                format!("./{p}")
            };
            Some((k.text(), n.text(), Some(p)))
        }
        (Some((k, n)), Some(UseSource::Package(s))) => {
            Some((k.text(), n.text(), Some(s.join("."))))
        }
        (Some((k, n)), None) => Some((k.text(), n.text(), None)),
        (None, Some(UseSource::Package(s))) if s.len() == 3 => {
            Some((s[1].clone(), s[2].clone(), Some(s[0].clone())))
        }
        _ => None,
    }
}

/// One name an `import { … }` line brings in: its kind when the path says it (`""` for a
/// folder), its declared name and where that is written, its local name's span and the path.
struct Imported {
    kind: String,
    name: String,
    name_at: (usize, usize),
    local_at: Span,
    /// Whether the line gives the name a local alias (`import { a as b }`).
    aliased: bool,
    from: String,
}

/// Every name the file's `import { … }` lines bring in.
fn imported(syntax: &SourceSyntax) -> Vec<Imported> {
    let mut out = Vec::new();
    for node in syntax.syntax().descendants() {
        if node.kind() != NodeKind::Import {
            continue;
        }
        let Some(import) = Import::cast(node.clone()) else {
            continue;
        };
        let Some(from) = import.path() else { continue };
        let kind = runmat_language::document::kind_of_path(&from)
            .unwrap_or_default()
            .to_string();
        for spec in import.specs() {
            let span = spec.name.span();
            let local_at = spec.alias.as_ref().map_or(span, |alias| alias.span());
            out.push(Imported {
                kind: kind.clone(),
                name: spec.name.text(),
                name_at: (span.start, span.end),
                local_at,
                aliased: spec.alias.is_some(),
                from: from.clone(),
            });
        }
    }
    out
}

/// The byte range of `kind name` declared in `text`.
fn declaration_at(text: &str, kind: &str, name: &str) -> Option<(usize, usize)> {
    for pattern in [format!("{kind} {name} "), format!("output {name} ")] {
        if let Some(i) = text.find(&pattern) {
            let start = i + pattern.len() - name.len() - 1;
            return Some((start, start + name.len()));
        }
    }
    None
}

/// A name imported from a `.module`: the shared declaration it names, with a material's
/// properties (its `extends` chain applied) for hover.
fn shared_declaration(
    scope: &runmat_cad::modules::ModuleScope,
    path: &str,
    i: &Imported,
) -> Option<Resolved> {
    use runmat_language::shared::{resolve, SharedKind};
    let item = runmat_language::document::UseItem {
        symbol: Some((String::new(), i.name.clone())),
        from: i.from.clone(),
        alias: None,
        revision: None,
        span: Span::default(),
    };
    let found = resolve::import_target(scope, path, &item)?.ok()?;
    let module_text = scope.module_texts.get(&found.file);
    let decl = found.decl.as_ref();
    let at = module_text.zip(decl).map(|(t, d)| {
        lsp_types::Range::new(
            offset_to_position(t, d.name_span.start),
            offset_to_position(t, d.name_span.end),
        )
    });
    let mut detail = Vec::new();
    if let Some(d) = decl {
        if d.kind == SharedKind::Material {
            if let Ok(m) = resolve::material(scope, &found.file, &found.name) {
                // Its own `///` comment, else the one of the material it extends.
                if let Some(doc) = &m.doc {
                    detail.push(doc.clone());
                }
                if m.chain.len() > 1 {
                    detail.push(format!("extends {}", m.chain[1..].join(" → ")));
                }
                detail.extend(m.summary_lines());
            }
        } else {
            if let Some(doc) = &d.doc {
                detail.push(doc.clone());
            }
            detail.push(runmat_language::shared::print_declaration(d));
        }
    }
    Some(Resolved {
        kind: decl.map_or("entry", |d| d.kind.word()).to_string(),
        name: found.name,
        file: found.file,
        from: Some(i.from.clone()),
        at,
        detail,
    })
}

/// Each `use` symbol of the table that names a design by symbol, resolved.
pub fn resolve_uses(
    syntax: &SourceSyntax,
    table: &SymbolTable,
    path: &str,
    text: &str,
    files: &DesignFiles,
) -> BTreeMap<usize, Resolved> {
    let mut out = BTreeMap::new();
    let mut scope = None;
    for i in imported(syntax) {
        let Some(index) = table.symbols.iter().position(|s| s.name_span == i.local_at) else {
            continue;
        };
        let scope = scope.get_or_insert_with(|| super::compile::module_scope(path, text, files));
        if let Some(found) = shared_declaration(scope, path, &i) {
            out.insert(index, found);
            continue;
        }
        let from = Some(i.from.as_str());
        let kind = match i.kind.as_str() {
            "" => match scope.kind_of(path, &i.name, from) {
                Ok(kind) => kind,
                Err(_) => continue,
            },
            kind => kind.to_string(),
        };
        if let Ok(file) = scope.locate(path, &kind, &i.name, from) {
            let at = files.get(&file).and_then(|t| {
                let (start, end) = declaration_at(t, &kind, &i.name)?;
                Some(lsp_types::Range::new(
                    offset_to_position(t, start),
                    offset_to_position(t, end),
                ))
            });
            out.insert(
                index,
                Resolved {
                    kind,
                    name: i.name,
                    file,
                    from: Some(i.from),
                    at,
                    detail: Vec::new(),
                },
            );
        }
    }
    for node in syntax.syntax().descendants() {
        if node.kind() != NodeKind::UseDeclaration {
            continue;
        }
        let Some(u) = UseDeclaration::cast(node.clone()) else {
            continue;
        };
        let Some((kind, name, from)) = named(&u) else {
            continue;
        };
        let span = node.trimmed_span();
        let Some(index) = table.symbols.iter().position(|s| s.span == span) else {
            continue;
        };
        let scope = scope.get_or_insert_with(|| super::compile::module_scope(path, text, files));
        if let Ok(file) = scope.locate(path, &kind, &name, from.as_deref()) {
            let at = files.get(&file).and_then(|t| {
                let (start, end) = declaration_at(t, &kind, &name)?;
                Some(lsp_types::Range::new(
                    offset_to_position(t, start),
                    offset_to_position(t, end),
                ))
            });
            out.insert(
                index,
                Resolved {
                    kind,
                    name,
                    file,
                    from,
                    at,
                    detail: Vec::new(),
                },
            );
        }
    }
    out
}

/// The span of `name` in a `use <kind> <name> …` line (or a `<alias>.<kind>.<name>` one).
fn name_span(u: &UseDeclaration, source: &str, kind: &str, name: &str) -> Option<(usize, usize)> {
    let span = u.syntax().trimmed_span();
    let line = source.get(span.start..span.end)?;
    for pattern in [format!("{kind} {name}"), format!(".{kind}.{name}")] {
        if let Some(i) = line.find(&pattern) {
            let start = span.start + i + pattern.len() - name.len();
            return Some((start, start + name.len()));
        }
    }
    None
}

/// Each design file's spans naming the design `kind name` that `file` declares: its declaration
/// in `file`, and every `use` line of the other files that resolves to it, through their folder
/// scopes (report 12 §3.8: a rename follows the resolver, across folders).
pub fn design_references(
    kind: &str,
    name: &str,
    file: &str,
    files: &DesignFiles,
) -> BTreeMap<String, Vec<DesignReference>> {
    let mut out: BTreeMap<String, Vec<DesignReference>> = BTreeMap::new();
    if let Some(text) = files.get(file) {
        if let Some((start, end)) = declaration_at(text, kind, name) {
            out.entry(file.to_string())
                .or_default()
                .push(DesignReference {
                    start,
                    end,
                    keeps_local: None,
                });
        }
    }
    let scope = runmat_cad::modules::ModuleScope::from_files(
        files.iter().map(|(p, t)| (p.as_str(), t.as_str())),
    );
    for (path, text) in files {
        let Some(dialect) = runmat_language::Dialect::for_path(path) else {
            continue;
        };
        let syntax = runmat_language::parse_source(dialect, text);
        for i in imported(&syntax) {
            let kind_matches = i.kind.is_empty() || i.kind == kind;
            if kind_matches
                && i.name == name
                && scope.locate(path, kind, &i.name, Some(&i.from)).as_deref() == Ok(file)
            {
                // An import without an alias keeps the file's local name, so the file's other
                // references to it stay as written: `import { seat_base as seat_frame }`.
                out.entry(path.clone()).or_default().push(DesignReference {
                    start: i.name_at.0,
                    end: i.name_at.1,
                    keeps_local: (!i.aliased).then(|| i.name.clone()),
                });
            }
        }
        for node in syntax.syntax().descendants() {
            if node.kind() != NodeKind::UseDeclaration {
                continue;
            }
            let Some(u) = UseDeclaration::cast(node.clone()) else {
                continue;
            };
            let Some((k, n, from)) = named(&u) else {
                continue;
            };
            if k != kind
                || n != name
                || scope.locate(path, &k, &n, from.as_deref()).as_deref() != Ok(file)
            {
                continue;
            }
            if let Some((start, end)) = name_span(&u, text, &k, &n) {
                out.entry(path.clone()).or_default().push(DesignReference {
                    start,
                    end,
                    keeps_local: None,
                });
            }
        }
    }
    out
}

/// Where a design's name is written, for a rename.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DesignReference {
    pub start: usize,
    pub end: usize,
    /// The local name an unaliased import keeps: the rename writes `<new> as <local>`.
    pub keeps_local: Option<String>,
}

/// The design `(kind, name, file)` the cursor at `offset` names: the design name on a `use`
/// line, or this file's own declaration name.
pub fn design_at(
    syntax: &SourceSyntax,
    path: &str,
    text: &str,
    files: &DesignFiles,
    offset: usize,
) -> Option<(String, String, String)> {
    for i in imported(syntax) {
        if offset < i.name_at.0 || offset > i.name_at.1 {
            continue;
        }
        let scope = super::compile::module_scope(path, text, files);
        let from = Some(i.from.as_str());
        let kind = match i.kind.as_str() {
            "" => scope.kind_of(path, &i.name, from).ok()?,
            kind => kind.to_string(),
        };
        let file = scope.locate(path, &kind, &i.name, from).ok()?;
        return Some((kind, i.name, file));
    }
    for node in syntax.syntax().descendants() {
        if node.kind() != NodeKind::UseDeclaration {
            continue;
        }
        let span = node.trimmed_span();
        if offset < span.start || offset > span.end {
            continue;
        }
        let u = UseDeclaration::cast(node.clone())?;
        let (kind, name, from) = named(&u)?;
        let (start, end) = name_span(&u, text, &kind, &name)?;
        if offset < start || offset > end {
            return None;
        }
        let scope = super::compile::module_scope(path, text, files);
        let file = scope.locate(path, &kind, &name, from.as_deref()).ok()?;
        return Some((kind, name, file));
    }
    let kind = workspace_path::kind_of_file(path)?;
    for (k, n) in runmat_cad::modules::scan(path, text).declarations {
        if let Some((start, end)) = declaration_at(text, &k, &n) {
            if k == kind && start <= offset && offset <= end {
                return Some((k, n, path.to_string()));
            }
        }
    }
    None
}

/// Completions on an `import` line: inside `import { `, the designs in this folder; after
/// `from "`, the other folders as this file names them.
pub fn use_completions(
    before: &str,
    path: &str,
    text: &str,
    files: &DesignFiles,
) -> Option<Vec<lsp_types::CompletionItem>> {
    let t = before.trim_start();
    let rest = t.strip_prefix("import ")?;
    let scope = super::compile::module_scope(path, text, files);
    let folder = workspace_path::folder_of(path).to_string();
    let item = |label: String, detail: String, kind| lsp_types::CompletionItem {
        label,
        detail: Some(detail),
        kind: Some(kind),
        ..Default::default()
    };
    if let Some((_, partial)) = rest.split_once("} from ") {
        if !partial.starts_with('"') {
            return None;
        }
        let mut out = Vec::new();
        for (f, row) in &scope.scope.folders {
            if *f == folder || row.declarations.is_empty() {
                continue;
            }
            let Some(module) = runmat_cad::modules::module_text(path, &format!("{f}/_")) else {
                continue;
            };
            if module.starts_with('.') {
                out.push(item(
                    module,
                    f.clone(),
                    lsp_types::CompletionItemKind::FOLDER,
                ));
            }
        }
        return Some(out);
    }
    let specs = rest.strip_prefix('{')?;
    if specs.contains('}') {
        return None;
    }
    let partial = specs.rsplit(',').next().unwrap_or_default().trim();
    if partial.contains(' ') {
        return None;
    }
    let row = scope.scope.folders.get(&folder)?;
    Some(
        row.declarations
            .iter()
            .filter(|((_, n), _)| n.starts_with(partial))
            .map(|((k, n), files)| {
                item(
                    n.clone(),
                    format!(
                        "{k} in {}",
                        files.first().map(|f| f.0.clone()).unwrap_or_default()
                    ),
                    lsp_types::CompletionItemKind::MODULE,
                )
            })
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_folder_on_a_drive_is_a_folder_in_the_hover() {
        let resolved = |from: &str| Resolved {
            kind: "part".into(),
            name: "seat".into(),
            file: "C:/parts/seat.part".into(),
            from: Some(from.into()),
            at: None,
            detail: Vec::new(),
        };
        for folder in ["C:/parts", "//server/share/parts", "/parts", "./parts"] {
            let line = resolved(folder).origin();
            assert!(line.contains(&format!("folder `{folder}`")), "{line}");
        }
        assert!(resolved("hardware").origin().contains("a folder alias"));
    }
}
