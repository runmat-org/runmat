//! `import * as arm from "arm.part"` and `import { oak } from "lib/shop.module"` in `.m` code, in
//! the editor: hover, completion, go to definition and diagnostics.
//!
//! Each import line is read on its own, so the rest of a script may be mid-edit. Names resolve
//! through [`runmat_cad::m_import`], the resolution the runtime uses (`//` paths from the project
//! root included), against open documents first and then the project filesystem. The browser server
//! reads no disk: the host supplies the files [`dependencies`] lists.

use std::collections::BTreeMap;

use lsp_types::{
    CompletionItem, CompletionItemKind, Diagnostic, DiagnosticSeverity, Hover, HoverContents,
    Location, MarkupContent, MarkupKind, NumberOrString, Position, Range,
};
use runmat_cad::m_import::{self, Export, MValue};
use runmat_language::shared::resolve::ModuleFiles;
use runmat_parser::{ImportFromNames, Stmt};

use crate::core::position::{offset_to_position, position_to_offset};
use crate::core::workspace::path_to_uri;

/// Open documents by path, then the filesystem pinned to the blocking worker.
pub struct ImportFiles<'a> {
    pub open: &'a BTreeMap<String, String>,
}

impl ModuleFiles for ImportFiles<'_> {
    fn text(&self, path: &str) -> Option<String> {
        if let Some(text) = self.open.get(path) {
            return Some(text.clone());
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            futures::executor::block_on(runmat_filesystem::read_to_string_async(path)).ok()
        }
        #[cfg(target_arch = "wasm32")]
        {
            None
        }
    }
}

/// `(name, local, name range, local range)` of one name in `{ wall_t as t }`.
pub type ImportedName = (String, String, (usize, usize), (usize, usize));

/// One `import … from "…"` line, with byte ranges in the document.
#[derive(Clone, Debug, PartialEq)]
pub struct ImportLine {
    pub from: String,
    pub from_range: (usize, usize),
    /// `* as arm`: the alias and its range.
    pub namespace: Option<(String, (usize, usize))>,
    /// `{ wall_t as t }`: each name imported.
    pub names: Vec<ImportedName>,
    /// Selected fields of a local copy, in order.
    selection: Vec<String>,
    /// The whole line.
    pub range: (usize, usize),
}

/// The import lines of `text` that parse.
pub fn import_lines(text: &str) -> Vec<ImportLine> {
    let mut out = Vec::new();
    let mut start = 0;
    for line in text.split_inclusive('\n') {
        let offset = start;
        start += line.len();
        let trimmed = line.trim_start();
        if !trimmed.starts_with("import") || !trimmed.contains("from") {
            continue;
        }
        let Ok(program) = runmat_parser::parse(line) else {
            continue;
        };
        let Some(Stmt::ImportFrom {
            from,
            from_span,
            names,
            span,
        }) = program.body.into_iter().next()
        else {
            continue;
        };
        let at = |s: runmat_parser::Span| (offset + s.start, offset + s.end);
        let (namespace, names) = match names {
            ImportFromNames::Namespace { alias, alias_span } => {
                (Some((alias, at(alias_span))), Vec::new())
            }
            ImportFromNames::Named(list) => (
                None,
                list.into_iter()
                    .map(|n| {
                        let local = n.local().to_string();
                        let local_range = n.alias.as_ref().map_or(at(n.name_span), |(_, s)| at(*s));
                        (n.name, local, at(n.name_span), local_range)
                    })
                    .collect(),
            ),
        };
        out.push(ImportLine {
            from,
            from_range: at(from_span),
            namespace,
            names,
            range: at(span),
            selection: Vec::new(),
        });
    }
    out
}

/// The identifier around `offset` and the dotted names before it (`arm.inputs.length` with the
/// cursor on `length` gives `["arm", "inputs", "length"]`), with the last name's range.
fn chain_at(text: &str, offset: usize) -> Option<(Vec<String>, (usize, usize))> {
    let bytes = text.as_bytes();
    let is_ident = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let offset = offset.min(bytes.len());
    let mut start = offset;
    while start > 0 && is_ident(bytes[start - 1]) {
        start -= 1;
    }
    let mut end = offset;
    while end < bytes.len() && is_ident(bytes[end]) {
        end += 1;
    }
    let mut chain = vec![text[start..end].to_string()];
    let mut at = start;
    while at > 0 && bytes[at - 1] == b'.' {
        let mut end = at - 1;
        // A scalar index selects an element with the same member schema.
        if end > 0 && bytes[end - 1] == b')' {
            let before = &text[..end - 1];
            let Some(open) = before.rfind('(') else { break };
            let index = before[open + 1..].trim();
            if index.is_empty() || !index.bytes().all(is_ident) {
                break;
            }
            end = open;
        }
        let mut s = end;
        while s > 0 && is_ident(bytes[s - 1]) {
            s -= 1;
        }
        if s == end {
            break;
        }
        chain.insert(0, text[s..end].to_string());
        at = s;
    }
    Some((chain, (start, end)))
}

fn contains(range: (usize, usize), offset: usize) -> bool {
    range.0 <= offset && offset <= range.1
}

/// What a dotted name under the cursor refers to.
enum Target {
    /// A whole imported file.
    File { from: String, path: String },
    /// One name the file offers.
    Name(Export),
    /// A field of a value (a material property): the export and the path into its value.
    Field(Export, Vec<String>),
}

fn group_export(exports: &[Export], rest: &[String]) -> Option<Export> {
    let kind = match rest.first()?.as_str() {
        "inputs" => "input",
        "materials" => "material",
        "published" => "publish",
        _ => return None,
    };
    let name = rest.get(1)?;
    exports
        .iter()
        .find(|e| e.kind == kind && &e.name == name)
        .cloned()
}

fn after_index(tokens: &[runmat_lexer::SpannedToken], at: usize) -> usize {
    if let Some([open, index, close]) = tokens.get(at..at + 3) {
        if open.lexeme == "("
            && close.lexeme == ")"
            && (index.token.can_be_identifier() || index.lexeme.parse::<usize>().is_ok())
        {
            return at + 3;
        }
    }
    at
}

// Propagate the receiver of a value copy or a run through a script, including loop bodies.
fn bindings(text: &str, offset: usize) -> Vec<ImportLine> {
    let mut lines = import_lines(text);
    lines.retain(|line| line.range.0 <= offset);
    let tokens = runmat_lexer::tokenize_detailed(&text[..offset]);
    for (i, t) in tokens.windows(3).enumerate() {
        if t[1].lexeme != "="
            || !t[0].token.can_be_identifier()
            || (i > 0 && tokens[i - 1].lexeme == ".")
        {
            continue;
        }
        let run = t[2].lexeme == "design_run";
        let Some(src) = tokens.get(if run { i + 4 } else { i + 2 }) else {
            continue;
        };
        let dst = &t[0].lexeme;
        let Some(mut line) = lines
            .iter()
            .rev()
            .find(|l| l.range.1 < t[0].start && bound(l, &src.lexeme))
            .cloned()
        else {
            continue;
        };
        if let Some((n, _)) = &mut line.namespace {
            n.clone_from(dst)
        }
        line.names.retain(|(_, n, ..)| n == &src.lexeme);
        for (_, n, ..) in &mut line.names {
            n.clone_from(dst)
        }
        if !run {
            let mut j = i + 3;
            while tokens.get(j).is_some_and(|t| t.lexeme == ".") {
                let Some(field) = tokens.get(j + 1).filter(|t| t.token.can_be_identifier()) else {
                    break;
                };
                line.selection.push(field.lexeme.clone());
                j += 2;
                j = after_index(&tokens, j);
            }
            if tokens.get(j).is_some_and(|t| {
                t.start < offset
                    && !matches!(t.lexeme.as_str(), ";" | "," | "\n")
                    && !text[tokens[j - 1].end..t.start].contains('\n')
            }) {
                continue;
            }
        }
        line.range = (t[0].start, t[0].end);
        lines.push(line);
    }
    lines
}

fn bound(line: &ImportLine, name: &str) -> bool {
    line.namespace.as_ref().is_some_and(|(n, _)| n == name)
        || line.names.iter().any(|(_, n, ..)| n == name)
}

fn resolve_chain(
    lines: &[ImportLine],
    chain: &[String],
    importer: &str,
    files: &dyn ModuleFiles,
) -> Option<Target> {
    let first = chain.first()?;
    for line in lines.iter().rev() {
        if !bound(line, first) {
            continue;
        }
        let expanded;
        let chain = if line.selection.is_empty() {
            chain
        } else {
            expanded = chain[..1]
                .iter()
                .chain(&line.selection)
                .chain(&chain[1..])
                .cloned()
                .collect::<Vec<_>>();
            &expanded[..]
        };
        if let Some((alias, _)) = &line.namespace {
            if alias != first {
                continue;
            }
            let path = m_import::target(files, importer, &line.from).ok()?;
            let exports = m_import::exports(files, importer, &line.from).ok()?;
            let rest = &chain[1..];
            let Some(next) = rest.first() else {
                return Some(Target::File {
                    from: line.from.clone(),
                    path,
                });
            };
            let (export, deeper) = if path.ends_with(".module") {
                (exports.into_iter().find(|e| &e.name == next)?, &rest[1..])
            } else if let Some(e) = group_export(&exports, rest) {
                (e, &rest[2..])
            } else {
                (exports.last()?.clone(), rest)
            };
            return Some(if deeper.is_empty() {
                Target::Name(export)
            } else {
                Target::Field(export, deeper.to_vec())
            });
        }
        if let Some((name, ..)) = line.names.iter().find(|(_, local, ..)| local == first) {
            let exports = m_import::exports(files, importer, &line.from).ok()?;
            let export = exports.iter().find(|e| &e.name == name)?.clone();
            if matches!(
                export.value,
                Ok(MValue::Object(
                    "design.Part" | "design.Assembly" | "design.Circuit" | "design.Study",
                    _
                ))
            ) {
                if let Some(e) = group_export(&exports, &chain[1..]) {
                    return Some(if chain.len() == 3 {
                        Target::Name(e)
                    } else {
                        Target::Field(e, chain[3..].to_vec())
                    });
                }
            }
            return Some(if chain.len() == 1 {
                Target::Name(export)
            } else {
                Target::Field(export, chain[1..].to_vec())
            });
        }
    }
    None
}

/// The target under `offset`: a name inside an import line, the path of one, or a use of an
/// imported name.
fn target_at(text: &str, offset: usize, importer: &str, files: &dyn ModuleFiles) -> Option<Target> {
    let lines = bindings(text, offset);
    for line in &lines {
        if contains(line.from_range, offset) {
            let path = m_import::target(files, importer, &line.from).ok()?;
            return Some(Target::File {
                from: line.from.clone(),
                path,
            });
        }
        if !contains(line.range, offset) {
            continue;
        }
        if let Some((_, range)) = &line.namespace {
            if contains(*range, offset) {
                let path = m_import::target(files, importer, &line.from).ok()?;
                return Some(Target::File {
                    from: line.from.clone(),
                    path,
                });
            }
        }
        for (name, _, name_range, local_range) in &line.names {
            if contains(*name_range, offset) || contains(*local_range, offset) {
                let export = m_import::exports(files, importer, &line.from)
                    .ok()?
                    .into_iter()
                    .find(|e| &e.name == name)?;
                return Some(Target::Name(export));
            }
        }
        return None;
    }
    let (chain, _) = chain_at(text, offset)?;
    resolve_chain(&lines, &chain, importer, files)
}

fn show(value: &MValue) -> String {
    match value {
        MValue::Bool(v) => v.to_string(),
        MValue::Number(n) => format!("{n}"),
        MValue::Text(t) => format!("\"{t}\""),
        MValue::Matrix(rows, cols, _) => format!("{rows}×{cols} matrix"),
        MValue::Pending(ty) => ty.to_string(),
        MValue::Object(_, fields) | MValue::Record(fields) => {
            let inner: Vec<String> = fields
                .iter()
                .map(|(k, v)| format!("{k} = {}", show(v)))
                .collect();
            format!("{{ {} }}", inner.join(", "))
        }
    }
}

fn export_markdown(e: &Export) -> String {
    let mut out = format!("**{}** `{}` from `{}`", e.kind, e.name, e.file);
    if let Some(doc) = &e.doc {
        out.push_str(&format!("\n\n{doc}"));
    }
    match &e.value {
        Ok(v) => out.push_str(&format!("\n\nIn `.m` (SI units): `{}`", show(v))),
        Err(why) => out.push_str(&format!("\n\n{why}")),
    }
    out
}

/// Hover Markdown for the name or import path under `offset`.
pub fn hover(text: &str, offset: usize, importer: &str, files: &dyn ModuleFiles) -> Option<String> {
    match target_at(text, offset, importer, files)? {
        Target::File { from, path } => {
            let exports = m_import::exports(files, importer, &from).ok()?;
            let mut out = format!("`{path}` (imported as \"{from}\")");
            if !path.ends_with(".module") {
                if let Some(Ok(MValue::Object(class, fields))) = exports.last().map(|e| &e.value) {
                    out.push_str(&format!(
                        "\n\n{class} members: {}",
                        fields
                            .iter()
                            .map(|(k, _)| k.as_str())
                            .collect::<Vec<_>>()
                            .join(", ")
                    ));
                }
            }
            for e in exports.iter().filter(|e| e.value.is_ok()) {
                out.push_str(&format!("\n- {} `{}`", e.kind, e.name));
            }
            Some(out)
        }
        Target::Name(export) => Some(export_markdown(&export)),
        Target::Field(export, path) => {
            let mut value = export.value.as_ref().ok()?;
            for key in &path {
                value = value.field(key)?;
            }
            Some(format!(
                "`{}` of {} `{}` from `{}`: `{}`",
                path.join("."),
                export.kind,
                export.name,
                export.file,
                show(value)
            ))
        }
    }
}

/// Where the name under `offset` is declared: the file and the name's byte range there.
pub fn definition(
    text: &str,
    offset: usize,
    importer: &str,
    files: &dyn ModuleFiles,
) -> Option<(String, Option<(usize, usize)>)> {
    match target_at(text, offset, importer, files)? {
        Target::File { path, .. } => Some((path, None)),
        Target::Name(e) => Some((e.file, e.at)),
        Target::Field(e, fields) => {
            let mut v = e.value.as_ref().ok()?;
            for key in &fields {
                v = v.field(key)?;
            }
            let at = files
                .text(&e.file)
                .and_then(|text| m_import::member_site(&text, &fields))
                .or(e.at);
            Some((e.file, at))
        }
    }
}

/// A completion item's label and detail.
pub type Completion = (String, String);

/// Names to complete at `offset`: inside an import's `{ … }`, the names its file offers; after
/// `arm.` (and `arm.inputs.`), the fields there.
pub fn completion(
    text: &str,
    offset: usize,
    importer: &str,
    files: &dyn ModuleFiles,
) -> Vec<Completion> {
    let offset = offset.min(text.len());
    let line_start = text[..offset].rfind('\n').map_or(0, |i| i + 1);
    let line_end = text[offset..].find('\n').map_or(text.len(), |i| offset + i);
    let line = &text[line_start..line_end];
    let before = &text[line_start..offset];
    if line.trim_start().starts_with("import") && before.contains('{') && !before.contains('}') {
        let Some(from) = quoted_from(line) else {
            return Vec::new();
        };
        return m_import::exports(files, importer, &from)
            .map(|all| {
                all.into_iter()
                    .filter(|e| e.value.is_ok())
                    .map(|e| (e.name.clone(), e.kind.clone()))
                    .collect()
            })
            .unwrap_or_default();
    }
    let Some((chain, _)) = chain_at(text, offset) else {
        return Vec::new();
    };
    if chain.len() < 2 {
        return Vec::new();
    }
    let parent = &chain[..chain.len() - 1];
    let lines = bindings(text, offset);
    // A record's fields (a material's properties).
    let value = match resolve_chain(&lines, parent, importer, files) {
        Some(Target::Name(e)) => e.value.ok(),
        Some(Target::Field(e, path)) => e.value.ok().and_then(|v| {
            let mut at = &v;
            for key in &path {
                at = at.field(key)?;
            }
            Some(at.clone())
        }),
        Some(Target::File { from, .. }) => m_import::namespace(files, importer, &from).ok(),
        _ => None,
    };
    match value {
        Some(MValue::Object(_, fields) | MValue::Record(fields)) => {
            fields.into_iter().map(|(k, v)| (k, show(&v))).collect()
        }
        _ => Vec::new(),
    }
}

/// The text between `from "` and the next `"` on a line.
fn quoted_from(line: &str) -> Option<String> {
    let at = line.find("from")?;
    let rest = &line[at + 4..];
    let open = rest.find('"')?;
    let close = rest[open + 1..].find('"')?;
    Some(rest[open + 1..open + 1 + close].to_string())
}

/// Import lines whose file or names don't resolve: `(byte range, message)`.
pub fn diagnostics(
    text: &str,
    importer: &str,
    files: &dyn ModuleFiles,
) -> Vec<((usize, usize), String)> {
    let mut out = Vec::new();
    let mut schemas = BTreeMap::new();
    for line in import_lines(text) {
        if let Err(e) = m_import::target(files, importer, &line.from) {
            out.push((line.from_range, e));
            continue;
        }
        if !line.from.ends_with(".module") {
            match m_import::exports(files, importer, &line.from) {
                Ok(members) => {
                    schemas.insert(line.from.clone(), members);
                }
                Err(e) => {
                    out.push((line.from_range, e));
                    continue;
                }
            }
        }
        for (name, _, range, _) in &line.names {
            if let Err(e) = m_import::named(files, importer, &line.from, name) {
                out.push((*range, e));
            }
        }
    }
    if !text.contains("import") {
        return out;
    }
    let tokens = runmat_lexer::tokenize_detailed(text);
    let lines = bindings(text, text.len());
    for (i, t) in tokens.iter().enumerate() {
        if !t.token.can_be_identifier() || (i > 0 && tokens[i - 1].lexeme == ".") {
            continue;
        }
        let call = t.lexeme == "design_run";
        let Some(receiver) = tokens.get(if call { i + 2 } else { i }) else {
            continue;
        };
        let Some(line) = lines
            .iter()
            .rev()
            .find(|l| l.range.1 < receiver.start && bound(l, &receiver.lexeme))
        else {
            continue;
        };
        let Some(exports) = schemas.get(&line.from) else {
            continue;
        };
        let Some(root) = exports.last() else { continue };
        let path = &root.file;
        if call {
            let mut set = Vec::new();
            let mut j = i + 3;
            while let Some([comma, name, sep, v]) = tokens
                .get(j..j + 4)
                .and_then(|a| <&[_; 4]>::try_from(a).ok())
            {
                if comma.lexeme != "," || sep.lexeme != "," || !name.lexeme.starts_with(['"', '\''])
                {
                    break;
                }
                if !v.lexeme.starts_with(['"', '\'']) && v.lexeme.parse::<f64>().is_err() {
                    break;
                }
                if !tokens
                    .get(j + 4)
                    .is_some_and(|t| matches!(t.lexeme.as_str(), "," | ")"))
                {
                    break;
                }
                set.push((
                    name.lexeme.trim_matches(['"', '\'']).into(),
                    v.lexeme.trim_matches(['"', '\'']).into(),
                ));
                j += 4;
            }
            if !set.is_empty() && tokens.get(j).is_some_and(|t| t.lexeme == ")") {
                if let Err(e) = m_import::run(files, path, &set) {
                    out.push(((t.start, tokens[j].end), e))
                }
            }
            continue;
        }
        if tokens.get(i + 1).is_none_or(|t| t.lexeme != ".") {
            continue;
        }
        let export =
            if let Some((name, ..)) = line.names.iter().find(|(_, n, ..)| n == &receiver.lexeme) {
                let Some(e) = exports.iter().find(|e| &e.name == name) else {
                    continue;
                };
                e
            } else {
                root
            };
        let Some(mut current) = export
            .value
            .as_ref()
            .ok()
            .and_then(|root| line.selection.iter().try_fold(root, |v, k| v.field(k)))
        else {
            continue;
        };
        let mut j = i + 1;
        while tokens.get(j).is_some_and(|t| t.lexeme == ".") {
            let Some(field) = tokens.get(j + 1).filter(|t| t.token.can_be_identifier()) else {
                break;
            };
            if matches!(current, MValue::Pending(_)) {
                break;
            }
            let Some(child) = current.field(&field.lexeme) else {
                out.push((
                    (field.start, field.end),
                    format!("{path}: unknown field {}", field.lexeme),
                ));
                break;
            };
            current = child;
            j = after_index(&tokens, j + 2);
            if tokens.get(j).is_some_and(|t| t.lexeme == "=") {
                out.push((
                    (field.start, field.end),
                    "Imported designs are read-only. Use design_run to change inputs.".into(),
                ));
            }
        }
    }
    out
}

/// The files the import lines of `text` read, for a host that supplies files before the server
/// reads them (the browser server reads no disk): each imported file, and for a `//` path every
/// `runmat.toml` above `importer` with the file under each of those folders.
pub fn dependencies(text: &str, importer: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for line in import_lines(text) {
        for path in m_import::candidates(importer, &line.from) {
            if !out.contains(&path) {
                out.push(path);
            }
        }
    }
    out
}

/// [`hover`] as an LSP hover.
pub fn lsp_hover(
    text: &str,
    position: &Position,
    importer: &str,
    files: &dyn ModuleFiles,
) -> Option<Hover> {
    let markdown = hover(text, position_to_offset(text, position), importer, files)?;
    Some(Hover {
        contents: HoverContents::Markup(MarkupContent {
            kind: MarkupKind::Markdown,
            value: markdown,
        }),
        range: None,
    })
}

/// [`completion`] as LSP completion items.
pub fn lsp_completion(
    text: &str,
    position: &Position,
    importer: &str,
    files: &dyn ModuleFiles,
) -> Vec<CompletionItem> {
    completion(text, position_to_offset(text, position), importer, files)
        .into_iter()
        .map(|(label, detail)| CompletionItem {
            label,
            kind: Some(CompletionItemKind::FIELD),
            detail: Some(detail),
            ..CompletionItem::default()
        })
        .collect()
}

/// [`definition`] as an LSP location.
pub fn lsp_definition(
    text: &str,
    position: &Position,
    importer: &str,
    files: &dyn ModuleFiles,
) -> Option<Location> {
    let (file, at) = definition(text, position_to_offset(text, position), importer, files)?;
    let range = match at {
        Some((start, end)) => {
            let target = files.text(&file).unwrap_or_default();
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

/// [`diagnostics`] as LSP diagnostics (`import.not_resolved`).
pub fn lsp_diagnostics(text: &str, importer: &str, files: &dyn ModuleFiles) -> Vec<Diagnostic> {
    diagnostics(text, importer, files)
        .into_iter()
        .map(|((start, end), message)| Diagnostic {
            range: Range::new(
                offset_to_position(text, start),
                offset_to_position(text, end),
            ),
            severity: Some(DiagnosticSeverity::ERROR),
            source: Some("runmat".to_string()),
            code: Some(NumberOrString::String("import.not_resolved".to_string())),
            message,
            ..Diagnostic::default()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn files() -> BTreeMap<String, String> {
        BTreeMap::from([
            (
                "/w/lib/shop.module".to_string(),
                "/// Kiln-dried oak.\nmaterial oak = { mass_density = 700 kg/m^3 }\ninput wall_t : length = 3 mm\n".to_string(),
            ),
            (
                "/w/arm.part".to_string(),
                "import { oak } from \"./lib/shop.module\"\n\npart arm {\n    input length : length = 88.2 mm\n}\n".to_string(),
            ),
        ])
    }

    const SCRIPT: &str = "import * as arm from \"arm.part\"\nimport { oak, wall_t as t } from \"lib/shop.module\"\nimport pkg.*\nx = arm.inputs.length + t;\nd = oak.mass_density;\n";

    #[test]
    fn hover_shows_an_imported_names_kind_doc_and_value() {
        let open = files();
        let f = ImportFiles { open: &open };
        let at = SCRIPT.find("t;").unwrap();
        let h = hover(SCRIPT, at, "/w/run.m", &f).unwrap();
        assert!(
            h.contains("**input** `wall_t`") && h.contains("0.003"),
            "{h}"
        );
        let at = SCRIPT.find("oak,").unwrap() + 1;
        let h = hover(SCRIPT, at, "/w/run.m", &f).unwrap();
        assert!(
            h.contains("Kiln-dried oak.") && h.contains("mass_density = 700"),
            "{h}"
        );
        let at = SCRIPT.find("length +").unwrap() + 2;
        let h = hover(SCRIPT, at, "/w/run.m", &f).unwrap();
        assert!(h.contains("**input** `length` from `/w/arm.part`"), "{h}");
        // MATLAB's own import line and unrelated names have no import hover.
        assert!(hover(SCRIPT, SCRIPT.find("pkg").unwrap(), "/w/run.m", &f).is_none());
        assert!(hover(SCRIPT, SCRIPT.find("x =").unwrap(), "/w/run.m", &f).is_none());
    }

    #[test]
    fn completion_offers_a_files_names_and_a_parts_fields() {
        let open = files();
        let f = ImportFiles { open: &open };
        let text = "import { w } from \"lib/shop.module\"\nimport * as arm from \"arm.part\"\narm.inputs.l\narm.\n";
        let labels = |items: Vec<Completion>| items.into_iter().map(|(l, _)| l).collect::<Vec<_>>();
        let inside = text.find("w }").unwrap() + 1;
        assert_eq!(
            labels(completion(text, inside, "/w/run.m", &f)),
            ["oak", "wall_t"]
        );
        let after_inputs = text.find("arm.inputs.l").unwrap() + "arm.inputs.l".len();
        assert_eq!(
            labels(completion(text, after_inputs, "/w/run.m", &f)),
            ["length"]
        );
        let after_arm = text.rfind("arm.").unwrap() + 4;
        let fields = labels(completion(text, after_arm, "/w/run.m", &f));
        assert!(fields.contains(&"inputs".to_string()) && fields.contains(&"mass".to_string()));
    }

    #[test]
    fn geometry_completion_depends_on_the_design_kind() {
        let mut open = files();
        open.insert("/w/rack.assembly".into(), "assembly rack {}".into());
        let f = ImportFiles { open: &open };
        for (file, expected, other) in [
            ("arm.part", "region_areas", "occurrences"),
            ("rack.assembly", "occurrences", "region_areas"),
        ] {
            let text = format!("import * as x from \"{file}\"\nx.\n");
            let fields = completion(&text, text.len() - 1, "/w/run.m", &f);
            for field in [
                "ok",
                "diagnostic_count",
                "units",
                "available",
                "area",
                "bbox",
                expected,
            ] {
                assert!(fields.iter().any(|(name, _)| name == field));
            }
            assert!(!fields.iter().any(|(name, _)| name == other));
        }
    }

    #[test]
    fn definition_opens_the_declaration_and_diagnostics_name_what_is_missing() {
        let open = files();
        let f = ImportFiles { open: &open };
        let at = SCRIPT.find("t;").unwrap();
        let (file, range) = definition(SCRIPT, at, "/w/run.m", &f).unwrap();
        assert_eq!(file, "/w/lib/shop.module");
        let (s, e) = range.unwrap();
        assert_eq!(&open[&file][s..e], "wall_t");
        let at = SCRIPT.find("length +").unwrap();
        let (file, range) = definition(SCRIPT, at, "/w/run.m", &f).unwrap();
        let (s, e) = range.unwrap();
        assert_eq!(
            (file.as_str(), &open[&file][s..e]),
            ("/w/arm.part", "length")
        );

        let bad =
            "import { oak, wal_t } from \"lib/shop.module\"\nimport * as g from \"gone.part\"\n";
        let d = diagnostics(bad, "/w/run.m", &f);
        assert_eq!(d.len(), 2, "{d:?}");
        assert_eq!(&bad[d[0].0 .0..d[0].0 .1], "wal_t");
        assert!(d[0].1.contains("did you mean `wall_t`"), "{}", d[0].1);
        assert!(d[1].1.contains("no file `/w/gone.part`"), "{}", d[1].1);
    }

    /// The browser server's path: only supplied files, `//` from the project root.
    #[test]
    fn root_paths_resolve_from_supplied_files_and_dependencies_name_them() {
        let script = "import { wall_t } from \"//lib/shop.module\"\ny = wall_t;\n";
        let importer = "/w/scripts/run.m";
        let deps = dependencies(script, importer);
        assert!(deps.contains(&"/w/runmat.toml".to_string()), "{deps:?}");
        assert!(deps.contains(&"/w/lib/shop.module".to_string()), "{deps:?}");
        let mut supplied = files();
        let d = lsp_diagnostics(script, importer, &supplied);
        assert!(
            d[0].message
                .contains("no runmat.toml marks the project root"),
            "{d:?}"
        );
        supplied.insert("/w/runmat.toml".to_string(), String::new());
        assert!(lsp_diagnostics(script, importer, &supplied).is_empty());
        let at = Position::new(1, 5);
        let hover = lsp_hover(script, &at, importer, &supplied).expect("a hover on wall_t");
        let HoverContents::Markup(markup) = hover.contents else {
            panic!("markdown hover")
        };
        assert!(markup.value.contains("0.003"), "{}", markup.value);
        let location = lsp_definition(script, &at, importer, &supplied).unwrap();
        assert!(
            location.uri.path().ends_with("/w/lib/shop.module"),
            "{location:?}"
        );
        assert_eq!(
            dependencies("import { a } from \"../lib/x.module\"\n", importer),
            ["/w/lib/x.module"]
        );
    }
    #[test]
    fn indexed_occurrences_keep_their_schema() {
        let mut open = files();
        open.insert("/w/rack.assembly".into(), "assembly rack {}".into());
        let text = "import { rack } from \"rack.assembly\"\nx=rack.occurrences(i);\nx.wrong\nrack.occurrences(1).bad\nrack.occurrences(i).";
        let fields = completion(text, text.len(), "/w/run.m", &open);
        assert!(fields.iter().any(|(name, _)| name == "world"));
        assert_eq!(diagnostics(text, "/w/run.m", &open).len(), 2);
    }

    #[test]
    fn named_runs_keep_schema_and_check_literals() {
        let open = files();
        let text="import { arm as a } from \"arm.part\"\nfor i=1:3\n b=design_run(a,\"length\",\"3 s\");\n b.inputs.lenght\n b.volume.\nend";
        let fields = completion(text, text.find("volume.").unwrap() + 7, "/w/run.m", &open);
        assert!(fields.iter().any(|(k, _)| k == "si"), "{fields:?}");
        let d = diagnostics(text, "/w/run.m", &open);
        assert_eq!(d.len(), 2, "{d:?}");
    }
    #[test]
    fn supplied_design_members_link_to_their_owners() {
        let mut open = files();
        open.insert(
            "/w/sensor.circuit".into(),
            "circuit sensor {\n sheet main {\n component U1 : \"LDO-3V3-SOT23\"\n }\n}\n".into(),
        );
        open.insert("/w/beam.fea".into(),"study beam {\n output tip = analysis.bend.field.node.displacement\n assessment limit { value = output.tip }\n}\n".into());
        for (file, name, field, owner) in [
            ("sensor.circuit", "sensor", "pins.U1.VOUT", "U1"),
            ("beam.fea", "beam", "checks.limit.status", "limit"),
            ("beam.fea", "beam", "outputs.tip.name", "tip"),
            ("beam.fea", "beam", "outputs.tip.value.si", "tip"),
        ] {
            let source = format!("import {{ {name} as a }} from \"{file}\"\nb = a;\nb.{field}");
            let (file, range) = definition(&source, source.len(), "/w/run.m", &open).unwrap();
            let (start, end) = range.unwrap();
            assert_eq!(&open[&file][start..end], owner);
            assert!(hover(&source, source.len(), "/w/run.m", &open).is_some());
            assert!(diagnostics(&source, "/w/run.m", &open).is_empty());
        }
        let text = "import { arm } from \"arm.part\"\nx=arm.inputs.length;\nx.";
        assert!(completion(text, text.len(), "/w/run.m", &open)
            .iter()
            .any(|(k, _)| k == "si"));
    }
}
