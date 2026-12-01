//! Design documents from registries: the shared front-end engine.
//!
//! A design front end describes its model to this engine with a [`DocumentGrammar`]: the word
//! that heads the file's declaration, and which statement words fill which model collections.
//! The engine parses a source into the model's JSON form ([`Json`]) and prints a model's JSON
//! form back as source, so every dialect gets the same statement shapes:
//!
//! ```text
//! use material aluminum from "./materials"
//!
//! part bracket {
//!     input width : length = 80 mm                       // <word> <id> [: <type>] = <value>
//!     feature body = extrude { profile = …, extent = … } // tagged: <tag> { fields }
//!     export hardpoint = region(region = mount)
//!     assign material.pex to feature.x.body             // an unnamed entry (a relation)
//!     link verifies feature.body to "checks/mass.fea#check.mass_budget"
//!     closed = true                                      // any other model field
//! }
//! ```
//!
//! Any model field without a statement word is written `<field> = <value>`, so every model the
//! front end can serialise prints, and parses back to the same model. A field whose value is
//! the model's default is left out ([`DocumentModel::normalize`] decides). Each entry and each
//! value inside it records its span under a site key (`feature.round`, `feature.round#edges[1]`).

use crate::ast::{self, Expr, Headed, Item, Statement};
use crate::json::{
    is_bare_word, is_identifier, join_path, lower_arguments, lower_expr, lower_record,
    print_arguments, print_json, print_key, quote, Json, LowerError, PathSpans, ValueSyntax,
    INDENT,
};
use crate::{parse_source, Dialect, FeaSyntaxDiagnostic};
use runmat_types::Span;
use std::collections::BTreeMap;

/// How a front end's model maps to statements.
#[derive(Debug, Clone, Copy)]
pub struct DocumentGrammar {
    pub dialect: Dialect,
    /// The word heading the file's one declaration (`part`).
    pub declaration: &'static str,
    /// The model field holding the declaration's name; `None`: the name is the file stem.
    pub name_field: Option<&'static str>,
    /// The model field holding the file path, filled from the path given to the parser.
    pub path_field: Option<&'static str>,
    pub collections: &'static [Collection],
    pub links: Option<LinkGrammar>,
}

/// Statements of one word filling one collection of the model.
#[derive(Debug, Clone, Copy)]
pub struct Collection {
    /// The statement word (`input`, `feature`, `publish`).
    pub word: &'static str,
    /// The model field holding the entries (`inputs`).
    pub field: &'static str,
    /// The entry field holding its name (`name`, `id`); `None`: unnamed entries, written
    /// `<word> = <value>` and keyed by position.
    pub id: Option<&'static str>,
    /// The entry field written as the type after `:`.
    pub type_field: Option<&'static str>,
    /// The entry field written alone after `=` when no other field is set.
    pub value_field: Option<&'static str>,
    /// Entries whose `field` is a tagged enum, written `<tag value> { fields }`.
    pub tagged: Option<Tagged>,
    /// The site key prefix (`feature` → `feature.<id>`, `material` → `material[0]`).
    pub site: &'static str,
    /// Names are unique. When false (alternatives sharing a name), a repeated name's site key
    /// takes its ordinal: `occurrence.engine~2`.
    pub unique: bool,
    /// Unnamed entries written as the relation `assign <value> to <target>`.
    pub relation: Option<Relation>,
    /// Entries may be written `private`, kept out of the file's interface; the entry then
    /// carries `"private": true`.
    pub private: bool,
    /// Entries are scopes that hold entries of other collections (`sheet s1 { view … }`).
    pub scope: Option<Scope>,
}

/// A collection whose entries are written as blocks holding their own fields and the entries of
/// other collections: `sheet s1 { format = a3  view front = … }`. Each entry inside names its
/// scope through `back` (`"sheet": "s1"`), which is never written.
#[derive(Debug, Clone, Copy)]
pub struct Scope {
    /// The field each inner entry fills with the scope's name (`sheet`).
    pub back: &'static str,
    /// The statement words written inside the scope, and only there (`view`, `table`).
    pub children: &'static [&'static str],
}

/// The entry field a `private` declaration sets.
pub const PRIVATE_FIELD: &str = "private";

/// The two entry fields of an `assign <value> to <target>` relation.
#[derive(Debug, Clone, Copy)]
pub struct Relation {
    /// The field `assign` names first (`material`).
    pub value: &'static str,
    /// The field after `to` (`body`).
    pub target: &'static str,
}

#[derive(Debug, Clone, Copy)]
pub struct Tagged {
    /// The entry field holding the tagged value (`kind`).
    pub field: &'static str,
    /// The tag key inside it (`feature`).
    pub tag: &'static str,
    /// Entry fields written in the same record as the tagged value's fields (`suppressed`).
    pub extras: &'static [&'static str],
}

/// `link <kind> <item kind>.<item> to "<target>"`.
#[derive(Debug, Clone, Copy)]
pub struct LinkGrammar {
    pub field: &'static str,
    pub kind: &'static str,
    /// The entry field holding the local item, a tagged `{ <tag>: <item kind>, <item kind>:
    /// <name> }`.
    pub from: &'static str,
    pub from_tag: &'static str,
    pub to: &'static str,
    pub site: &'static str,
}

/// A front end's view of its model, for printing.
pub trait DocumentModel {
    /// Deserialises and serialises `json` (the model's canonical form), or `None` when it is
    /// not a valid model.
    fn normalize(&self, json: &Json) -> Option<Json>;
}

/// A front end's statement forms beyond the engine's generic ones, reached through
/// [`ValueSyntax::entry_forms`]. Every method has a default that keeps the generic forms.
pub trait EntryForms {
    /// The key of a tagged entry's second tag, written as a dotted callee: `plane` for the
    /// feature tag `plane` gives `feature mid = plane.offset(base = origin.xy, …)`.
    fn subtag(&self, _word: &str, _tag: &str) -> Option<&'static str> {
        None
    }

    /// Turns a call's arguments into the tagged value's fields (`distance = 10 mm` →
    /// `extent = blind(distance = 10 mm)`). Also returns, for each argument that
    /// moved, its key and the model path it now fills (`("distance", "extent.distance")`).
    #[allow(clippy::type_complexity)]
    fn desugar(
        &self,
        _word: &str,
        _tag: &str,
        arguments: Vec<(String, Json)>,
    ) -> Result<(Vec<(String, Json)>, Vec<(String, String)>), String> {
        Ok((arguments, Vec::new()))
    }

    /// The inverse of [`EntryForms::desugar`]: the tagged value's fields (defaults left out)
    /// as call arguments, or `None` to write the fields as they are.
    fn sugar(
        &self,
        _word: &str,
        _tag: &str,
        _fields: &[(String, Json)],
    ) -> Option<Vec<(String, Json)>> {
        None
    }

    /// Whether entries of `word` read from a record value (`<word> <name> = { … }`, and for
    /// a tagged collection `<word> <name> = <tag> { … }`). A front end whose final form for
    /// these entries is another one (the call form, a `use` statement) returns `false`.
    fn record_forms(&self, _word: &str, _tagged: bool) -> bool {
        true
    }

    /// A block statement of the front end's own (`sketch s1 on origin.xy { … }`).
    fn lower_block(
        &self,
        _block: &ast::BlockStatement,
        _hook: &dyn ValueSyntax,
    ) -> Option<Result<BlockEntry, LowerError>> {
        None
    }

    /// A value statement in the front end's own form (`instance left : bracket = { … }`), or
    /// `None` for the engine's collection forms.
    fn lower_value(
        &self,
        _value: &ast::ValueStatement,
        _hook: &dyn ValueSyntax,
    ) -> Option<Result<BlockEntry, LowerError>> {
        None
    }

    /// Resolves the local names the lowered model holds (an instance's type, a drawing's model)
    /// through the file's imports. Each failure is `(json path, message)`.
    fn resolve_imports(&self, _json: &mut Json, _imports: &[UseItem]) -> Vec<(String, String)> {
        Vec::new()
    }

    /// Prints an entry as a whole statement in the front end's own form, or `None` for the
    /// engine's forms. `fields` are the entry's fields with defaults left out, its name
    /// excluded.
    fn print_statement(
        &self,
        _word: &str,
        _name: &str,
        _fields: &[(String, Json)],
        _hook: &dyn ValueSyntax,
    ) -> Option<String> {
        None
    }
}

/// An entry a front end read from one of its own statements.
#[derive(Debug, Clone, PartialEq)]
pub struct BlockEntry {
    /// The statement word of the collection it joins (`feature`).
    pub word: String,
    pub name: Option<String>,
    /// The entry's fields besides its name.
    pub fields: Vec<(String, Json)>,
    /// Model paths inside the entry (`kind.entities[0]`) and the spans that wrote them.
    pub spans: PathSpans,
    /// The values as written, for structured edits: key, value and span.
    pub written: Vec<(String, Json, Span)>,
    /// Where the statement's head ends (its block or its overrides start).
    pub head_end: usize,
    /// The span replaced when the written values change shape.
    pub value_span: Option<Span>,
}

/// A `use` line.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct UseItem {
    /// `Some((kind, name))`: one symbol; `None`: a whole folder.
    pub symbol: Option<(String, String)>,
    pub from: String,
    pub alias: Option<String>,
    pub revision: Option<String>,
    pub span: Span,
}

impl UseItem {
    pub fn print(&self) -> String {
        let mut out = String::from("use ");
        if let Some((kind, name)) = &self.symbol {
            out.push_str(&format!("{kind} {name}"));
            // An empty source is the file's own folder (`use circuit esc as board`).
            if !self.from.is_empty() {
                out.push_str(" from ");
            }
        }
        if !self.from.is_empty() {
            out.push_str(&quote(&self.from));
        }
        if let Some(revision) = &self.revision {
            out.push_str(&format!(" @ {}", quote(revision)));
        }
        if let Some(alias) = &self.alias {
            out.push_str(&format!(" as {alias}"));
        }
        out
    }
}

/// One statement the engine read, as written: what structured edits compare and replace.
#[derive(Debug, Clone, PartialEq)]
pub struct ParsedEntry {
    /// The site key (`feature.round`, `material[0]`, `closed`).
    pub site: String,
    /// The model field it fills (`features`, or the field itself for `<field> = <value>`).
    pub field: String,
    /// The statement without surrounding trivia.
    pub span: Span,
    /// The statement up to its value (`feature round =`), whitespace-normalised.
    pub head: String,
    pub head_span: Span,
    /// The value after `=`.
    pub value_span: Option<Span>,
    /// The values as written, by key: a record's entries in order, `(value field, value)` for
    /// the short form, `("", value)` for a field. `None`: compared as a whole statement.
    pub written: Option<Vec<(String, Json, Span)>>,
    /// The site of the scope the statement is written in (`sheet.s1`); `None` at the top of
    /// the declaration.
    pub scope: Option<String>,
}

/// A parsed design document.
#[derive(Debug, Clone, PartialEq)]
pub struct DocumentSyntax {
    /// The model's JSON form, ready to deserialise.
    pub json: Json,
    pub uses: Vec<UseItem>,
    /// Site key → the span of the text that wrote it.
    pub spans: BTreeMap<String, Span>,
    /// JSON path (`features[2].kind.extent`) → span, for placing deserialisation errors.
    pub json_spans: Vec<(String, Span)>,
    pub diagnostics: Vec<FeaSyntaxDiagnostic>,
    /// The declaration's span (or the file start when there is none).
    pub declaration: Span,
    /// The declaration's block, `{` to `}`.
    pub block: Option<Span>,
    /// Every statement the engine read, in source order.
    pub entries: Vec<ParsedEntry>,
}

impl DocumentSyntax {
    /// The span of the deepest value written at or above a JSON path.
    pub fn span_of_json_path(&self, path: &str) -> Span {
        let mut best: Option<(usize, Span)> = None;
        for (candidate, span) in &self.json_spans {
            let covers = path == candidate
                || (path.starts_with(candidate.as_str())
                    && matches!(path.as_bytes().get(candidate.len()), Some(b'.' | b'[')));
            if covers && best.is_none_or(|(length, _)| candidate.len() > length) {
                best = Some((candidate.len(), *span));
            }
        }
        best.map_or(self.declaration, |(_, span)| span)
    }

    /// A diagnostic for a model that failed to deserialise at `path`.
    /// A model error at the text that wrote `path`. The message is what people read; the
    /// internal JSON path only places the span (it would read as "features[1].kind: ...").
    /// `code` is the stable code the model's crate reports it under.
    pub fn model_error(&self, code: &str, path: &str, message: &str) -> FeaSyntaxDiagnostic {
        FeaSyntaxDiagnostic::coded(code, self.span_of_json_path(path), message)
    }
}

fn diagnostic(code: &str, span: Span, message: impl Into<String>) -> FeaSyntaxDiagnostic {
    FeaSyntaxDiagnostic::coded(code, span, message)
}

/// Values as written: `(key, value, span)` in source order.
type Written = Vec<(String, Json, Span)>;

/// Collapses runs of whitespace to one space.
fn normalize(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// The top-level values of a lowered record, with the spans of their expressions. `extras`
/// spans (entry-level fields written in a tagged record) are searched too.
fn written_values(
    entries: &Result<Vec<(String, Json)>, FeaSyntaxDiagnostic>,
    spans: &[(String, Span)],
    extras: &[(String, Span)],
) -> Vec<(String, Json, Span)> {
    let Ok(entries) = entries else {
        return Vec::new();
    };
    entries
        .iter()
        .map(|(key, value)| {
            let span = spans
                .iter()
                .chain(extras)
                .find(|(path, _)| path == key)
                .map(|(_, span)| *span)
                .unwrap_or_default();
            (key.clone(), value.clone(), span)
        })
        .collect()
}

fn lower_error(error: LowerError) -> FeaSyntaxDiagnostic {
    diagnostic(error.code, error.span, error.message)
}

struct Parse<'a> {
    source: &'a str,
    entries: Vec<ParsedEntry>,
    block: Option<Span>,
    grammar: &'a DocumentGrammar,
    hook: &'a dyn ValueSyntax,
    fields: Vec<(String, Json)>,
    collections: BTreeMap<&'static str, Vec<Json>>,
    spans: BTreeMap<String, Span>,
    json_spans: Vec<(String, Span)>,
    diagnostics: Vec<FeaSyntaxDiagnostic>,
    /// The statement being read is written `private`.
    private_next: bool,
    /// The scope being read: its grammar, name and site.
    scope: Option<(Scope, String, String)>,
    /// The file's namespace imports (`shop` of `import * as shop from …`): `shop.boss(…)`
    /// calls the imported `boss`.
    namespaces: std::collections::BTreeSet<String>,
}

/// Parses `source` (at `path`) with `grammar`.
pub fn parse_document(
    grammar: &DocumentGrammar,
    path: &str,
    source: &str,
    hook: &dyn ValueSyntax,
) -> DocumentSyntax {
    let syntax = parse_source(grammar.dialect, source);
    let file = syntax.file();
    let mut parse = Parse {
        source,
        entries: Vec::new(),
        block: None,
        grammar,
        hook,
        fields: Vec::new(),
        collections: BTreeMap::new(),
        spans: BTreeMap::new(),
        json_spans: Vec::new(),
        diagnostics: syntax.diagnostics.clone(),
        private_next: false,
        scope: None,
        namespaces: Default::default(),
    };
    if let Some(field) = grammar.path_field {
        parse
            .fields
            .push((field.to_string(), Json::String(path.to_string())));
    }
    let mut uses = Vec::new();
    let mut declaration_span = Span { start: 0, end: 0 };
    let mut seen_declaration = false;
    for item in file.items() {
        match item {
            Item::Use(declaration) => parse.diagnostics.push(diagnostic("lang.import.use_replaced", 
                declaration.span(),
                match use_item(&declaration) {
                    Ok(item) => format!(
                        "`use` is replaced by `import`: write `{}`",
                        print_imports(&[item]).join("\n")
                    ),
                    Err(_) => "`use` is replaced by `import { <name> } from \"<path>\"`".into(),
                },
            )),
            Item::Import(import) if import.is_list_form() && !import.is_export() => {
                let items = import_items(&import);
                parse.namespaces.extend(
                    items
                        .iter()
                        .filter(|u| u.symbol.is_none())
                        .filter_map(|u| u.alias.clone()),
                );
                uses.extend(items)
            }
            Item::Import(import) if import.is_export() => parse.diagnostics.push(diagnostic("lang.import.reexport_outside_module", 
                import.span(),
                format!(
                    "a {} has no re-exports; `export {{ … }} from` belongs in a module",
                    grammar.dialect.spec().label.to_lowercase()
                ),
            )),
            Item::Import(import) => parse.diagnostics.push(diagnostic("lang.import.kind_written", 
                import.span(),
                format!(
                    "a {} imports with `import {{ <name> }} from \"<path>\"`; the kind comes from the file",
                    grammar.dialect.spec().label.to_lowercase()
                ),
            )),
            Item::Declaration(declaration) => {
                if declaration.keyword() != grammar.declaration {
                    // The parser has already reported a declaration word of another dialect.
                    continue;
                }
                if seen_declaration {
                    parse.diagnostics.push(diagnostic("lang.declaration.duplicate", 
                        declaration.keyword_span(),
                        format!("a file holds one `{}` declaration", grammar.declaration),
                    ));
                    continue;
                }
                seen_declaration = true;
                declaration_span = declaration.span();
                parse.spans.insert("document".into(), declaration_span);
                parse.declaration(&declaration, path);
            }
            Item::Error(_) => {}
        }
    }
    if !seen_declaration {
        parse.diagnostics.push(diagnostic(
            "lang.declaration.missing",
            Span { start: 0, end: 0 },
            format!(
                "expected a `{} <name> {{ … }}` declaration",
                grammar.declaration
            ),
        ));
    }
    let mut fields = parse.fields;
    for collection in grammar.collections {
        let entries = parse
            .collections
            .remove(collection.field)
            .unwrap_or_default();
        fields.push((collection.field.to_string(), Json::Array(entries)));
    }
    if let Some(links) = grammar.links {
        let entries = parse.collections.remove(links.field).unwrap_or_default();
        fields.push((links.field.to_string(), Json::Array(entries)));
    }
    let mut syntax = DocumentSyntax {
        json: Json::Object(fields),
        uses,
        spans: parse.spans,
        json_spans: parse.json_spans,
        diagnostics: parse.diagnostics,
        declaration: declaration_span,
        block: parse.block,
        entries: parse.entries,
    };
    if let Some(forms) = hook.entry_forms() {
        for (at, message) in forms.resolve_imports(&mut syntax.json, &syntax.uses) {
            let span = syntax.span_of_json_path(&at);
            syntax
                .diagnostics
                .push(diagnostic("lang.import.unresolved", span, message));
        }
    }
    syntax
}

/// The kind of design a file path names, by its extension (`./arm.part` → `part`); `None` for a
/// folder or any other file.
pub fn kind_of_path(path: &str) -> Option<&'static str> {
    let lower = path.to_ascii_lowercase();
    if lower.ends_with(".circuit.layout") {
        return None;
    }
    ["part", "assembly", "drawing", "circuit"]
        .into_iter()
        .find(|kind| lower.ends_with(&format!(".{kind}")))
}

/// The `use` items an `import` line stands for: one per imported name (its kind left for the
/// resolver when the path is a folder), or the folder or file under a namespace for `* as x`.
pub fn import_items(import: &ast::Import) -> Vec<UseItem> {
    let Some(from) = import.path() else {
        return Vec::new();
    };
    let revision = import.pin();
    let span = import.span();
    if let Some(namespace) = import.namespace() {
        return vec![UseItem {
            symbol: None,
            from,
            alias: Some(namespace.text()),
            revision,
            span,
        }];
    }
    let kind = kind_of_path(&from).unwrap_or_default().to_string();
    import
        .specs()
        .into_iter()
        .map(|spec| UseItem {
            symbol: Some((kind.clone(), spec.name.text())),
            from: from.clone(),
            alias: spec.alias.map(|alias| alias.text()),
            revision: revision.clone(),
            span,
        })
        .collect()
}

/// Import lines for `items`: the names one path gives, on one line each path and pin, in the
/// order the paths first appear.
pub fn print_imports(items: &[UseItem]) -> Vec<String> {
    // (path, pin) → the names it gives.
    type Line = ((String, Option<String>), Vec<String>);
    let mut lines: Vec<Line> = Vec::new();
    let mut out_of_order: Vec<(usize, String)> = Vec::new();
    for item in items {
        let pin = item
            .revision
            .as_ref()
            .map(|revision| format!(" @ {}", quote(revision)))
            .unwrap_or_default();
        match &item.symbol {
            None => out_of_order.push((
                lines.len(),
                format!(
                    "import * as {} from {}{pin}",
                    item.alias.clone().unwrap_or_else(|| "lib".into()),
                    quote(&item.from)
                ),
            )),
            Some((_, name)) => {
                let written = if is_identifier(name) {
                    name.clone()
                } else {
                    quote(name)
                };
                let spec = match &item.alias {
                    Some(alias) if alias != name => format!("{written} as {alias}"),
                    _ => written,
                };
                let key = (item.from.clone(), item.revision.clone());
                match lines.iter_mut().find(|(k, _)| *k == key) {
                    Some((_, specs)) => {
                        if !specs.contains(&spec) {
                            specs.push(spec)
                        }
                    }
                    None => lines.push((key, vec![spec])),
                }
            }
        }
    }
    let mut out: Vec<String> = lines
        .into_iter()
        .map(|((from, revision), specs)| {
            let pin = revision
                .map(|revision| format!(" @ {}", quote(&revision)))
                .unwrap_or_default();
            format!(
                "import {{ {} }} from {}{pin}",
                specs.join(", "),
                quote(&from)
            )
        })
        .collect();
    for (at, line) in out_of_order.into_iter().rev() {
        out.insert(at.min(out.len()), line);
    }
    out
}

fn use_item(declaration: &ast::UseDeclaration) -> Result<UseItem, FeaSyntaxDiagnostic> {
    let from = match declaration.source() {
        Some(ast::UseSource::Path(path)) => path,
        Some(ast::UseSource::Package(segments)) => segments.join("."),
        None => {
            return Err(diagnostic(
                "lang.import.use_replaced",
                declaration.span(),
                "`use` needs a source",
            ))
        }
    };
    if declaration.overrides().is_some() {
        return Err(diagnostic(
            "lang.import.use_replaced",
            declaration.span(),
            "overrides on a file-level `use` are not part of this dialect",
        ));
    }
    Ok(UseItem {
        symbol: declaration
            .symbol()
            .map(|(kind, name)| (kind.text(), name.text())),
        from,
        alias: declaration.alias().map(|alias| alias.text()),
        revision: declaration.pin(),
        span: declaration.span(),
    })
}

impl Parse<'_> {
    fn declaration(&mut self, declaration: &ast::Declaration, path: &str) {
        let name = declaration
            .name()
            .map(|name| name.text())
            .unwrap_or_default();
        match self.grammar.name_field {
            Some(field) => self.fields.push((field.to_string(), Json::String(name))),
            None => {
                let stem = self.grammar.dialect.stem(path);
                if !path.is_empty() && name != stem {
                    let span = declaration.name().map_or(declaration.span(), |n| n.span());
                    self.diagnostics.push(diagnostic(
                        "lang.declaration.name_mismatch",
                        span,
                        format!(
                            "this {} is named `{name}`; its file is `{stem}`",
                            self.grammar.declaration
                        ),
                    ));
                }
            }
        }
        if let Some(clause) = declaration.clauses().first() {
            self.diagnostics.push(diagnostic(
                "lang.statement.unexpected_clause",
                clause.span(),
                "a declaration takes no clauses",
            ));
        }
        let Some(block) = declaration.block() else {
            return;
        };
        self.block = Some(block.span());
        for statement in block.statements() {
            self.statement(&statement);
        }
    }

    fn collection(&self, word: &str) -> Option<&'static Collection> {
        self.grammar.collections.iter().find(|c| c.word == word)
    }

    fn statement(&mut self, statement: &Statement) {
        let span = statement.span();
        self.private_next = false;
        match statement {
            Statement::Value(value) => {
                let word = value.keyword();
                if value.is_private() {
                    if !self.collection(&word).is_some_and(|c| c.private) {
                        self.diagnostics.push(diagnostic("lang.statement.private_not_allowed", 
                            span,
                            format!(
                                "`{word}` can't be `private` in a {}; `private` keeps an input out of the file's interface",
                                self.label()
                            ),
                        ));
                        return;
                    }
                    self.private_next = true;
                }
                let lowered = self
                    .hook
                    .entry_forms()
                    .and_then(|forms| forms.lower_value(value, self.hook));
                match lowered {
                    Some(Ok(entry)) => return self.block_entry(entry, span),
                    Some(Err(error)) => return self.diagnostics.push(lower_error(error)),
                    None => {}
                }
                let Some(collection) = self.collection(&word).filter(|c| c.id.is_some()) else {
                    self.diagnostics.push(diagnostic(
                        "lang.statement.unknown",
                        span,
                        format!("`{word}` does not start a statement in a {}", self.label()),
                    ));
                    return;
                };
                let name = value.name().map(|n| n.text()).unwrap_or_default();
                self.entry(
                    collection,
                    Some(name),
                    value.type_text(),
                    value.value(),
                    span,
                );
            }
            Statement::Publish(publish) => self.named_form(
                crate::GenericForm::Publish.word(),
                publish.name(),
                publish.value(),
                span,
            ),
            Statement::Check(check) => match check.block() {
                Some(block) => self.check_block(check.name(), block, span),
                None => self.named_form("check", check.name(), check.value(), span),
            },
            Statement::Block(block)
                if self
                    .collection(&block.keyword())
                    .is_some_and(|c| c.scope.is_some()) =>
            {
                let collection = self.collection(&block.keyword()).expect("checked above");
                self.scope_block(collection, block, span);
            }
            Statement::Block(block) => {
                let lowered = self
                    .hook
                    .entry_forms()
                    .and_then(|forms| forms.lower_block(block, self.hook));
                match lowered {
                    Some(Ok(entry)) => self.block_entry(entry, span),
                    Some(Err(error)) => self.diagnostics.push(lower_error(error)),
                    None => self.diagnostics.push(diagnostic(
                        "lang.statement.unknown",
                        span,
                        format!(
                            "`{}` does not start a statement in a {}",
                            block.keyword(),
                            self.label()
                        ),
                    )),
                }
            }
            Statement::Use(declaration) => {
                let message = match (declaration.symbol(), declaration.alias()) {
                    (Some((_, symbol)), Some(alias)) => format!(
                        "`use` is replaced by `instance`: import `{}` at the top of the file and write `instance {} : {} = {{ … }}`",
                        symbol.text(),
                        alias.text(),
                        symbol.text()
                    ),
                    _ => "`use` is replaced by `import` and `instance <name> : <type> = { … }`"
                        .to_string(),
                };
                let _ = &declaration;
                self.diagnostics
                    .push(diagnostic("lang.import.use_replaced", span, message));
            }
            Statement::Assignment(assignment) => {
                let target = assignment.target();
                if assignment.relation() != ast::Relation::Equal || target.len() != 1 {
                    self.diagnostics.push(diagnostic(
                        "lang.statement.expected_assignment",
                        assignment.target_span(),
                        format!("expected `<field> = <value>` in a {}", self.label()),
                    ));
                    return;
                }
                let word = target[0].clone();
                if let Some(collection) = self.collection(&word) {
                    if let Some(relation) = collection.relation {
                        self.diagnostics.push(diagnostic(
                            "lang.statement.assign_relation",
                            assignment.target_span(),
                            format!(
                                "a {word} is assigned with the relation `assign <{}> to <{}>`",
                                relation.value, relation.target
                            ),
                        ));
                        return;
                    }
                    if collection.id.is_some() {
                        self.diagnostics.push(diagnostic(
                            "lang.statement.entry_form",
                            assignment.target_span(),
                            format!("`{word}` entries are written `{word} <name> = <value>`"),
                        ));
                        return;
                    }
                    self.entry(collection, None, None, assignment.value(), span);
                    return;
                }
                self.field(&word, assignment.target_span(), assignment.value(), span);
            }
            Statement::Link(link) => self.link(link, span),
            Statement::Fea(node) if node.kind() == crate::tree::NodeKind::PropertyAssignment => {
                if let Some(assign) = ast::Assign::cast(node.clone()) {
                    self.assign(&assign, span);
                }
            }
            other => {
                let word = match other {
                    Statement::Command(command) => command.word(),
                    _ => other
                        .syntax()
                        .first_child_token()
                        .map(|t| t.text().to_string())
                        .unwrap_or_default(),
                };
                self.diagnostics.push(diagnostic(
                    "lang.statement.unknown",
                    span,
                    format!("`{word}` does not start a statement in a {}", self.label()),
                ));
            }
        }
    }

    fn label(&self) -> String {
        self.grammar.dialect.spec().label.to_lowercase()
    }

    /// The word of the scope collection whose blocks hold `word`'s entries.
    fn scope_of(&self, word: &str) -> Option<&'static str> {
        self.grammar
            .collections
            .iter()
            .find(|c| c.scope.is_some_and(|scope| scope.children.contains(&word)))
            .map(|c| c.word)
    }

    /// `sheet s1 { format = a3  view front = … }`: the scope's own fields, then the entries
    /// written inside it, each naming the scope through its back field.
    fn scope_block(
        &mut self,
        collection: &'static Collection,
        block: &ast::BlockStatement,
        span: Span,
    ) {
        let scope = collection.scope.expect("a scope collection");
        let word = collection.word;
        if self.scope.is_some() {
            self.diagnostics.push(diagnostic(
                "lang.scope.nested",
                span,
                format!("a `{word}` is not written inside another scope"),
            ));
            return;
        }
        let Some(name) = block.name() else {
            self.diagnostics.push(diagnostic(
                "lang.scope.unnamed",
                block.keyword_span(),
                format!("a `{word}` needs a name: `{word} <name> {{ … }}`"),
            ));
            return;
        };
        if let Some(clause) = block.clauses().first() {
            self.diagnostics.push(diagnostic(
                "lang.statement.unexpected_clause",
                clause.span(),
                format!("a `{word}` takes no clauses"),
            ));
            return;
        }
        let name = name.text();
        let Some((site, json_path)) = self.place(collection, Some(&name), span) else {
            return;
        };
        let statements = block.block().map(|b| b.statements()).unwrap_or_default();
        let mut fields: Vec<(String, Json)> = Vec::new();
        let mut written: Written = Vec::new();
        let mut inner = Vec::new();
        for statement in statements {
            let field = match &statement {
                Statement::Assignment(assignment)
                    if assignment.relation() == ast::Relation::Equal
                        && assignment.target().len() == 1
                        && !scope.children.contains(&assignment.target()[0].as_str()) =>
                {
                    Some(assignment.clone())
                }
                _ => None,
            };
            let Some(assignment) = field else {
                inner.push(statement);
                continue;
            };
            let key = assignment.target()[0].clone();
            if key == scope.back || collection.id == Some(key.as_str()) {
                self.diagnostics.push(diagnostic(
                    "lang.statement.not_assignable",
                    assignment.target_span(),
                    format!("`{key}` is not set by assignment"),
                ));
                continue;
            }
            if fields.iter().any(|(existing, _)| *existing == key) {
                self.diagnostics.push(diagnostic(
                    "lang.record.duplicate_field",
                    assignment.target_span(),
                    format!("`{key}` is set twice"),
                ));
                continue;
            }
            let Some(value) = assignment.value() else {
                continue;
            };
            let mut spans = Vec::new();
            let lowered = crate::json::lower_field(&key, &value, self.hook, None, &key, &mut spans);
            self.record_spans(&site, &json_path, spans);
            match lowered {
                Ok(item) => {
                    written.push((key.clone(), item.clone(), value.span()));
                    fields.push((key, item));
                }
                Err(error) => self.diagnostics.push(lower_error(error)),
            }
        }
        let head_end = block.block().map_or(span.end, |b| b.span().start);
        let head_span = Span {
            start: span.start,
            end: head_end,
        };
        self.push_entry(
            collection,
            Some(name.clone()),
            None,
            site.clone(),
            &json_path,
            span,
            head_span,
            None,
            fields,
            written,
        );
        self.scope = Some((scope, name, site));
        for statement in inner {
            let child = match &statement {
                Statement::Value(value) => Some(value.keyword()),
                Statement::Block(block) => Some(block.keyword()),
                _ => None,
            };
            if !child
                .as_deref()
                .is_some_and(|c| scope.children.contains(&c))
            {
                let at = statement.span();
                let child = child.unwrap_or_else(|| {
                    statement
                        .syntax()
                        .first_child_token()
                        .map(|t| t.text().to_string())
                        .unwrap_or_default()
                });
                self.diagnostics.push(diagnostic("lang.scope.misplaced", 
                    at,
                    format!(
                        "a `{word}` holds `<field> = <value>` and {}; `{child}` is written outside it",
                        scope
                            .children
                            .iter()
                            .map(|c| format!("`{c}`"))
                            .collect::<Vec<_>>()
                            .join(", ")
                    ),
                ));
                continue;
            }
            self.statement(&statement);
        }
        self.scope = None;
    }

    fn named_form(&mut self, word: &str, name: Option<ast::Name>, value: Option<Expr>, span: Span) {
        match self.collection(word).filter(|c| c.id.is_some()) {
            Some(collection) => {
                let name = name.map(|n| n.text()).unwrap_or_default();
                self.entry(collection, Some(name), None, value, span);
            }
            None => self.diagnostics.push(diagnostic(
                "lang.statement.unknown",
                span,
                format!("`{word}` does not start a statement in a {}", self.label()),
            )),
        }
    }

    fn lower(
        &mut self,
        expr: &Expr,
        site: &str,
        json_path: &str,
    ) -> Result<Json, FeaSyntaxDiagnostic> {
        let mut spans = Vec::new();
        let result = lower_expr(expr, self.hook, "", &mut spans);
        self.record_spans(site, json_path, spans);
        result.map_err(lower_error)
    }

    fn record_spans(&mut self, site: &str, json_path: &str, spans: Vec<(String, Span)>) {
        for (path, span) in spans {
            if !path.is_empty() {
                self.spans.entry(format!("{site}#{path}")).or_insert(span);
            }
            let full = if path.is_empty() {
                json_path.to_string()
            } else if path.starts_with('[') {
                format!("{json_path}{path}")
            } else {
                join_path(json_path, &path)
            };
            self.json_spans.push((full, span));
        }
    }

    /// The site key and JSON path the next entry of `collection` named `name` takes, or
    /// `None` (with a diagnostic) when the name is taken.
    fn place(
        &mut self,
        collection: &'static Collection,
        name: Option<&str>,
        span: Span,
    ) -> Option<(String, String)> {
        let entries = self.collections.entry(collection.field).or_default();
        let index = entries.len();
        let same_name = name.map_or(0, |name| {
            entries
                .iter()
                .filter(|entry| {
                    collection
                        .id
                        .and_then(|id| entry.get(id))
                        .and_then(Json::as_str)
                        == Some(name)
                })
                .count()
        });
        let site = match name {
            Some(name) if same_name > 0 && !collection.unique => {
                format!("{}.{name}~{}", collection.site, same_name + 1)
            }
            Some(name) => format!("{}.{name}", collection.site),
            None => format!("{}[{index}]", collection.site),
        };
        if let Some(name) = name.filter(|_| same_name > 0 && collection.unique) {
            self.diagnostics.push(diagnostic(
                "lang.declaration.duplicate_name",
                span,
                format!("`{} {name}` is declared twice", collection.word),
            ));
            return None;
        }
        Some((site, format!("{}[{index}]", collection.field)))
    }

    /// Adds an entry: its name, its type and the fields its value gave.
    #[allow(clippy::too_many_arguments)]
    fn push_entry(
        &mut self,
        collection: &'static Collection,
        name: Option<String>,
        type_text: Option<String>,
        site: String,
        json_path: &str,
        span: Span,
        head_span: Span,
        value_span: Option<Span>,
        rest: Vec<(String, Json)>,
        written: Written,
    ) {
        let mut fields: Vec<(String, Json)> = Vec::new();
        let inside = self
            .scope
            .as_ref()
            .filter(|(scope, _, _)| scope.children.contains(&collection.word))
            .map(|(scope, name, site)| (scope.back, name.clone(), site.clone()));
        if let Some(outer) = self.scope_of(collection.word).filter(|_| inside.is_none()) {
            self.private_next = false;
            self.diagnostics.push(diagnostic(
                "lang.scope.misplaced",
                span,
                format!(
                    "a `{}` is written inside its {outer}: `{outer} <name> {{ {} … }}`",
                    collection.word, collection.word
                ),
            ));
            return;
        }
        if let (Some(id), Some(name)) = (collection.id, name) {
            fields.push((id.to_string(), Json::String(name)));
        }
        if std::mem::take(&mut self.private_next) {
            fields.push((PRIVATE_FIELD.to_string(), Json::Bool(true)));
        }
        if let Some(type_text) = type_text {
            match collection.type_field {
                Some(field) => fields.push((field.to_string(), Json::String(type_text))),
                None => {
                    self.diagnostics.push(diagnostic(
                        "lang.statement.unexpected_type",
                        span,
                        format!("`{}` entries take no type", collection.word),
                    ));
                    return;
                }
            }
        }
        if let Some((back, scope_name, _)) = &inside {
            if rest.iter().any(|(key, _)| key == back) {
                self.private_next = false;
                self.diagnostics.push(diagnostic("lang.scope.redundant_field", 
                    value_span.unwrap_or(span),
                    format!(
                        "`{back}` comes from the enclosing `{back} {scope_name} {{ … }}`; leave it out"
                    ),
                ));
                return;
            }
            fields.push((back.to_string(), Json::String(scope_name.clone())));
        }
        for (key, item) in rest {
            if fields.iter().any(|(existing, _)| *existing == key) {
                self.diagnostics.push(diagnostic(
                    "lang.record.duplicate_field",
                    value_span.unwrap_or(span),
                    format!("`{key}` is given twice"),
                ));
                return;
            }
            fields.push((key, item));
        }
        self.spans.insert(site.clone(), span);
        self.json_spans.push((json_path.to_string(), span));
        self.entries.push(ParsedEntry {
            site,
            field: collection.field.to_string(),
            span,
            head: normalize(&self.source[head_span.start..head_span.end]),
            head_span,
            value_span,
            written: Some(written),
            scope: inside.map(|(_, _, site)| site),
        });
        self.collections
            .entry(collection.field)
            .or_default()
            .push(Json::Object(fields));
    }

    fn entry(
        &mut self,
        collection: &'static Collection,
        name: Option<String>,
        type_text: Option<String>,
        value: Option<Expr>,
        span: Span,
    ) {
        let Some((site, json_path)) = self.place(collection, name.as_deref(), span) else {
            return;
        };
        let Some(value) = value else {
            self.diagnostics.push(diagnostic(
                "lang.statement.missing_value",
                span,
                format!("`{}` needs `= <value>`", collection.word),
            ));
            return;
        };
        match self.entry_value(collection, &value, &site, &json_path) {
            Ok((rest, written)) => {
                let head_span = Span {
                    start: span.start,
                    end: value.span().start,
                };
                self.push_entry(
                    collection,
                    name,
                    type_text,
                    site,
                    &json_path,
                    span,
                    head_span,
                    Some(value.span()),
                    rest,
                    written,
                );
            }
            Err(error) => self.diagnostics.push(error),
        }
    }

    /// An entry a front end read from its own statement form.
    fn block_entry(&mut self, block: BlockEntry, span: Span) {
        let Some(collection) = self.collection(&block.word) else {
            self.diagnostics.push(diagnostic(
                "lang.statement.unknown",
                span,
                format!(
                    "`{}` does not start a statement in a {}",
                    block.word,
                    self.label()
                ),
            ));
            return;
        };
        let Some((site, json_path)) = self.place(collection, block.name.as_deref(), span) else {
            return;
        };
        let spans: Vec<(String, Span)> = block.spans;
        for (path, at) in &spans {
            if !path.is_empty() {
                let site_path = match collection.tagged {
                    Some(tagged) => path
                        .strip_prefix(tagged.field)
                        .and_then(|rest| rest.strip_prefix('.'))
                        .unwrap_or(path),
                    None => path,
                };
                self.spans
                    .entry(format!("{site}#{site_path}"))
                    .or_insert(*at);
            }
            self.json_spans.push((
                if path.is_empty() {
                    json_path.clone()
                } else {
                    join_path(&json_path, path)
                },
                *at,
            ));
        }
        let head_span = Span {
            start: span.start,
            end: block.head_end.clamp(span.start, span.end),
        };
        self.push_entry(
            collection,
            block.name,
            None,
            site,
            &json_path,
            span,
            head_span,
            block.value_span,
            block.fields,
            block.written,
        );
    }

    /// The entry's fields besides its name and type.
    fn entry_value(
        &mut self,
        collection: &'static Collection,
        value: &Expr,
        site: &str,
        json_path: &str,
    ) -> Result<(Vec<(String, Json)>, Written), FeaSyntaxDiagnostic> {
        if let (Some(tagged), Expr::Call(call)) = (collection.tagged, value) {
            return self.tagged_call(collection, tagged, call, site, json_path);
        }
        let record = matches!(value, Expr::Record(_) | Expr::PrefixApplication(_));
        if record
            && !self.hook.entry_forms().is_none_or(|forms| {
                forms.record_forms(collection.word, collection.tagged.is_some())
            })
        {
            return Err(diagnostic(
                "lang.value.expected_form",
                value.span(),
                if collection.tagged.is_some() {
                    format!(
                        "write `{}` entries in the call form: `{} <name> = <kind>(<field> = <value>, …)`",
                        collection.word, collection.word
                    )
                } else {
                    format!(
                        "`{}` entries are not written as records here",
                        collection.word
                    )
                },
            ));
        }
        if let (Some(tagged), Expr::PrefixApplication(application)) = (collection.tagged, value) {
            let tag = match application.callee() {
                Some(Expr::Reference(reference)) if reference.segments().len() == 1 => {
                    reference.segments().remove(0)
                }
                _ => {
                    return Err(diagnostic(
                        "lang.value.expected_form",
                        value.span(),
                        "expected `<kind> { … }`",
                    ))
                }
            };
            let Some(Expr::Record(record)) = application.argument() else {
                return Err(diagnostic(
                    "lang.value.expected_form",
                    value.span(),
                    format!("expected `{tag} {{ … }}`"),
                ));
            };
            let mut spans = Vec::new();
            let entries = lower_record(&record, self.hook, "", &mut spans).map_err(lower_error);
            let kind_path = join_path(json_path, tagged.field);
            let (extras, kind_spans): (Vec<_>, Vec<_>) =
                spans.into_iter().partition(|(path, _)| {
                    tagged.extras.iter().any(|extra| {
                        path == extra
                            || path.starts_with(&format!("{extra}."))
                            || path.starts_with(&format!("{extra}["))
                    })
                });
            for (path, span) in &kind_spans {
                if !path.is_empty() {
                    self.spans.entry(format!("{site}#{path}")).or_insert(*span);
                }
                self.json_spans.push((
                    if path.is_empty() {
                        kind_path.clone()
                    } else {
                        join_path(&kind_path, path)
                    },
                    *span,
                ));
            }
            let written = written_values(&entries, &kind_spans, &extras);
            self.record_spans(site, json_path, extras);
            let entries = entries?;
            let mut kind = vec![(tagged.tag.to_string(), Json::String(tag))];
            let mut out = Vec::new();
            for (key, item) in entries {
                if tagged.extras.contains(&key.as_str()) {
                    out.push((key, item));
                } else {
                    kind.push((key, item));
                }
            }
            out.insert(0, (tagged.field.to_string(), Json::Object(kind)));
            return Ok((out, written));
        }
        if let Expr::Record(record) = value {
            let explicit = match collection.value_field {
                Some(field) => record
                    .entries()
                    .iter()
                    .any(|entry| entry.name().is_some_and(|n| n.text() == field)),
                None => true,
            };
            if explicit {
                let mut spans = Vec::new();
                let entries = lower_record(record, self.hook, "", &mut spans).map_err(lower_error);
                let written = written_values(&entries, &spans, &[]);
                self.record_spans(site, json_path, spans);
                return entries.map(|entries| (entries, written));
            }
        }
        match collection.value_field {
            Some(field) => {
                let item = self.lower(value, site, &join_path(json_path, field))?;
                self.spans
                    .entry(format!("{site}#{field}"))
                    .or_insert(value.span());
                Ok((
                    vec![(field.to_string(), item.clone())],
                    vec![(field.to_string(), item, value.span())],
                ))
            }
            None => Err(diagnostic(
                "lang.value.expected_form",
                value.span(),
                format!("expected `{} … = {{ … }}`", collection.word),
            )),
        }
    }

    /// `<tag>(<arguments>)` or `<tag>.<variant>(<arguments>)`: a tagged entry in the call
    /// form, through the front end's [`EntryForms::desugar`].
    fn tagged_call(
        &mut self,
        collection: &'static Collection,
        tagged: Tagged,
        call: &ast::Call,
        site: &str,
        json_path: &str,
    ) -> Result<(Vec<(String, Json)>, Written), FeaSyntaxDiagnostic> {
        let callee = match call.callee() {
            Some(Expr::Reference(reference)) => reference,
            _ => {
                return Err(diagnostic(
                    "lang.value.expected_form",
                    call.span(),
                    "expected `<kind>(…)`",
                ))
            }
        };
        let callee_span = callee.span();
        let segments = callee.segments();
        let forms = self.hook.entry_forms();
        let (tag, variant) = match segments.as_slice() {
            [tag] => (tag.clone(), None),
            [tag, variant] => match forms.and_then(|f| f.subtag(collection.word, tag)) {
                Some(key) => (tag.clone(), Some((key, variant.clone()))),
                // `shop.boss(…)`: a name the namespace import `shop` brings in.
                None if self.namespaces.contains(tag) => (format!("{tag}.{variant}"), None),
                None => {
                    return Err(diagnostic(
                        "lang.value.expected_form",
                        callee_span,
                        format!("`{tag}` has no kinds written `{tag}.<kind>`"),
                    ))
                }
            },
            _ => {
                return Err(diagnostic(
                    "lang.value.expected_form",
                    callee_span,
                    "expected `<kind>(…)`",
                ))
            }
        };
        let mut spans = Vec::new();
        let arguments =
            lower_arguments(call, self.hook, Some(&tag), "", &mut spans).map_err(lower_error)?;
        let mut written: Written = Vec::new();
        if let Some((key, variant)) = &variant {
            written.push((key.to_string(), Json::String(variant.clone()), callee_span));
        }
        for (key, value) in &arguments {
            let span = spans
                .iter()
                .find(|(path, _)| path == key)
                .map_or(call.span(), |(_, span)| *span);
            written.push((key.clone(), value.clone(), span));
        }
        let (fields, moved) = match forms {
            Some(forms) => forms
                .desugar(collection.word, &tag, arguments)
                .map_err(|message| diagnostic("lang.value.invalid_form", call.span(), message))?,
            None => (arguments, Vec::new()),
        };
        // Spans follow the arguments to the model paths they fill.
        let spans: Vec<(String, Span)> = spans
            .into_iter()
            .map(|(path, span)| {
                for (key, target) in &moved {
                    if path == *key {
                        return (target.clone(), span);
                    }
                    if let Some(rest) = path.strip_prefix(key.as_str()) {
                        if rest.starts_with('.') || rest.starts_with('[') {
                            return (format!("{target}{rest}"), span);
                        }
                    }
                }
                (path, span)
            })
            .collect();
        let kind_path = join_path(json_path, tagged.field);
        let is_extra = |path: &str| {
            tagged.extras.iter().any(|extra| {
                path == *extra
                    || path.starts_with(&format!("{extra}."))
                    || path.starts_with(&format!("{extra}["))
            })
        };
        let mut kind = vec![(tagged.tag.to_string(), Json::String(tag))];
        if let Some((key, variant)) = variant {
            kind.push((key.to_string(), Json::String(variant)));
        }
        let mut out = Vec::new();
        for (key, item) in fields {
            if tagged.extras.contains(&key.as_str()) {
                out.push((key, item));
            } else if kind.iter().any(|(existing, _)| *existing == key) {
                return Err(diagnostic(
                    "lang.record.duplicate_field",
                    call.span(),
                    format!("`{key}` is given twice"),
                ));
            } else {
                kind.push((key, item));
            }
        }
        for (path, span) in spans {
            if !path.is_empty() {
                self.spans.entry(format!("{site}#{path}")).or_insert(span);
            }
            let full = if is_extra(&path) {
                join_path(json_path, &path)
            } else if path.is_empty() {
                kind_path.clone()
            } else {
                join_path(&kind_path, &path)
            };
            self.json_spans.push((full, span));
        }
        out.insert(0, (tagged.field.to_string(), Json::Object(kind)));
        Ok((out, written))
    }

    /// `check <name> { <field> = <value> … }`: the block form of `check <name> = { … }`.
    fn check_block(&mut self, name: Option<ast::Name>, block: ast::Block, span: Span) {
        let Some(collection) = self.collection("check").filter(|c| c.id.is_some()) else {
            self.diagnostics.push(diagnostic(
                "lang.statement.unknown",
                span,
                format!("`check` does not start a statement in a {}", self.label()),
            ));
            return;
        };
        let name = name.map(|n| n.text()).unwrap_or_default();
        let Some((site, json_path)) = self.place(collection, Some(&name), span) else {
            return;
        };
        let mut rest: Vec<(String, Json)> = Vec::new();
        let mut written: Written = Vec::new();
        for statement in block.statements() {
            let Statement::Assignment(assignment) = &statement else {
                self.diagnostics.push(diagnostic(
                    "lang.statement.expected_assignment",
                    statement.span(),
                    "a check's block holds `<field> = <value>` lines",
                ));
                return;
            };
            let target = assignment.target();
            let (true, [key], Some(value)) = (
                assignment.relation() == ast::Relation::Equal,
                target.as_slice(),
                assignment.value(),
            ) else {
                self.diagnostics.push(diagnostic(
                    "lang.statement.expected_assignment",
                    assignment.target_span(),
                    "expected `<field> = <value>`",
                ));
                return;
            };
            if rest.iter().any(|(existing, _)| existing == key) {
                self.diagnostics.push(diagnostic(
                    "lang.record.duplicate_field",
                    assignment.target_span(),
                    format!("`{key}` is given twice"),
                ));
                return;
            }
            let mut spans = Vec::new();
            match crate::json::lower_field(key, &value, self.hook, None, key, &mut spans) {
                Ok(item) => {
                    self.record_spans(&site, &json_path, spans);
                    written.push((key.clone(), item.clone(), value.span()));
                    rest.push((key.clone(), item));
                }
                Err(error) => {
                    self.diagnostics.push(lower_error(error));
                    return;
                }
            }
        }
        let head_span = Span {
            start: span.start,
            end: block.span().start,
        };
        self.push_entry(
            collection,
            Some(name),
            None,
            site,
            &json_path,
            span,
            head_span,
            Some(block.span()),
            rest,
            written,
        );
    }

    fn field(&mut self, word: &str, target: Span, value: Option<Expr>, span: Span) {
        let reserved = [self.grammar.name_field, self.grammar.path_field]
            .into_iter()
            .flatten()
            .chain(self.grammar.collections.iter().map(|c| c.field))
            .chain(self.grammar.links.map(|l| l.field));
        if reserved.into_iter().any(|field| field == word) {
            self.diagnostics.push(diagnostic(
                "lang.statement.not_assignable",
                target,
                format!("`{word}` is not set by assignment"),
            ));
            return;
        }
        if self.fields.iter().any(|(existing, _)| existing == word) {
            self.diagnostics.push(diagnostic(
                "lang.record.duplicate_field",
                target,
                format!("`{word}` is set twice"),
            ));
            return;
        }
        let Some(value) = value else {
            return;
        };
        let site = word.to_string();
        self.spans.insert(site.clone(), span);
        match self.lower(&value, &site, word) {
            Ok(item) => {
                let head_span = Span {
                    start: span.start,
                    end: value.span().start,
                };
                self.entries.push(ParsedEntry {
                    site,
                    field: word.to_string(),
                    span,
                    head: normalize(&self.source[head_span.start..head_span.end]),
                    head_span,
                    value_span: Some(value.span()),
                    written: Some(vec![(String::new(), item.clone(), value.span())]),
                    scope: None,
                });
                self.fields.push((word.to_string(), item));
            }
            Err(error) => self.diagnostics.push(error),
        }
    }

    /// `assign <value> to <target>`: an entry of the collection that takes the relation.
    fn assign(&mut self, assign: &ast::Assign, span: Span) {
        let Some(collection) = self
            .grammar
            .collections
            .iter()
            .find(|collection| collection.relation.is_some())
        else {
            self.diagnostics.push(diagnostic(
                "lang.statement.assign_not_allowed",
                span,
                format!("a {} takes no `assign`", self.label()),
            ));
            return;
        };
        let relation = collection.relation.expect("found above");
        let (Some(value), Some(target)) = (assign.value(), assign.target()) else {
            return;
        };
        let Some((site, json_path)) = self.place(collection, None, span) else {
            return;
        };
        let mut rest = Vec::new();
        let mut written = Vec::new();
        for (key, expr) in [(relation.target, &target), (relation.value, &value)] {
            let mut spans = Vec::new();
            let path = join_path(&json_path, key);
            match crate::json::lower_field(key, expr, self.hook, None, key, &mut spans) {
                Ok(item) => {
                    self.record_spans(&site, &json_path, spans);
                    self.json_spans.push((path, expr.span()));
                    written.push((key.to_string(), item.clone(), expr.span()));
                    rest.push((key.to_string(), item));
                }
                Err(error) => {
                    self.diagnostics.push(lower_error(error));
                    return;
                }
            }
        }
        let head_span = Span {
            start: span.start,
            end: value.span().start,
        };
        self.push_entry(
            collection,
            None,
            None,
            site,
            &json_path,
            span,
            head_span,
            Some(Span {
                start: value.span().start,
                end: target.span().end,
            }),
            rest,
            written,
        );
    }

    fn link(&mut self, link: &ast::Link, span: Span) {
        let Some(grammar) = self.grammar.links else {
            self.diagnostics.push(diagnostic(
                "lang.link.not_allowed",
                span,
                format!("a {} takes no links", self.label()),
            ));
            return;
        };
        let kind = link.kind().map(|k| k.text()).unwrap_or_default();
        let from = match link.from() {
            Some(Expr::Reference(reference)) if reference.segments().len() == 2 => {
                reference.segments()
            }
            other => {
                let at = other.map_or(span, |e| e.span());
                self.diagnostics.push(diagnostic(
                    "lang.link.invalid",
                    at,
                    "a link starts from `<kind>.<name>` (`feature.body`)",
                ));
                return;
            }
        };
        let to = match link.to() {
            Some(Expr::String(string)) => string.value(),
            other => {
                let at = other.map_or(span, |e| e.span());
                self.diagnostics.push(diagnostic(
                    "lang.link.invalid",
                    at,
                    "a link goes to a quoted item path or URI",
                ));
                return;
            }
        };
        let entries = self.collections.entry(grammar.field).or_default();
        let index = entries.len();
        self.entries.push(ParsedEntry {
            site: format!("{}[{index}]", grammar.site),
            field: grammar.field.to_string(),
            span,
            head: normalize(&self.source[span.start..span.end]),
            head_span: span,
            value_span: None,
            written: None,
            scope: None,
        });
        self.spans
            .insert(format!("{}[{index}]", grammar.site), span);
        self.json_spans
            .push((format!("{}[{index}]", grammar.field), span));
        entries.push(Json::Object(vec![
            (grammar.kind.to_string(), Json::String(kind)),
            (
                grammar.from.to_string(),
                Json::Object(vec![
                    (grammar.from_tag.to_string(), Json::String(from[0].clone())),
                    (from[0].clone(), Json::String(from[1].clone())),
                ]),
            ),
            (grammar.to.to_string(), Json::String(to)),
        ]));
    }
}

// ------------------------------------------------------------------------------------ printing

/// Why a model could not be printed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrintError(pub String);

impl std::fmt::Display for PrintError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for PrintError {}

/// Prints a model (its JSON form) as source. `name` is the declaration's name when the
/// grammar keeps no name field (the file stem).
pub fn print_document(
    grammar: &DocumentGrammar,
    model: &dyn DocumentModel,
    json: &Json,
    uses: &[UseItem],
    name: &str,
    hook: &dyn ValueSyntax,
) -> Result<String, PrintError> {
    let Json::Object(fields) = json else {
        return Err(PrintError("a document is a JSON object".into()));
    };
    let canonical = model
        .normalize(json)
        .ok_or_else(|| PrintError("the model does not deserialise".into()))?
        .to_value();
    let _imports = ImportsGuard::begin(uses);
    let mut out = String::new();
    let declaration_name = match grammar.name_field.and_then(|field| json.get(field)) {
        Some(Json::String(text)) => text.clone(),
        Some(_) => return Err(PrintError("the declaration name is not text".into())),
        None => name.to_string(),
    };
    if !is_bare_word(&declaration_name) {
        return Err(PrintError(format!(
            "`{declaration_name}` cannot be written as a name"
        )));
    }
    let mut body: Vec<String> = Vec::new();
    let mut groups_written = Vec::new();
    for collection in grammar.collections {
        let Some(Json::Array(entries)) = json.get(collection.field) else {
            continue;
        };
        let mut group = Vec::new();
        for (index, entry) in entries.iter().enumerate() {
            let elider = Elider::for_entry(
                grammar, collection, index, entry, json, &canonical, model, hook,
            );
            if let Some(scope) = collection.scope {
                group.push(print_scope(
                    grammar, collection, scope, entry, &elider, json, &canonical, model, hook,
                )?);
                continue;
            }
            if let Some(outer) = grammar.collections.iter().find(|c| {
                c.scope
                    .is_some_and(|scope| scope.children.contains(&collection.word))
            }) {
                // Printed inside its scope; an entry naming no scope has nowhere to go.
                let back = outer.scope.expect("a scope collection").back;
                let named = entry.get(back).and_then(Json::as_str);
                let found = named.is_some_and(|name| {
                    matches!(json.get(outer.field), Some(Json::Array(scopes)) if scopes.iter().any(|s| {
                        outer.id.and_then(|id| s.get(id)).and_then(Json::as_str) == Some(name)
                    }))
                });
                if !found {
                    return Err(PrintError(format!(
                        "a `{}` belongs to a `{}`, and `{}` names none",
                        collection.word,
                        outer.word,
                        named.unwrap_or("")
                    )));
                }
                continue;
            }
            group.push(print_entry(collection, entry, &elider, hook)?);
        }
        if !group.is_empty() {
            groups_written.push(group);
        }
    }
    if let Some(links) = grammar.links {
        if let Some(Json::Array(entries)) = json.get(links.field) {
            let mut group = Vec::new();
            for entry in entries {
                group.push(print_link(&links, entry)?);
            }
            if !group.is_empty() {
                groups_written.push(group);
            }
        }
    }
    let mut extra = Vec::new();
    for (key, value) in fields {
        let handled = [grammar.name_field, grammar.path_field]
            .into_iter()
            .flatten()
            .chain(grammar.collections.iter().map(|c| c.field))
            .chain(grammar.links.map(|l| l.field))
            .any(|field| field == key);
        if handled || removable(json, &[Step::Key(key.clone())], &canonical, model) {
            continue;
        }
        if !is_bare_word(key) {
            return Err(PrintError(format!(
                "the field `{key}` cannot be written as a name"
            )));
        }
        extra.push(format!("{key} = {}", print_json(value, hook, 1)));
    }
    if !extra.is_empty() {
        groups_written.push(extra);
    }
    for (index, group) in groups_written.into_iter().enumerate() {
        if index > 0 {
            body.push(String::new());
        }
        body.extend(group);
    }
    out.push_str(&format!("{} {declaration_name} {{\n", grammar.declaration));
    for statement in body {
        if statement.is_empty() {
            out.push('\n');
            continue;
        }
        out.push_str(INDENT);
        out.push_str(&indent_lines(&statement));
        out.push('\n');
    }
    out.push_str("}\n");
    let imports = print_imports(&ImportsGuard::take());
    if imports.is_empty() {
        return Ok(out);
    }
    Ok(format!("{}\n\n{out}", imports.join("\n")))
}

thread_local! {
    /// While a document prints: its imports (the parsed ones first, then those the body names),
    /// each with whether the body named it.
    static IMPORTS: std::cell::RefCell<Option<Vec<(UseItem, bool)>>> =
        const { std::cell::RefCell::new(None) };
}

/// Keeps the import list of the document being printed; clears it when dropped.
struct ImportsGuard;

impl ImportsGuard {
    fn begin(uses: &[UseItem]) -> Self {
        IMPORTS.with(|cell| {
            *cell.borrow_mut() = Some(uses.iter().map(|u| (u.clone(), false)).collect())
        });
        ImportsGuard
    }

    /// The imports to print: a parsed import of a design the body no longer names is left out.
    fn take() -> Vec<UseItem> {
        IMPORTS
            .with(|cell| cell.borrow_mut().take().unwrap_or_default())
            .into_iter()
            .filter(|(item, named)| {
                *named || item.symbol.is_none() || kind_of_path(&item.from).is_none()
            })
            .map(|(item, _)| item)
            .collect()
    }
}

impl Drop for ImportsGuard {
    fn drop(&mut self) {
        IMPORTS.with(|cell| *cell.borrow_mut() = None);
    }
}

/// The local name a printed document writes for the design `name` that `from` holds (pinned to
/// `revision`), with its import added to the head of the file. A local name another printed
/// import already gives takes a numbered alias (`bracket_2`); a parsed import the body no
/// longer names gives up its name. Outside a document print: `name`.
pub fn import_name(name: &str, from: &str, revision: Option<&str>) -> String {
    IMPORTS.with(|cell| {
        let mut cell = cell.borrow_mut();
        let Some(items) = cell.as_mut() else {
            return name.to_string();
        };
        let local = |item: &UseItem| {
            item.alias
                .clone()
                .or_else(|| item.symbol.as_ref().map(|(_, n)| n.clone()))
        };
        // A local name is taken by an import that prints: one the body names, or one `take`
        // keeps unnamed (a namespace, or an import from a folder).
        let taken = |items: &[(UseItem, bool)], alias: &str, except: Option<usize>| {
            items.iter().enumerate().any(|(i, (item, named))| {
                Some(i) != except
                    && (*named || item.symbol.is_none() || kind_of_path(&item.from).is_none())
                    && local(item).as_deref() == Some(alias)
            })
        };
        let fresh = |items: &[(UseItem, bool)], except: Option<usize>| {
            let mut alias = name.to_string();
            let mut n = 2;
            while taken(items, &alias, except) {
                alias = format!("{name}_{n}");
                n += 1;
            }
            alias
        };
        if let Some(at) = items.iter().position(|(item, _)| {
            item.symbol.as_ref().is_some_and(|(_, n)| n == name)
                && item.from == from
                && item.revision.as_deref() == revision
        }) {
            let current = local(&items[at].0).unwrap_or_else(|| name.to_string());
            if !items[at].1 && taken(items, &current, Some(at)) {
                // Another import already prints this local name: this one takes an alias.
                let alias = fresh(items, Some(at));
                items[at].0.alias = (alias != name).then(|| alias.clone());
            }
            items[at].1 = true;
            return local(&items[at].0).unwrap_or_else(|| name.to_string());
        }
        let alias = fresh(items, None);
        items.push((
            UseItem {
                symbol: Some((
                    kind_of_path(from).unwrap_or_default().to_string(),
                    name.to_string(),
                )),
                from: from.to_string(),
                alias: (alias != name).then(|| alias.clone()),
                revision: revision.map(str::to_string),
                span: Span::default(),
            },
            true,
        ));
        alias
    })
}

#[derive(Debug, Clone)]
enum Step {
    Key(String),
    Index(usize),
}

fn without(json: &Json, path: &[Step]) -> Json {
    let mut copy = json.clone();
    let (last, parents) = path.split_last().expect("a non-empty path");
    let mut node = &mut copy;
    for step in parents {
        node = match (step, node) {
            (Step::Key(key), Json::Object(entries)) => {
                &mut entries
                    .iter_mut()
                    .find(|(k, _)| k == key)
                    .expect("the path exists")
                    .1
            }
            (Step::Index(index), Json::Array(items)) => &mut items[*index],
            _ => unreachable!("the path follows the value"),
        };
    }
    if let (Step::Key(key), Json::Object(entries)) = (last, node) {
        entries.retain(|(k, _)| k != key);
    }
    copy
}

/// Whether the field at `path` can be left out without changing the model.
fn removable(
    json: &Json,
    path: &[Step],
    canonical: &serde_json::Value,
    model: &dyn DocumentModel,
) -> bool {
    model
        .normalize(&without(json, path))
        .is_some_and(|normalized| normalized.to_value() == *canonical)
}

/// Leaves out an entry's fields, at any depth, that hold their default.
///
/// It tests each field on a copy of the document that holds only this entry, so the cost of
/// a test does not grow with the document. Values the dialect prints in its own forms
/// ([`ValueSyntax::print`]) are kept whole.
struct Elider<'a> {
    document: Json,
    canonical: serde_json::Value,
    /// The entry's path in `document`.
    path: Vec<Step>,
    model: &'a dyn DocumentModel,
    hook: &'a dyn ValueSyntax,
}

impl<'a> Elider<'a> {
    #[allow(clippy::too_many_arguments)]
    fn for_entry(
        grammar: &DocumentGrammar,
        collection: &Collection,
        index: usize,
        entry: &Json,
        json: &Json,
        canonical: &serde_json::Value,
        model: &'a dyn DocumentModel,
        hook: &'a dyn ValueSyntax,
    ) -> Self {
        let lists: Vec<&str> = grammar
            .collections
            .iter()
            .map(|c| c.field)
            .chain(grammar.links.map(|l| l.field))
            .collect();
        if let Json::Object(fields) = json {
            let reduced = Json::Object(
                fields
                    .iter()
                    .map(|(key, value)| {
                        if key == collection.field {
                            (key.clone(), Json::Array(vec![entry.clone()]))
                        } else if lists.contains(&key.as_str()) {
                            (key.clone(), Json::Array(Vec::new()))
                        } else {
                            (key.clone(), value.clone())
                        }
                    })
                    .collect(),
            );
            if let Some(normalized) = model.normalize(&reduced) {
                return Elider {
                    document: reduced,
                    canonical: normalized.to_value(),
                    path: vec![Step::Key(collection.field.to_string()), Step::Index(0)],
                    model,
                    hook,
                };
            }
        }
        Elider {
            document: json.clone(),
            canonical: canonical.clone(),
            path: vec![Step::Key(collection.field.to_string()), Step::Index(index)],
            model,
            hook,
        }
    }

    /// The entry's field `key` (a path below the entry) can be left out.
    fn removable(&self, below: &[Step]) -> bool {
        let mut path = self.path.clone();
        path.extend_from_slice(below);
        removable(&self.document, &path, &self.canonical, self.model)
    }

    /// `value` (at `below` in the entry) without the fields that hold their default.
    fn elide(&self, value: &Json, below: &[Step]) -> Json {
        if self.hook.print(value).is_some() {
            return value.clone();
        }
        match value {
            Json::Object(entries) => Json::Object(
                entries
                    .iter()
                    .filter_map(|(key, item)| {
                        let mut path = below.to_vec();
                        path.push(Step::Key(key.clone()));
                        if self.removable(&path) {
                            None
                        } else {
                            Some((key.clone(), self.elide(item, &path)))
                        }
                    })
                    .collect(),
            ),
            Json::Array(items) => Json::Array(
                items
                    .iter()
                    .enumerate()
                    .map(|(index, item)| {
                        let mut path = below.to_vec();
                        path.push(Step::Index(index));
                        self.elide(item, &path)
                    })
                    .collect(),
            ),
            other => other.clone(),
        }
    }
}

/// `json` with each scope's entries in the order the file writes them: the entries of a child
/// collection grouped by their scope, scopes in order, and in their own order within a scope
/// (`sheet s1 { view a  view c }  sheet s2 { view b }` reads back as `[a, c, b]`). Entries that
/// name no scope keep their place at the end.
pub fn in_scope_order(grammar: &DocumentGrammar, json: &Json) -> Json {
    let Json::Object(fields) = json else {
        return json.clone();
    };
    let mut fields = fields.clone();
    for outer in grammar.collections {
        let (Some(scope), Some(id)) = (outer.scope, outer.id) else {
            continue;
        };
        let names: Vec<String> = match json.get(outer.field) {
            Some(Json::Array(entries)) => entries
                .iter()
                .filter_map(|e| e.get(id).and_then(Json::as_str).map(str::to_string))
                .collect(),
            _ => continue,
        };
        for child in grammar
            .collections
            .iter()
            .filter(|c| scope.children.contains(&c.word))
        {
            for (key, value) in fields.iter_mut() {
                if key != child.field {
                    continue;
                }
                if let Json::Array(entries) = value {
                    let rank = |entry: &Json| {
                        entry
                            .get(scope.back)
                            .and_then(Json::as_str)
                            .and_then(|name| names.iter().position(|n| n == name))
                            .unwrap_or(names.len())
                    };
                    entries.sort_by_key(rank);
                }
            }
        }
    }
    Json::Object(fields)
}

/// `text`'s continuation lines indented one level; blank lines stay empty.
fn indent_lines(text: &str) -> String {
    text.split('\n')
        .enumerate()
        .map(|(index, line)| {
            if index == 0 || line.is_empty() {
                line.to_string()
            } else {
                format!("{INDENT}{line}")
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// A scope entry as a block: its own fields, then the entries of each child collection that
/// name it, without their back field.
#[allow(clippy::too_many_arguments)]
fn print_scope(
    grammar: &DocumentGrammar,
    collection: &Collection,
    scope: Scope,
    entry: &Json,
    elider: &Elider<'_>,
    json: &Json,
    canonical: &serde_json::Value,
    model: &dyn DocumentModel,
    hook: &dyn ValueSyntax,
) -> Result<String, PrintError> {
    let Json::Object(fields) = entry else {
        return Err(PrintError(format!("a `{}` is a record", collection.word)));
    };
    let id = collection.id.unwrap_or("name");
    let name = entry
        .get(id)
        .and_then(Json::as_str)
        .ok_or_else(|| PrintError(format!("a `{}` needs a name", collection.word)))?;
    if !is_identifier(name) {
        return Err(PrintError(format!(
            "`{name}` cannot be written as a {} name",
            collection.word
        )));
    }
    let mut groups: Vec<Vec<String>> = Vec::new();
    let mut own = Vec::new();
    for (key, value) in fields {
        if key == id || elider.removable(&[Step::Key(key.clone())]) {
            continue;
        }
        if !is_bare_word(key) {
            return Err(PrintError(format!(
                "the field `{key}` cannot be written as a name"
            )));
        }
        let value = elider.elide(value, &[Step::Key(key.clone())]);
        own.push(format!(
            "{key} = {}",
            crate::json::print_field(key, &value, hook, None, 1)
        ));
    }
    if !own.is_empty() {
        groups.push(own);
    }
    for child in grammar
        .collections
        .iter()
        .filter(|c| scope.children.contains(&c.word))
    {
        let Some(Json::Array(entries)) = json.get(child.field) else {
            continue;
        };
        let mut group = Vec::new();
        for (index, item) in entries.iter().enumerate() {
            if item.get(scope.back).and_then(Json::as_str) != Some(name) {
                continue;
            }
            let elider =
                Elider::for_entry(grammar, child, index, item, json, canonical, model, hook);
            let rest = match item {
                Json::Object(fields) => Json::Object(
                    fields
                        .iter()
                        .filter(|(key, _)| key != scope.back)
                        .cloned()
                        .collect(),
                ),
                other => other.clone(),
            };
            group.push(print_entry(child, &rest, &elider, hook)?);
        }
        if !group.is_empty() {
            groups.push(group);
        }
    }
    let mut out = format!("{} {name} {{\n", collection.word);
    for (index, group) in groups.iter().enumerate() {
        if index > 0 {
            out.push('\n');
        }
        for statement in group {
            out.push_str(INDENT);
            out.push_str(&indent_lines(statement));
            out.push('\n');
        }
    }
    out.push('}');
    Ok(out)
}

fn print_entry(
    collection: &Collection,
    entry: &Json,
    elider: &Elider<'_>,
    hook: &dyn ValueSyntax,
) -> Result<String, PrintError> {
    let Json::Object(fields) = entry else {
        return print_entry_body(collection, entry, elider, hook);
    };
    let Some((_, private)) = fields.iter().find(|(key, _)| key == PRIVATE_FIELD) else {
        return print_entry_body(collection, entry, elider, hook);
    };
    let rest = Json::Object(
        fields
            .iter()
            .filter(|(key, _)| key != PRIVATE_FIELD)
            .cloned()
            .collect(),
    );
    let body = print_entry_body(collection, &rest, elider, hook)?;
    match private {
        Json::Bool(true) if collection.private => Ok(format!("private {body}")),
        Json::Bool(_) if collection.private => Ok(body),
        _ => Err(PrintError(format!(
            "a `{}` entry can't be private",
            collection.word
        ))),
    }
}

fn print_entry_body(
    collection: &Collection,
    entry: &Json,
    elider: &Elider<'_>,
    hook: &dyn ValueSyntax,
) -> Result<String, PrintError> {
    let Json::Object(fields) = entry else {
        return Err(PrintError(format!(
            "a `{}` entry is not an object",
            collection.word
        )));
    };
    let mut head = collection.word.to_string();
    let mut rest: Vec<(String, Json)> = Vec::new();
    let mut type_text = None;
    let mut name = None;
    for (key, value) in fields {
        if Some(key.as_str()) == collection.id {
            let Json::String(text) = value else {
                return Err(PrintError(format!(
                    "a `{}` name is not text",
                    collection.word
                )));
            };
            name = Some(text.clone());
            head.push(' ');
            head.push_str(&if is_bare_word(text) {
                text.clone()
            } else {
                quote(text)
            });
            continue;
        }
        if Some(key.as_str()) == collection.type_field {
            if let Json::String(text) = value {
                if is_bare_word(text) {
                    type_text = Some(text.clone());
                    continue;
                }
            }
        }
        let path = [Step::Key(key.clone())];
        if !elider.removable(&path) {
            rest.push((key.clone(), elider.elide(value, &path)));
        }
    }
    if let Some(forms) = hook.entry_forms() {
        let mut all = rest.clone();
        if let (Some(field), Some(text)) = (collection.type_field, &type_text) {
            all.insert(0, (field.to_string(), Json::String(text.clone())));
        }
        if let Some(text) = forms.print_statement(
            collection.word,
            name.as_deref().unwrap_or_default(),
            &all,
            hook,
        ) {
            return Ok(text);
        }
    }
    if let Some(relation) = collection.relation {
        let get = |key: &str| rest.iter().find(|(k, _)| k == key).map(|(_, v)| v);
        return match (get(relation.value), get(relation.target), rest.len()) {
            (Some(value), Some(target), 2) => Ok(format!(
                "assign {} to {}",
                crate::json::print_field(relation.value, value, hook, None, 0),
                crate::json::print_field(relation.target, target, hook, None, 0)
            )),
            _ => Err(PrintError(format!(
                "a `{}` entry is written `assign <{}> to <{}>`",
                collection.word, relation.value, relation.target
            ))),
        };
    }
    if let Some(text) = print_check_block(collection, &head, type_text.is_some(), &rest, hook) {
        return Ok(text);
    }
    if let Some(type_text) = type_text {
        head.push_str(&format!(" : {type_text}"));
    }
    if let Some(tagged) = collection.tagged {
        if let Some(text) = print_tagged(collection, tagged, &head, &rest, hook) {
            return Ok(text);
        }
    }
    if let Some(field) = collection.value_field {
        if let [(key, value)] = rest.as_slice() {
            if key == field && (!matches!(value, Json::Object(_)) || hook.print(value).is_some()) {
                return Ok(format!("{head} = {}", print_json(value, hook, 0)));
            }
        }
        // The record form names the value field, so it parses as the record form.
        if !rest.iter().any(|(key, _)| key == field) {
            if let Some((key, value)) = fields.iter().find(|(key, _)| key == field) {
                rest.insert(0, (key.clone(), value.clone()));
            }
        }
    }
    Ok(format!(
        "{head} = {}",
        crate::json::print_record(&rest, hook, 0)
    ))
}

/// `check <name> { <field> = <value> … }`: a named `check` entry of plain fields in its block
/// form, one field per line; `None` for entries the block form cannot write.
fn print_check_block(
    collection: &Collection,
    head: &str,
    typed: bool,
    rest: &[(String, Json)],
    hook: &dyn ValueSyntax,
) -> Option<String> {
    let plain = collection.word == "check"
        && collection.id.is_some()
        && collection.tagged.is_none()
        && collection.value_field.is_none()
        && !typed;
    if !plain || rest.is_empty() || !rest.iter().all(|(key, _)| is_identifier(key)) {
        return None;
    }
    let mut out = format!("{head} {{\n");
    for (key, value) in rest {
        let text = crate::json::print_field(key, value, hook, None, 1);
        out.push_str(&format!("{INDENT}{key} = {text}\n"));
    }
    out.push('}');
    Some(out)
}

/// A tagged entry in the call form (`feature body = extrude(…)`), or in the record form
/// (`feature body = extrude { … }`) when a field name cannot be an argument name.
fn print_tagged(
    collection: &Collection,
    tagged: Tagged,
    head: &str,
    rest: &[(String, Json)],
    hook: &dyn ValueSyntax,
) -> Option<String> {
    let position = rest.iter().position(|(key, _)| key == tagged.field)?;
    let Json::Object(kind) = &rest[position].1 else {
        return None;
    };
    let tag = kind
        .iter()
        .find(|(key, _)| key == tagged.tag)
        .and_then(|(_, v)| v.as_str())?;
    let collides = kind
        .iter()
        .any(|(key, _)| tagged.extras.contains(&key.as_str()));
    let others_are_extras = rest
        .iter()
        .all(|(key, _)| key == tagged.field || tagged.extras.contains(&key.as_str()));
    // `shop.boss`: a name a namespace import brings in, called as `shop.boss(…)`.
    let namespaced = tag
        .split_once('.')
        .is_some_and(|(namespace, name)| is_identifier(namespace) && is_identifier(name));
    if collides || !others_are_extras || !(is_bare_word(tag) || namespaced) {
        return None;
    }
    let mut record: Vec<(String, Json)> = kind
        .iter()
        .filter(|(key, _)| key != tagged.tag)
        .cloned()
        .collect();
    let extras: Vec<(String, Json)> = rest
        .iter()
        .filter(|(key, _)| key != tagged.field)
        .cloned()
        .collect();
    let forms = hook.entry_forms();
    let mut callee = tag.to_string();
    if let Some(key) = forms.and_then(|f| f.subtag(collection.word, tag)) {
        if let Some((first, Json::String(variant))) = record.first() {
            if first == key && is_identifier(variant) {
                callee = format!("{tag}.{variant}");
                record.remove(0);
            }
        }
    }
    let mut arguments = forms
        .and_then(|f| f.sugar(collection.word, tag, &record))
        .unwrap_or_else(|| record.clone());
    arguments.extend(extras.iter().cloned());
    if (is_identifier(tag) || namespaced) && arguments.iter().all(|(key, _)| is_identifier(key)) {
        return Some(format!(
            "{head} = {callee}{}",
            print_arguments(&arguments, hook, Some(tag), 0)
        ));
    }
    if callee != tag {
        return None;
    }
    record.extend(extras);
    Some(format!(
        "{head} = {tag} {}",
        crate::json::print_record(&record, hook, 0)
    ))
}

fn print_link(grammar: &LinkGrammar, entry: &Json) -> Result<String, PrintError> {
    let kind = entry.get(grammar.kind).and_then(Json::as_str);
    let from = entry.get(grammar.from);
    let item_kind = from
        .and_then(|f| f.get(grammar.from_tag))
        .and_then(Json::as_str);
    let item = item_kind
        .and_then(|k| from.and_then(|f| f.get(k)))
        .and_then(Json::as_str);
    let to = entry.get(grammar.to).and_then(Json::as_str);
    match (kind, item_kind, item, to) {
        (Some(kind), Some(item_kind), Some(item), Some(to))
            if is_bare_word(kind) && crate::json::is_bare_key(item_kind) && is_bare_word(item) =>
        {
            Ok(format!("link {kind} {item_kind}.{item} to {}", quote(to)))
        }
        _ => Err(PrintError(
            "a link that cannot be written as `link <kind> <item> to \"…\"`".into(),
        )),
    }
}

/// The key a value at `json_path` gets in the printed record (`print_key`), for callers that
/// place edits.
pub fn key_text(key: &str) -> String {
    print_key(key)
}
