//! The `.part`, `.assembly` and `.drawing` front ends on the shared design grammar.
//!
//! Each front end is a registry ([`PART`], [`ASSEMBLY`], [`DRAWING`]) for the shared
//! document engine ([`runmat_language::document`]): which statement word fills which model
//! collection. The engine parses a source into the model through serde and prints a model
//! back; [`value::CadValues`] gives [`ValueExpr`](crate::value::ValueExpr) its text forms.
//! Every entry and every value inside it is placed in a [`SpanMap`] under its [`Site`] key
//! (`feature.round`, `feature.round#edges[1]`), so diagnostics and structured edits point at
//! the text that wrote them.
//!
//! ```text
//! runmat 0.7
//! std 1
//!
//! use material aluminum from "./materials"
//!
//! part bracket {
//!     input width : length = 80 mm
//!     let half = input.width / 2
//!
//!     sketch s1 on origin.xy { … }
//!     feature body = extrude(profile = sketch.s1, distance = 10 mm)
//!     region mount : face = { select = [ … ], expect = exactly_one }
//!     publish hardpoint = region { region = mount }
//!     link verifies feature.body to "checks/mass.fea#check.mass_budget"
//! }
//! ```
//!
//! Round trip: `parse(print(model)) == model` for every model the printer accepts.
//!
//! `std 1` is the first released form of these dialects. Each entry has one written form (the
//! call form, a sketch block, a `use` statement); later forms will take a new `std` number
//! and files keep the number they were written for.
//!
//! [`Site`]: crate::diagnostics::Site

pub mod arguments;
pub mod configuration_edit;
pub mod edit;
pub mod forms;
pub mod imports;
pub mod occurrence;
pub mod projection;
pub mod refs;
pub mod rename;
pub mod sheet_values;
pub mod sketch;
pub mod value;

use crate::assembly::AssemblyDocument;
use crate::diagnostics::{SourceSpan, SpanMap};
use crate::drawing::DrawingDocument;
use crate::ids::FilePath;
use crate::model::PartDocument;
use crate::modules::ModuleScope;
use crate::scope::UseDecl;
use runmat_language::document::{
    parse_document, print_document, Collection, DocumentGrammar, DocumentModel, DocumentSyntax,
    LinkGrammar, PrintError, Relation, Scope, Tagged, UseItem,
};
use runmat_language::json::Json;
use runmat_language::{Dialect, FeaSyntaxDiagnostic};
use serde::de::DeserializeOwned;
use serde::Serialize;
use value::CadValues;

const fn named(word: &'static str, field: &'static str, site: &'static str) -> Collection {
    Collection {
        word,
        field,
        id: Some("name"),
        type_field: None,
        value_field: None,
        tagged: None,
        site,
        unique: true,
        relation: None,
        private: false,
        scope: None,
    }
}

const INPUT: Collection = Collection {
    type_field: Some("kind"),
    value_field: Some("default"),
    private: true,
    ..named("input", "inputs", "input")
};

const LET: Collection = Collection {
    type_field: Some("kind"),
    value_field: Some("value"),
    ..named("let", "lets", "let")
};

const LINKS: LinkGrammar = LinkGrammar {
    field: "links",
    kind: "kind",
    from: "from",
    from_tag: "item",
    to: "to",
    site: "link",
};

/// `.part`: one part, its inputs, feature history, outputs, regions, publishes, materials,
/// links and configurations.
pub const PART: DocumentGrammar = DocumentGrammar {
    dialect: Dialect::Part,
    declaration: "part",
    name_field: None,
    path_field: Some("path"),
    collections: &[
        INPUT,
        LET,
        Collection {
            id: Some("id"),
            tagged: Some(Tagged {
                field: "kind",
                tag: "feature",
                extras: &["suppressed", "frozen"],
            }),
            ..named("feature", "features", "feature")
        },
        named("output", "parts", "part"),
        Collection {
            type_field: Some("kind"),
            ..named("region", "regions", "region")
        },
        Collection {
            type_field: Some("kind"),
            ..named("representation", "representations", "representation")
        },
        Collection {
            tagged: Some(Tagged {
                field: "target",
                tag: "publishes",
                extras: &["auto"],
            }),
            ..named("export", "publishes", "publish")
        },
        // `assign material.pex to feature.manifold.body`.
        Collection {
            id: None,
            relation: Some(Relation {
                value: "material",
                target: "body",
            }),
            ..named("material", "materials", "material")
        },
        named("configuration", "configurations", "configuration"),
        named(
            "configuration_table",
            "configuration_tables",
            "configuration_table",
        ),
        named("feature_def", "feature_defs", "feature_def"),
        // Semantic PMI: `datum A = { on = feature.body.face.start }`,
        // `tolerance top_flat = { characteristic = flatness, on = [ … ], tolerance = 0.05 mm }`,
        // `finish seat = { on = [ … ], ra = 0.8 um }`.
        Collection {
            id: Some("label"),
            ..named("datum", "datums", "datum")
        },
        named("tolerance", "tolerances", "tolerance"),
        named("size", "sizes", "size"),
        named("location", "locations", "location"),
        named("finish", "finishes", "finish"),
        named("treatment", "treatments", "treatment"),
        // 3D annotations, the drawing's statement form placed in the model:
        // `annotation gdt1 = gdt(tolerance = position1, view = front_pmi, at = [0, 0, 12])`.
        Collection {
            id: Some("id"),
            tagged: Some(Tagged {
                field: "kind",
                tag: "annotation",
                extras: &["view", "at"],
            }),
            ..named("annotation", "annotations", "annotation")
        },
        // Annotation views: `view front_pmi = { from = [0, -1, 0], up = [0, 0, 1] }`.
        named("camera", "views", "view"),
    ],
    links: Some(LINKS),
};

/// `.assembly`: occurrences, connectors, mates, patterns, fasteners, publishes and
/// configurations of one assembly.
pub const ASSEMBLY: DocumentGrammar = DocumentGrammar {
    dialect: Dialect::Assembly,
    declaration: "assembly",
    name_field: Some("name"),
    path_field: Some("path"),
    collections: &[
        INPUT,
        LET,
        // Alternatives of a 150% assembly share a name.
        Collection {
            unique: false,
            ..named("occurrence", "occurrences", "occurrence")
        },
        named("connector", "connectors", "connector"),
        named("mate", "mates", "mate"),
        // `sketch s1 on origin.xy { … }`: the part's feature form, sketches only.
        Collection {
            id: Some("id"),
            tagged: Some(Tagged {
                field: "kind",
                tag: "feature",
                extras: &["suppressed", "frozen"],
            }),
            ..named("feature", "features", "feature")
        },
        // `pattern ribs = linear(seeds = [rib], direction = [1, 0, 0], spacing = 50 mm, count = 4)`
        Collection {
            tagged: Some(Tagged {
                field: "layout",
                tag: "layout",
                extras: &["seeds", "skip", "when"],
            }),
            ..named("pattern", "patterns", "pattern")
        },
        // Assembly features, after the sketches they read:
        // `operation slot = cut(profile = sketch.s1, extent = through_all, components = [plate])`.
        Collection {
            tagged: Some(Tagged {
                field: "op",
                tag: "operation",
                extras: &["components", "suppressed"],
            }),
            ..named("operation", "operations", "operation")
        },
        named("mirror", "mirrors", "mirror"),
        named("fasteners", "fasteners", "fasteners"),
        named("envelope", "envelopes", "envelope"),
        // `contact c1 = { a = { occurrence = [{ name = lower }], face = top }, b = …, bonded = true }`
        named("contact", "contacts", "contact"),
        named("export", "publishes", "publish"),
        named("configuration", "configurations", "configuration"),
        named("display_state", "display_states", "display_state"),
        named("property", "properties", "property"),
        named("exploded", "exploded", "exploded"),
        // `motion open_close = { duration = 4 s, drives = [{ mate = hinge, from = 0 deg, to = 90 deg }] }`
        named("motion", "motions", "motion"),
        // `position open = { values = [{ mate = hinge, value = 90 deg }] }`
        named("position", "positions", "position"),
        // `view hero = { from = [-0.62, 0.7, -0.36], up = [0, 0, 1], default = true }`
        named("camera", "views", "view"),
    ],
    links: Some(LINKS),
};

/// `.drawing`: sheet formats, sheets (scopes holding their views and tables), annotations.
pub const DRAWING: DocumentGrammar = DocumentGrammar {
    dialect: Dialect::Drawing,
    declaration: "drawing",
    name_field: None,
    path_field: Some("path"),
    collections: &[
        named("format", "formats", "format"),
        // `sheet s1 { format = a3  scale = 1/2  view front = …  table bom = … }`: views and
        // tables are written inside their sheet, which fills their `sheet` field.
        Collection {
            scope: Some(Scope {
                back: "sheet",
                children: &["view", "table"],
            }),
            ..named("sheet", "sheets", "sheet")
        },
        // `view front = standard(orientation = front, model = …, at = [100, 100] mm)`
        Collection {
            tagged: Some(Tagged {
                field: "kind",
                tag: "view",
                extras: &[
                    "sheet",
                    "model",
                    "at",
                    "scale",
                    "display",
                    "exclude",
                    "exploded",
                    "title",
                    "centerlines",
                    "tangent_edges",
                ],
            }),
            ..named("view", "views", "view")
        },
        // `annotation d1 = dimension(style = linear, references = […], view = front, at = [0, 0] mm)`
        Collection {
            id: Some("id"),
            tagged: Some(Tagged {
                field: "kind",
                tag: "annotation",
                extras: &["view", "at"],
            }),
            ..named("annotation", "annotations", "annotation")
        },
        Collection {
            tagged: Some(Tagged {
                field: "kind",
                tag: "table",
                extras: &["sheet", "at"],
            }),
            ..named("table", "tables", "table")
        },
    ],
    links: None,
};

/// A parsed design file.
#[derive(Debug, Clone, PartialEq)]
pub struct Parsed<T> {
    /// The model, when the source is free of errors.
    pub document: Option<T>,
    pub uses: Vec<UseDecl>,
    /// Site key → where it is written.
    pub spans: SpanMap,
    pub diagnostics: Vec<FeaSyntaxDiagnostic>,
    /// The engine's output, for edits and projections.
    pub syntax: DocumentSyntax,
    /// The materials the file imports from modules, by local name (`material.<name>`).
    pub materials: std::collections::BTreeMap<String, runmat_language::shared::material::Material>,
}

impl<T> Parsed<T> {
    pub fn is_valid(&self) -> bool {
        self.document.is_some() && self.diagnostics.is_empty()
    }
}

/// The model as [`print_with`] writes it: imported profiles by name. It reads the names back
/// through the profile records the document held.
struct PrintedModel<T> {
    profiles: std::collections::BTreeMap<String, Json>,
    model: std::marker::PhantomData<T>,
}

impl<T: Serialize + DeserializeOwned> DocumentModel for PrintedModel<T> {
    fn normalize(&self, json: &Json) -> Option<Json> {
        let mut expanded = json.clone();
        if !self.profiles.is_empty() {
            add_imported_profiles(&mut expanded, &self.profiles);
        }
        let model: T = expanded.decode().ok()?;
        let mut out = Json::from_serialize(&model).ok()?;
        with_profile_names(&mut out);
        Some(out)
    }
}

fn use_decl(item: &UseItem) -> UseDecl {
    UseDecl {
        symbol: item.symbol.clone(),
        from: item.from.clone(),
        alias: item.alias.clone(),
        revision: item.revision.clone(),
    }
}

fn use_item(decl: &UseDecl) -> UseItem {
    UseItem {
        symbol: decl.symbol.clone(),
        from: decl.from.clone(),
        alias: decl.alias.clone(),
        revision: decl.revision.clone(),
        span: Default::default(),
    }
}

/// Parses `source` with any of the CAD grammars.
pub fn grammar_parse<T: DeserializeOwned>(
    grammar: &DocumentGrammar,
    path: &str,
    source: &str,
) -> Parsed<T> {
    grammar_parse_in(
        grammar,
        path,
        source,
        &ModuleScope::from_files([(path, source)]),
    )
}

/// The stable code of a model that failed to read: a field the record doesn't take, a field
/// it needs, a variant it doesn't have, or another invalid value.
fn model_code(message: &str) -> &'static str {
    if message.contains("unknown field") || message.contains(" has no `") {
        "cad.model.unknown_field"
    } else if message.contains("missing field") {
        "cad.model.missing_field"
    } else if message.contains("unknown variant") {
        "cad.model.unknown_variant"
    } else {
        "cad.model.invalid"
    }
}

/// The code of an import whose local name an earlier import already gives: two modules that
/// declare one name are two materials (or inputs, profiles…), and a file names each once.
pub const DUPLICATE_IMPORT: &str = "cad.import.duplicate";

/// Each import whose local name an earlier import of a different declaration already gives, as
/// `(index in uses, message)`. The message names both modules and the alias the quick fix
/// writes ([`import_alias`]).
pub fn duplicate_imports(uses: &[runmat_language::document::UseItem]) -> Vec<(usize, String)> {
    let mut out = Vec::new();
    for (index, item) in uses.iter().enumerate() {
        let Some(name) = runmat_language::shared::local_name(item) else {
            continue;
        };
        let earlier = uses[..index].iter().find(|e| {
            runmat_language::shared::local_name(e) == Some(name)
                && (e.from != item.from || e.symbol != item.symbol)
        });
        if let Some(earlier) = earlier {
            let alias = import_alias(name, &item.from);
            out.push((
                index,
                format!(
                    "`{name}` is imported from \"{}\" and from \"{}\": these are two declarations, so give this one its own name (`import {{ {name} as {alias} }} from \"{}\"`)",
                    earlier.from, item.from, item.from
                ),
            ));
        }
    }
    out
}

/// The local name the duplicate-import quick fix gives `name` imported from `from`:
/// `<name>_<file stem>` (`steel` from `"./shop.module"` → `steel_shop`).
pub fn import_alias(name: &str, from: &str) -> String {
    let file = from.rsplit('/').next().unwrap_or(from);
    let stem = file.split('.').next().unwrap_or(file);
    let stem: String = stem
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                '_'
            }
        })
        .collect();
    if stem.is_empty() {
        format!("{name}_2")
    } else {
        format!("{name}_{stem}")
    }
}

/// [`grammar_parse`] with the designs it names by symbol resolved through `scope` (the folders
/// of the workspace it was read from).
pub fn grammar_parse_in<T: DeserializeOwned>(
    grammar: &DocumentGrammar,
    path: &str,
    source: &str,
    scope: &ModuleScope,
) -> Parsed<T> {
    let mut syntax = if grammar.dialect == Dialect::Drawing {
        parse_document(
            grammar,
            path,
            source,
            &sheet_values::SheetValues(&CadValues),
        )
    } else {
        parse_document(grammar, path, source, &CadValues)
    };
    let mut diagnostics = syntax.diagnostics.clone();
    if diagnostics.is_empty() {
        for (index, message) in duplicate_imports(&syntax.uses) {
            diagnostics.push(FeaSyntaxDiagnostic::coded(
                DUPLICATE_IMPORT,
                syntax.uses[index].span,
                message,
            ));
        }
    }
    if diagnostics.is_empty() {
        for (at, message) in crate::modules::bind(&mut syntax.json, path, scope) {
            diagnostics.push(FeaSyntaxDiagnostic::coded(
                "cad.import.invalid",
                syntax.span_of_json_path(&at),
                message,
            ));
        }
    }
    let mut materials = Default::default();
    if diagnostics.is_empty() {
        let (found, errors) = crate::modules::shared::imported_materials(path, &syntax.uses, scope);
        materials = found;
        for (index, message) in errors {
            diagnostics.push(FeaSyntaxDiagnostic::coded(
                "cad.import.invalid",
                syntax.uses[index].span,
                message,
            ));
        }
    }
    if diagnostics.is_empty() && matches!(grammar.dialect, Dialect::Part | Dialect::Assembly) {
        let (constants, errors) =
            crate::modules::shared::imported_constants(path, &syntax.uses, scope);
        for (index, message) in errors {
            diagnostics.push(FeaSyntaxDiagnostic::coded(
                "cad.import.invalid",
                syntax.uses[index].span,
                message,
            ));
        }
        for (index, message) in add_imported_lets(&mut syntax.json, constants, &syntax.uses) {
            diagnostics.push(FeaSyntaxDiagnostic::coded(
                "cad.import.invalid",
                syntax.uses[index].span,
                message,
            ));
        }
        let (profiles, errors) =
            crate::modules::shared::imported_profiles(path, &syntax.uses, scope);
        for (index, message) in errors {
            diagnostics.push(FeaSyntaxDiagnostic::coded(
                "cad.import.invalid",
                syntax.uses[index].span,
                message,
            ));
        }
        if !profiles.is_empty() {
            add_imported_profiles(&mut syntax.json, &profiles.into_iter().collect());
        }
        for (at, name) in crate::modules::shared::undeclared_materials(&syntax.json, &syntax.uses) {
            diagnostics.push(FeaSyntaxDiagnostic::coded(
                "cad.material.undeclared",
                syntax.span_of_json_path(&at),
                format!(
                    "material `{name}` is not declared: declare it in the project's `materials.module` and import it (`import {{ {name} }} from \"./materials.module\"`)"
                ),
            ));
        }
    }
    let document = if diagnostics.is_empty() {
        // A part reads the densities of the materials it imports with its model; a part and an
        // assembly read their colors and section linings.
        let mut imported: Vec<(String, Json)> = Vec::new();
        if !materials.is_empty() && matches!(grammar.dialect, Dialect::Part | Dialect::Assembly) {
            if grammar.dialect == Dialect::Part {
                if let Ok(d) = Json::from_serialize(&crate::modules::shared::densities(&materials))
                {
                    imported.push(("material_densities".to_owned(), d));
                }
            }
            if let Ok(l) = Json::from_serialize(&crate::modules::shared::looks(&materials)) {
                imported.push(("material_looks".to_owned(), l));
            }
        }
        // A bare word in a value position may name one of the file's lets (`distance = wall_t`).
        let lets = let_names(&syntax.json, |_| true);
        let decoded = crate::value::bare_lets::with(lets, || {
            if imported.is_empty() {
                return syntax.json.decode::<T>();
            }
            let mut json = syntax.json.clone();
            if let Json::Object(entries) = &mut json {
                entries.extend(imported.iter().cloned());
            }
            json.decode::<T>()
        });
        match decoded {
            Ok(document) => Some(document),
            Err((json_path, message)) => {
                diagnostics.push(syntax.model_error(model_code(&message), &json_path, &message));
                None
            }
        }
    } else {
        None
    };
    let file = FilePath::new(path);
    let spans = SpanMap {
        spans: syntax
            .spans
            .iter()
            .map(|(key, span)| {
                (
                    key.clone(),
                    SourceSpan {
                        file: file.clone(),
                        start: span.start as u32,
                        end: span.end as u32,
                    },
                )
            })
            .collect(),
    };
    Parsed {
        document,
        uses: syntax.uses.iter().map(use_decl).collect(),
        spans,
        diagnostics,
        syntax,
        materials,
    }
}

/// Adds the inputs a part or assembly imports from modules to its `lets` (each marked with
/// the module it comes from), so the file reads them as `wall_t` or `let.wall_t` and its values
/// are checked against their declared kinds. A local input or let of the same name is an
/// error on the import, as `(index in uses, message)`.
fn add_imported_lets(
    json: &mut Json,
    constants: Vec<(String, Json)>,
    uses: &[runmat_language::document::UseItem],
) -> Vec<(usize, String)> {
    let mut errors = Vec::new();
    let Json::Object(fields) = json else {
        return errors;
    };
    let declared = |fields: &[(String, Json)], key: &str, name: &str| {
        fields.iter().any(|(k, v)| {
            k == key
                && matches!(v, Json::Array(items) if items
                    .iter()
                    .any(|item| item.get("name").and_then(Json::as_str) == Some(name)))
        })
    };
    let mut added = Vec::new();
    for (local, record) in constants {
        if declared(fields, "lets", &local) || declared(fields, "inputs", &local) {
            let index = uses
                .iter()
                .position(|u| runmat_language::shared::local_name(u) == Some(local.as_str()))
                .unwrap_or(0);
            errors.push((
                index,
                format!("`{local}` is imported here and also declared in this file; rename one"),
            ));
            continue;
        }
        added.push(record);
    }
    if added.is_empty() {
        return errors;
    }
    match fields.iter_mut().find(|(k, _)| k == "lets") {
        Some((_, Json::Array(items))) => items.extend(added),
        _ => fields.push(("lets".into(), Json::Array(added))),
    }
    errors
}

/// Expands each member group's `profile = <name>` that names an imported profile into the
/// profile's record, and keeps the name in `profile_import` so the group prints it back.
fn add_imported_profiles(json: &mut Json, profiles: &std::collections::BTreeMap<String, Json>) {
    match json {
        Json::Object(fields) => {
            let named = fields
                .iter()
                .any(|(k, _)| k == "segments")
                .then(|| {
                    fields
                        .iter()
                        .find_map(|(k, v)| (k == "profile").then(|| profile_word(v)).flatten())
                        .filter(|name| profiles.contains_key(name))
                })
                .flatten();
            if let Some(name) = named {
                for (key, value) in fields.iter_mut() {
                    if key == "profile" {
                        *value = profiles[&name].clone();
                    }
                }
                fields.push(("profile_import".into(), Json::String(name)));
            }
            for (_, value) in fields.iter_mut() {
                add_imported_profiles(value, profiles);
            }
        }
        Json::Array(items) => {
            for item in items {
                add_imported_profiles(item, profiles);
            }
        }
        _ => {}
    }
}

/// The word a member group's `profile = <word>` holds: the tagged record `{ profile = word }`
/// a bare word lowers to, or the word itself.
fn profile_word(value: &Json) -> Option<String> {
    match value {
        Json::String(name) => Some(name.clone()),
        Json::Object(fields) => match fields.as_slice() {
            [(key, Json::String(name))] if key == "profile" => Some(name.clone()),
            _ => None,
        },
        _ => None,
    }
}

/// Each imported profile's record, by name, from the member groups that hold one.
fn imported_profile_records(json: &Json, out: &mut std::collections::BTreeMap<String, Json>) {
    match json {
        Json::Object(fields) => {
            let name = fields.iter().find_map(|(k, v)| match v {
                Json::String(name) if k == "profile_import" => Some(name.clone()),
                _ => None,
            });
            if let (Some(name), Some(record)) = (name, json.get("profile")) {
                out.insert(name, record.clone());
            }
            for (_, value) in fields {
                imported_profile_records(value, out);
            }
        }
        Json::Array(items) => items
            .iter()
            .for_each(|item| imported_profile_records(item, out)),
        _ => {}
    }
}

/// `json` with each imported profile written back as its name.
fn with_profile_names(json: &mut Json) {
    match json {
        Json::Object(fields) => {
            let name = fields.iter().find_map(|(k, v)| match v {
                Json::String(name) if k == "profile_import" => Some(name.clone()),
                _ => None,
            });
            if let Some(name) = name {
                fields.retain(|(k, _)| k != "profile_import");
                for (key, value) in fields.iter_mut() {
                    if key == "profile" {
                        // As the word lowers: the profile tag holding the name.
                        *value = Json::Object(vec![("profile".into(), Json::String(name.clone()))]);
                    }
                }
            }
            for (_, value) in fields.iter_mut() {
                with_profile_names(value);
            }
        }
        Json::Array(items) => items.iter_mut().for_each(with_profile_names),
        _ => {}
    }
}

/// The names of the document's `lets` that `keep` accepts.
fn let_names(json: &Json, keep: impl Fn(&Json) -> bool) -> std::collections::BTreeSet<String> {
    match json.get("lets") {
        Some(Json::Array(items)) => items
            .iter()
            .filter(|item| keep(item))
            .filter_map(|item| item.get("name").and_then(Json::as_str).map(str::to_owned))
            .collect(),
        _ => Default::default(),
    }
}

/// `json` without the `lets` [`add_imported_lets`] added: they print as their imports.
fn without_imported_lets(json: &mut Json) {
    if let Json::Object(fields) = json {
        for (key, value) in fields.iter_mut() {
            if let (true, Json::Array(items)) = (key == "lets", value) {
                items.retain(|item| item.get("import").is_none());
            }
        }
        fields.retain(|(key, value)| {
            key != "lets" || !matches!(value, Json::Array(items) if items.is_empty())
        });
    }
}

/// Prints a model with any of the CAD grammars. A grammar without a name field names the
/// declaration after the file stem.
pub fn print_with<T: Serialize + DeserializeOwned>(
    grammar: &DocumentGrammar,
    document: &T,
    uses: &[UseDecl],
) -> Result<String, PrintError> {
    let mut json = Json::from_serialize(document).map_err(|error| PrintError(error.to_string()))?;
    // Imported constants print as bare words, as their import names them.
    let imported = let_names(&json, |item| item.get("import").is_some());
    without_imported_lets(&mut json);
    let mut profiles = std::collections::BTreeMap::new();
    imported_profile_records(&json, &mut profiles);
    with_profile_names(&mut json);
    let model = PrintedModel::<T> {
        profiles,
        model: std::marker::PhantomData,
    };
    let path = grammar
        .path_field
        .and_then(|field| json.get(field))
        .and_then(Json::as_str)
        .unwrap_or_default()
        .to_string();

    let uses: Vec<UseItem> = uses.iter().map(use_item).collect();
    // Designs print by symbol, relative to this file's folder.
    let values = value::DocumentValues { path: &path };
    let sheet_values = sheet_values::SheetValues(&values);
    crate::value::bare_lets::with(imported, || {
        print_document(
            grammar,
            &model,
            &json,
            &uses,
            &grammar.dialect.stem(&path),
            if grammar.dialect == Dialect::Drawing {
                &sheet_values
            } else {
                &values
            },
        )
    })
}

pub fn parse_part(path: &str, source: &str) -> Parsed<PartDocument> {
    grammar_parse(&PART, path, source)
}

pub fn print_part(document: &PartDocument, uses: &[UseDecl]) -> Result<String, PrintError> {
    print_with(&PART, document, uses)
}

pub fn parse_assembly(path: &str, source: &str) -> Parsed<AssemblyDocument> {
    grammar_parse(&ASSEMBLY, path, source)
}

/// [`parse_assembly`] in the folders of `scope`.
pub fn parse_assembly_in(
    path: &str,
    source: &str,
    scope: &ModuleScope,
) -> Parsed<AssemblyDocument> {
    grammar_parse_in(&ASSEMBLY, path, source, scope)
}

pub fn print_assembly(document: &AssemblyDocument, uses: &[UseDecl]) -> Result<String, PrintError> {
    print_with(&ASSEMBLY, document, uses)
}

pub fn parse_drawing(path: &str, source: &str) -> Parsed<DrawingDocument> {
    grammar_parse(&DRAWING, path, source)
}

/// [`parse_drawing`] in the folders of `scope`.
pub fn parse_drawing_in(path: &str, source: &str, scope: &ModuleScope) -> Parsed<DrawingDocument> {
    grammar_parse_in(&DRAWING, path, source, scope)
}

pub fn print_drawing(document: &DrawingDocument, uses: &[UseDecl]) -> Result<String, PrintError> {
    print_with(&DRAWING, document, uses)
}

/// The front end's registry for a dialect.
pub fn grammar(dialect: Dialect) -> Option<&'static DocumentGrammar> {
    match dialect {
        Dialect::Part => Some(&PART),
        Dialect::Assembly => Some(&ASSEMBLY),
        Dialect::Drawing => Some(&DRAWING),
        _ => None,
    }
}
