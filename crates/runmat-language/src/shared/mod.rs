//! Shared declarations: what a `.module` file holds besides circuit library entries (0.7.4
//! language §3.1). Every front end reads them through this one reader, so a material declared
//! once is the same material in a part, an assembly, a circuit and a study.
//!
//! ```text
//! /// White oak, air dry
//! material oak = {
//!     mass_density = 700 kg/m^3
//!     elastic = { youngs_modulus = 11 GPa, poisson_ratio = 0.35 }
//!     color = "#a0703c"
//!     source = "Wood Handbook, FPL-GTR-282, Table 5-3a"
//! }
//! material oak_dry = { extends = oak, mass_density = 650 kg/m^3 }
//! input wall_t : length = 3 mm
//! profile rect_20 : rect_tube = { width = 20 mm, height = 20 mm, wall = 1.5 mm }
//! table steel_gauges : gauge = { rows = [{ gauge = 16, thickness = 1.519 mm }] }
//! rule min_wall : minimum_thickness = { value = 1.5 mm }
//! feature_def boss { … }
//! private material scrap = { mass_density = 1 kg/m^3 }
//! export { s235 } from "./steel.module"
//! ```
//!
//! - [`read_module`] reads a source into a [`ModuleFile`] and checks each declaration's shape
//!   ([`material`] checks materials against the property registry in runmat-types).
//! - [`print_module_declarations`] prints the shared declarations in their canonical form.
//! - [`resolve`] finds what a file's import names: a module's public declarations, its
//!   re-exports (`export { … } from`), and a material's `extends` chain.
//!
//! Every top-level declaration is exported unless it is written `private`.

pub mod material;
mod print;
pub mod resolve;
#[cfg(test)]
mod tests;

pub use print::{print_declaration, print_module_declarations, print_value};

use crate::ast::{self, Expr, Headed, Item};
use crate::document::{import_items, UseItem};
use crate::tree::NodeKind;
use crate::{parse_source, Dialect, FeaSyntaxDiagnostic};
use runmat_types::Span;

/// The kinds of shared declaration a module holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SharedKind {
    Material,
    Input,
    FeatureDef,
    Profile,
    Table,
    Rule,
}

impl SharedKind {
    pub const ALL: &'static [SharedKind] = &[
        SharedKind::Material,
        SharedKind::Input,
        SharedKind::FeatureDef,
        SharedKind::Profile,
        SharedKind::Table,
        SharedKind::Rule,
    ];

    pub const fn word(self) -> &'static str {
        match self {
            SharedKind::Material => "material",
            SharedKind::Input => "input",
            SharedKind::FeatureDef => "feature_def",
            SharedKind::Profile => "profile",
            SharedKind::Table => "table",
            SharedKind::Rule => "rule",
        }
    }

    pub fn of_word(word: &str) -> Option<SharedKind> {
        SharedKind::ALL.iter().copied().find(|k| k.word() == word)
    }

    /// Whether the declaration writes a type after its name (`profile p : rect_tube = …`).
    pub const fn typed(self) -> bool {
        matches!(
            self,
            SharedKind::Input | SharedKind::Profile | SharedKind::Table | SharedKind::Rule
        )
    }

    /// One line for hovers and the outline.
    pub const fn summary(self) -> &'static str {
        match self {
            SharedKind::Material => "a material: its properties, color and source",
            SharedKind::Input => "an input or constant other files read",
            SharedKind::FeatureDef => "a reusable feature with typed inputs",
            SharedKind::Profile => "a weldment profile",
            SharedKind::Table => "a gauge or bend table",
            SharedKind::Rule => "a design or drafting rule",
        }
    }
}

/// A value as written: numbers and units keep their text, so printing gives the same digits.
#[derive(Debug, Clone, PartialEq)]
pub enum SharedValue {
    /// A plain number (`0.35`, `-2`).
    Number {
        text: String,
        value: f64,
    },
    /// A number with a unit (`700 kg/m^3`).
    Quantity {
        text: String,
        value: f64,
        unit: String,
    },
    /// A quoted string.
    Text(String),
    /// A word or a dotted reference (`power_law`, `oak`, `feature.body`).
    Reference(Vec<String>),
    List(Vec<SharedValue>),
    Record(Vec<(String, SharedValue)>),
    /// Any other expression, as written without trivia (`a..b`, `f(x)`).
    Expression(String),
}

impl SharedValue {
    pub fn as_record(&self) -> Option<&[(String, SharedValue)]> {
        match self {
            SharedValue::Record(entries) => Some(entries),
            _ => None,
        }
    }

    /// The field `key` of a record.
    pub fn field(&self, key: &str) -> Option<&SharedValue> {
        self.as_record()?
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v)
    }

    /// A one-segment reference's word.
    pub fn as_word(&self) -> Option<&str> {
        match self {
            SharedValue::Reference(segments) if segments.len() == 1 => Some(&segments[0]),
            _ => None,
        }
    }

    pub fn as_text(&self) -> Option<&str> {
        match self {
            SharedValue::Text(text) => Some(text),
            _ => None,
        }
    }
}

/// One shared declaration of a module.
#[derive(Debug, Clone, PartialEq)]
pub struct SharedDecl {
    pub kind: SharedKind,
    pub name: String,
    pub private: bool,
    /// The type after `:` (`length`, `rect_tube`, `gauge`), as written.
    pub type_text: Option<String>,
    /// The value after `=`; `None` for a `feature_def` and an input written without one.
    pub value: Option<SharedValue>,
    /// A `feature_def`'s block, as written from `{` to `}`.
    pub body: Option<String>,
    /// The `///` comment above it.
    pub doc: Option<String>,
    /// The whole declaration and its name.
    pub span: Span,
    pub name_span: Span,
    /// Spans of the record fields, by dotted path (`elastic.youngs_modulus`).
    pub field_spans: Vec<(String, Span)>,
}

impl SharedDecl {
    /// The span of a field path, else the declaration's name.
    pub fn span_of(&self, path: &str) -> Span {
        self.field_spans
            .iter()
            .find(|(p, _)| p == path)
            .map(|(_, s)| *s)
            .unwrap_or(self.name_span)
    }
}

/// What [`read_module`] reads from a `.module` source.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ModuleFile {
    /// `import` lines (one item per imported name).
    pub imports: Vec<UseItem>,
    /// `export { … } from "…"` lines: names this module passes on from another.
    pub reexports: Vec<UseItem>,
    /// The shared declarations, in source order.
    pub declarations: Vec<SharedDecl>,
    /// The names of the circuit library entries (read by runmat-circuit), `(word, name)`.
    pub library_entries: Vec<(String, String, bool)>,
    /// Syntax errors and shape errors of the shared declarations.
    pub diagnostics: Vec<FeaSyntaxDiagnostic>,
}

impl ModuleFile {
    pub fn declaration(&self, name: &str) -> Option<&SharedDecl> {
        self.declarations.iter().find(|d| d.name == name)
    }

    /// Whether `name` is part of the module's interface: a public shared declaration, a
    /// public library entry or a re-export.
    pub fn exports(&self, name: &str) -> bool {
        self.declarations
            .iter()
            .any(|d| d.name == name && !d.private)
            || self
                .library_entries
                .iter()
                .any(|(_, n, private)| n == name && !private)
            || self.reexports.iter().any(|u| local_name(u) == Some(name))
    }

    /// Whether `name` is declared here but written `private`.
    pub fn is_private(&self, name: &str) -> bool {
        self.declarations
            .iter()
            .any(|d| d.name == name && d.private)
            || self
                .library_entries
                .iter()
                .any(|(_, n, private)| n == name && *private)
    }

    /// Every name the module exports, in source order.
    pub fn exported_names(&self) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        for d in self.declarations.iter().filter(|d| !d.private) {
            out.push(d.name.clone());
        }
        for (_, n, private) in &self.library_entries {
            if !private {
                out.push(n.clone());
            }
        }
        for u in &self.reexports {
            if let Some(n) = local_name(u) {
                out.push(n.to_string());
            }
        }
        out
    }
}

/// The name an import item gives in the importing file.
pub fn local_name(item: &UseItem) -> Option<&str> {
    item.alias
        .as_deref()
        .or(item.symbol.as_ref().map(|(_, n)| n.as_str()))
}

/// Circuit library entry words, read by runmat-circuit.
const LIBRARY_WORDS: &[&str] = &["footprint", "symbol", "part"];

fn diagnostic(code: &str, span: Span, message: impl Into<String>) -> FeaSyntaxDiagnostic {
    FeaSyntaxDiagnostic::coded(code, span, message)
}

/// Reads the shared declarations, imports and re-exports of a `.module` source.
pub fn read_module(source: &str) -> ModuleFile {
    let syntax = parse_source(Dialect::Module, source);
    let docs = crate::doc_comment::doc_comments(source);
    let doc_above = |start: usize| {
        docs.iter()
            .find(|doc| {
                doc.target <= start
                    && source
                        .get(doc.target..start)
                        .is_some_and(|between| !between.contains('\n'))
            })
            .map(|doc| doc.text.clone())
    };
    let mut out = ModuleFile {
        diagnostics: syntax.diagnostics.clone(),
        ..ModuleFile::default()
    };
    for item in syntax.file().items() {
        match item {
            Item::Import(import) => {
                let items = import_items(&import);
                if import.is_export() {
                    out.reexports.extend(items);
                } else {
                    out.imports.extend(items);
                }
            }
            Item::Declaration(declaration) => {
                let word = declaration.keyword();
                let Some(name) = declaration.name() else {
                    continue;
                };
                if LIBRARY_WORDS.contains(&word.as_str()) {
                    out.library_entries
                        .push((word, name.text(), declaration.is_private()));
                    continue;
                }
                let Some(kind) = SharedKind::of_word(&word) else {
                    continue;
                };
                let span = declaration.span();
                let mut decl = SharedDecl {
                    kind,
                    name: name.text(),
                    private: declaration.is_private(),
                    type_text: declaration
                        .node()
                        .child(NodeKind::Type)
                        .map(|t| ast::compact_text(&t))
                        .or_else(|| declaration.type_text()),
                    value: None,
                    body: None,
                    doc: doc_above(span.start),
                    span,
                    name_span: name.span(),
                    field_spans: Vec::new(),
                };
                if kind == SharedKind::FeatureDef {
                    decl.body = declaration
                        .block()
                        .and_then(|b| source.get(b.span().start..b.span().end))
                        .map(str::to_string);
                } else if let Some(value) = declaration.value() {
                    let mut spans = Vec::new();
                    decl.value = Some(value_of(&value, "", &mut spans));
                    decl.field_spans = spans;
                }
                check_shape(&decl, &mut out.diagnostics);
                out.declarations.push(decl);
            }
            Item::Use(_) | Item::Error(_) => {}
        }
    }
    let mut seen = std::collections::BTreeMap::<String, Span>::new();
    for d in &out.declarations {
        if seen.insert(d.name.clone(), d.name_span).is_some() {
            out.diagnostics.push(diagnostic(
                "lang.module.duplicate",
                d.name_span,
                format!("`{}` is declared twice in this module", d.name),
            ));
        }
    }
    for (_, n, _) in &out.library_entries {
        if let Some(span) = seen.get(n) {
            out.diagnostics.push(diagnostic(
                "lang.module.duplicate",
                *span,
                format!("`{n}` is declared twice in this module"),
            ));
        }
    }
    out
}

/// The value of an expression; `spans` gains each record field's span under `at`.
fn value_of(expr: &Expr, at: &str, spans: &mut Vec<(String, Span)>) -> SharedValue {
    match expr {
        Expr::Number(n) => {
            let text = n.text();
            let value = text.parse::<f64>().unwrap_or(f64::NAN);
            SharedValue::Number { text, value }
        }
        Expr::Unary(u) if u.is_negative() => match u.operand().map(|o| value_of(&o, at, spans)) {
            Some(SharedValue::Number { text, value }) => SharedValue::Number {
                text: format!("-{text}"),
                value: -value,
            },
            Some(SharedValue::Quantity { text, value, unit }) => SharedValue::Quantity {
                text: format!("-{text}"),
                value: -value,
                unit,
            },
            _ => SharedValue::Expression(ast::compact_text(expr.syntax())),
        },
        Expr::Quantity(q) => match q.value() {
            Some(Expr::Number(n)) => {
                let text = n.text();
                SharedValue::Quantity {
                    value: text.parse::<f64>().unwrap_or(f64::NAN),
                    text,
                    unit: q.unit(),
                }
            }
            _ => SharedValue::Expression(ast::compact_text(expr.syntax())),
        },
        Expr::String(s) => SharedValue::Text(s.value()),
        Expr::Reference(r) => SharedValue::Reference(r.segments()),
        Expr::List(l) => SharedValue::List(
            l.items()
                .iter()
                .enumerate()
                .map(|(i, item)| value_of(item, &format!("{at}[{i}]"), spans))
                .collect(),
        ),
        Expr::Record(r) => SharedValue::Record(
            r.entries()
                .iter()
                .filter_map(|entry| {
                    let name = entry.name()?.text();
                    let path = if at.is_empty() {
                        name.clone()
                    } else {
                        format!("{at}.{name}")
                    };
                    spans.push((path.clone(), entry.syntax().trimmed_span()));
                    let value = entry.value().map(|v| value_of(&v, &path, spans))?;
                    Some((name, value))
                })
                .collect(),
        ),
        Expr::Group(g) => match g.inner() {
            Some(inner) => value_of(&inner, at, spans),
            None => SharedValue::Expression(ast::compact_text(expr.syntax())),
        },
        _ => SharedValue::Expression(ast::compact_text(expr.syntax())),
    }
}

/// The shape every kind needs; materials are checked field by field.
fn check_shape(decl: &SharedDecl, diagnostics: &mut Vec<FeaSyntaxDiagnostic>) {
    let word = decl.kind.word();
    let name = &decl.name;
    match decl.kind {
        SharedKind::Material => {
            if decl.type_text.is_some() {
                diagnostics.push(diagnostic(
                    "lang.module.shape",
                    decl.name_span,
                    format!("a material has no type: write `material {name} = {{ … }}`"),
                ));
            }
            match &decl.value {
                Some(SharedValue::Record(_)) => material::check(decl, diagnostics),
                _ => diagnostics.push(diagnostic(
                    "lang.module.shape",
                    decl.name_span,
                    format!(
                        "material `{name}` is a record: `material {name} = {{ mass_density = … }}`"
                    ),
                )),
            }
        }
        SharedKind::Input => {
            if decl.type_text.is_none() {
                diagnostics.push(diagnostic(
                    "lang.module.shape",
                    decl.name_span,
                    format!("input `{name}` needs a type: `input {name} : length = 3 mm`"),
                ));
            }
        }
        SharedKind::FeatureDef => {
            if decl.body.is_none() {
                diagnostics.push(diagnostic(
                    "lang.module.shape",
                    decl.name_span,
                    format!("`feature_def {name}` needs a block: `feature_def {name} {{ … }}`"),
                ));
            }
        }
        SharedKind::Profile | SharedKind::Table | SharedKind::Rule => {
            let example = match decl.kind {
                SharedKind::Profile => {
                    "rect_tube = { width = 20 mm, height = 20 mm, wall = 1.5 mm }"
                }
                SharedKind::Table => "gauge = { rows = [ … ] }",
                _ => "minimum_thickness = { value = 1.5 mm }",
            };
            if decl.type_text.is_none() || !matches!(decl.value, Some(SharedValue::Record(_))) {
                diagnostics.push(diagnostic(
                    "lang.module.shape",
                    decl.name_span,
                    format!("a {word} has a type and a record: `{word} {name} : {example}`"),
                ));
            }
        }
    }
}
