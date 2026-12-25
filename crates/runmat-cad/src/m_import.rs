//! What `.m` code reads from a design file or module (0.7.4 language §4b, grammar audit
//! decision 8): `import * as arm from "arm.part"` and `import { oak, wall_t as t } from
//! "lib/shop.module"`.
//!
//! The names resolve exactly as a design file's imports do
//! ([`runmat_language::shared::resolve::import_target`]): a module exports its public
//! declarations and its re-exports; a part or an assembly passes on its inputs and the materials
//! it imports. Values are plain data in SI units, which the runtime turns into MATLAB values:
//!
//! - an input or a module value: its value in SI units (`88.2 mm` reads as `0.0882`);
//! - a material: a record of its properties in SI units, groups as nested records
//!   (`oak.mass_density`, `steel.elastic.youngs_modulus`), with `color` and `source` as text.
//!
//! A `from` path resolves as in design files: `./` and `../` paths and bare paths from the
//! importer's folder, and `//` paths from the project root, the outermost folder above the
//! importer that holds a `runmat.toml`.
//!
//! Feature definitions, profiles, tables and rules shape geometry inside design files and have
//! no `.m` value; naming one is an error that says so. This module reads text only: mass
//! properties of a design need a kernel and are added by the runtime.

use crate::units::{QuantityKindId, Units};
use crate::value::{Evaluator, NoDynamicValues, ValueEnv, ValueExpr};
use runmat_language::document::UseItem;
use runmat_language::semantic::workspace_path::{self, folder_of, normalize, resolve_path};
use runmat_language::shared::material::Material;
use runmat_language::shared::resolve::{self, ModuleFiles};
use runmat_language::shared::{read_module, SharedDecl, SharedKind, SharedValue};
use runmat_language::Dialect;
use std::collections::BTreeMap;

/// A value `.m` code receives.
#[derive(Clone, Debug, PartialEq)]
pub enum MValue {
    Number(f64),
    /// `rows × cols`, column-major (a part's center of gravity and inertia).
    Matrix(usize, usize, Vec<f64>),
    Text(String),
    Record(Vec<(String, MValue)>),
}

impl MValue {
    /// The field `name` of a record.
    pub fn field(&self, name: &str) -> Option<&MValue> {
        match self {
            MValue::Record(fields) => fields.iter().find(|(k, _)| k == name).map(|(_, v)| v),
            _ => None,
        }
    }
}

/// One name a file offers `.m` code.
#[derive(Clone, Debug, PartialEq)]
pub struct Export {
    pub name: String,
    /// `material`, `input`, `feature_def`, `profile`, `table`, `rule` or `library entry`.
    pub kind: String,
    /// The `///` comment above its declaration.
    pub doc: Option<String>,
    /// The file that declares it.
    pub file: String,
    /// Its name's byte range in `file`, when known.
    pub at: Option<(usize, usize)>,
    /// Its value, or why `.m` code can't read it.
    pub value: Result<MValue, String>,
}

/// The files `.m` imports can name.
pub const IMPORTABLE: &[Dialect] = &[Dialect::Module, Dialect::Part, Dialect::Assembly];

/// `files` with `//` paths read from the project root, as design files read them.
struct ProjectFiles<'a>(&'a dyn ModuleFiles);

impl ModuleFiles for ProjectFiles<'_> {
    fn text(&self, path: &str) -> Option<String> {
        self.0.text(path)
    }

    fn locate(&self, importer: &str, from: &str) -> Option<String> {
        match workspace_path::project_root_relative(from) {
            Some(rest) => project_root(self.0, importer).map(|root| under(&root, rest)),
            None => self.0.locate(importer, from),
        }
    }
}

/// The project root seen from `importer`: the outermost folder above it that holds a
/// `runmat.toml` (the `//` of a `from` path).
pub fn project_root(files: &dyn ModuleFiles, importer: &str) -> Option<String> {
    workspace_path::project_root(folder_of(importer), |marker| files.text(marker).is_some())
}

/// Each folder above `importer`, nearest first, with the `runmat.toml` path that would make it
/// the project root.
pub fn root_markers(importer: &str) -> Vec<(String, String)> {
    workspace_path::project_root_markers(folder_of(importer))
}

/// The files that can hold what `from` names, seen from `importer`, for a host that supplies
/// files before they are read: the file itself, or for a `//` path every `runmat.toml` above the
/// importer and the file under each of those folders.
pub fn candidates(importer: &str, from: &str) -> Vec<String> {
    match workspace_path::project_root_relative(from) {
        Some(rest) => root_markers(importer)
            .into_iter()
            .flat_map(|(folder, marker)| [marker, under(&folder, rest)])
            .collect(),
        None => vec![resolve_path(importer, from)],
    }
}

fn under(folder: &str, rest: &str) -> String {
    if folder.is_empty() {
        normalize(rest)
    } else {
        normalize(&format!("{folder}/{rest}"))
    }
}

/// The file `from` names, seen from `importer`, after checking its kind and that it exists.
pub fn target(files: &dyn ModuleFiles, importer: &str, from: &str) -> Result<String, String> {
    let files = &ProjectFiles(files);
    let dialect = Dialect::for_path(from);
    if !dialect.is_some_and(|d| IMPORTABLE.contains(&d)) {
        return Err(format!(
            "`{from}` is not a file `.m` code imports from: an import names a `.module`, `.part` or `.assembly` file"
        ));
    }
    let path = files.locate(importer, from).ok_or_else(|| {
        if from.starts_with("//") {
            format!("`{from}` is root-relative, and no runmat.toml marks the project root")
        } else {
            format!("`{from}` names no file")
        }
    })?;
    if files.text(&path).is_none() {
        return Err(format!("no file `{path}` (imported as \"{from}\")"));
    }
    Ok(path)
}

/// Every name the file `from` offers, in source order.
pub fn exports(files: &dyn ModuleFiles, importer: &str, from: &str) -> Result<Vec<Export>, String> {
    let files = &ProjectFiles(files);
    let path = target(files, importer, from)?;
    match Dialect::for_path(&path) {
        Some(Dialect::Module) => Ok(module_exports(files, importer, from, &path)),
        _ => Ok(design_exports(files, &path)),
    }
}

/// `import * as x from "…"`: a record of every name with a value, plus `path`, the file's
/// workspace path.
pub fn namespace(files: &dyn ModuleFiles, importer: &str, from: &str) -> Result<MValue, String> {
    let files = &ProjectFiles(files);
    let path = target(files, importer, from)?;
    let all = exports(files, importer, from)?;
    let mut fields = vec![("path".to_string(), MValue::Text(path.clone()))];
    if Dialect::for_path(&path) == Some(Dialect::Module) {
        fields.extend(
            all.into_iter()
                .filter_map(|e| e.value.ok().map(|v| (e.name, v))),
        );
        return Ok(MValue::Record(fields));
    }
    let group = |kind: &str| {
        MValue::Record(
            all.iter()
                .filter(|e| e.kind == kind)
                .filter_map(|e| e.value.clone().ok().map(|v| (e.name.clone(), v)))
                .collect(),
        )
    };
    fields.push(("inputs".to_string(), group("input")));
    fields.push(("materials".to_string(), group("material")));
    Ok(MValue::Record(fields))
}

/// `import { name } from "…"`: the value of one name.
pub fn named(
    files: &dyn ModuleFiles,
    importer: &str,
    from: &str,
    name: &str,
) -> Result<MValue, String> {
    let files = &ProjectFiles(files);
    let all = exports(files, importer, from)?;
    match all.into_iter().find(|e| e.name == name) {
        Some(export) => export.value,
        None => {
            let names: Vec<String> = exports(files, importer, from)?
                .into_iter()
                .map(|e| e.name)
                .collect();
            let hint = resolve::closest(name, names.iter().map(String::as_str))
                .map(|n| format!("; did you mean `{n}`?"))
                .unwrap_or_default();
            let offered = if names.is_empty() {
                "it offers no names".to_string()
            } else {
                format!("it offers {}", list(&names))
            };
            Err(format!("`{from}` has no `{name}`: {offered}{hint}"))
        }
    }
}

fn list(names: &[String]) -> String {
    names
        .iter()
        .map(|n| format!("`{n}`"))
        .collect::<Vec<_>>()
        .join(", ")
}

fn module_exports(files: &dyn ModuleFiles, importer: &str, from: &str, path: &str) -> Vec<Export> {
    let Some(module) = files.text(path).map(|t| read_module(&t)) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for name in module.exported_names() {
        let item = UseItem {
            symbol: Some((String::new(), name.clone())),
            from: from.to_string(),
            alias: None,
            revision: None,
            span: Default::default(),
        };
        let export = match resolve::import_target(files, importer, &item) {
            Some(Ok(found)) => {
                let (kind, doc) = match &found.decl {
                    Some(d) => (d.kind.word().to_string(), d.doc.clone()),
                    None => ("library entry".to_string(), None),
                };
                let value = match &found.decl {
                    Some(d) => decl_value(files, &found.file, d),
                    None => Err(no_value(&name, "a circuit library entry")),
                };
                Export {
                    name,
                    kind,
                    doc,
                    at: found
                        .decl
                        .as_ref()
                        .map(|d| (d.name_span.start, d.name_span.end)),
                    file: found.file,
                    value,
                }
            }
            Some(Err(e)) => Export {
                name,
                kind: String::new(),
                doc: None,
                file: path.to_string(),
                at: None,
                value: Err(e),
            },
            None => continue,
        };
        out.push(export);
    }
    out
}

fn no_value(name: &str, what: &str) -> String {
    format!("`{name}` is {what}, which shapes design files and has no value in `.m` code; `.m` reads inputs, values and materials")
}

/// The value of a module declaration.
fn decl_value(files: &dyn ModuleFiles, file: &str, decl: &SharedDecl) -> Result<MValue, String> {
    match decl.kind {
        SharedKind::Material => Ok(material_record(&resolve::material(
            files, file, &decl.name,
        )?)),
        SharedKind::Input => input_value(decl),
        SharedKind::FeatureDef => Err(no_value(&decl.name, "a feature definition")),
        SharedKind::Profile => Err(no_value(&decl.name, "a profile")),
        SharedKind::Table => Err(no_value(&decl.name, "a table")),
        SharedKind::Rule => Err(no_value(&decl.name, "a rule")),
    }
}

fn evaluator() -> Evaluator<'static> {
    Evaluator {
        units: &Units,
        dynamic: &NoDynamicValues,
    }
}

/// A module value (`wall_t : length = 3 mm`) in SI units, its unit read against its type.
fn input_value(decl: &SharedDecl) -> Result<MValue, String> {
    let expr = match &decl.value {
        Some(SharedValue::Quantity { value, unit, .. }) => ValueExpr::qty(*value, unit),
        Some(SharedValue::Number { value, .. }) => ValueExpr::number(*value),
        Some(SharedValue::Text(text)) => return Ok(MValue::Text(text.clone())),
        _ => {
            return Err(format!(
                "`{}` has no literal value for `.m` code to read",
                decl.name
            ))
        }
    };
    let ev = evaluator();
    let env = ValueEnv::default();
    let dimension = decl
        .type_text
        .as_deref()
        .and_then(|t| Units.kind(&QuantityKindId::new(t)));
    let q = match dimension {
        Some(d) => ev.eval_expecting(&expr, &env, d),
        None => ev.eval(&expr, &env),
    }
    .map_err(|e| format!("`{}`: {e}", decl.name))?;
    Ok(MValue::Number(q.si))
}

/// A material's properties in SI units; groups become nested records.
pub fn material_record(m: &Material) -> MValue {
    let mut fields = Vec::new();
    for (key, value) in &m.fields {
        match value {
            SharedValue::Record(entries) => {
                let group: Vec<(String, MValue)> = entries
                    .iter()
                    .filter_map(|(name, _)| {
                        m.quantity(Some(key), name)
                            .ok()
                            .map(|si| (name.clone(), MValue::Number(si)))
                    })
                    .collect();
                fields.push((key.clone(), MValue::Record(group)));
            }
            SharedValue::Text(text) => fields.push((key.clone(), MValue::Text(text.clone()))),
            SharedValue::Quantity { .. } | SharedValue::Number { .. } => {
                if let Ok(si) = m.quantity(None, key) {
                    fields.push((key.clone(), MValue::Number(si)));
                }
            }
            _ => {}
        }
    }
    MValue::Record(fields)
}

/// A part's or an assembly's interface: its public inputs at their defaults and the materials
/// it imports.
fn design_exports(files: &dyn ModuleFiles, path: &str) -> Vec<Export> {
    let Some(text) = files.text(path) else {
        return Vec::new();
    };
    let (inputs, lets) = match Dialect::for_path(path) {
        Some(Dialect::Assembly) => {
            let parsed = crate::syntax::parse_assembly(path, &text);
            match parsed.document {
                Some(d) => (d.inputs, d.lets),
                None => return Vec::new(),
            }
        }
        _ => {
            let parsed = crate::syntax::parse_part(path, &text);
            match parsed.document {
                Some(d) => (d.inputs, d.lets),
                None => return Vec::new(),
            }
        }
    };
    let env = evaluator().evaluate_env(&inputs, &lets, &BTreeMap::new());
    let mut out = Vec::new();
    for input in inputs.iter().filter(|i| !i.private) {
        let name = input.name.as_str().to_string();
        let value = match env.inputs.get(&input.name) {
            Some(q) => Ok(MValue::Number(q.si)),
            None => Err(env
                .failed
                .get(&name)
                .map(|e| format!("input `{name}` of `{path}`: {e}"))
                .unwrap_or_else(|| format!("input `{name}` of `{path}` has no value"))),
        };
        out.push(Export {
            at: declared_at(&text, "input", &name),
            name,
            kind: "input".to_string(),
            doc: None,
            file: path.to_string(),
            value,
        });
    }
    let dialect = Dialect::for_path(path).unwrap_or(Dialect::Part);
    let syntax = runmat_language::parse_source(dialect, text);
    let imports: Vec<UseItem> = syntax
        .file()
        .items()
        .into_iter()
        .filter_map(|i| match i {
            runmat_language::ast::Item::Import(import) => {
                Some(runmat_language::document::import_items(&import))
            }
            _ => None,
        })
        .flatten()
        .collect();
    let (materials, _) = resolve::imported_materials(files, path, &imports);
    for (name, m) in materials {
        if name.contains('.') {
            continue;
        }
        let at = files
            .text(&m.file)
            .and_then(|t| read_module(&t).declaration(&m.name).map(|d| d.name_span))
            .map(|span| (span.start, span.end));
        out.push(Export {
            doc: m.doc.clone(),
            file: m.file.clone(),
            at,
            value: Ok(material_record(&m)),
            name,
            kind: "material".to_string(),
        });
    }
    out
}

/// The byte range of `name` in the first `<word> name` of `text` (`input length`).
fn declared_at(text: &str, word: &str, name: &str) -> Option<(usize, usize)> {
    let mut from = 0;
    while let Some(i) = text[from..].find(word) {
        let start = from + i;
        from = start + word.len();
        let before_ok = start == 0
            || !text[..start]
                .chars()
                .next_back()
                .is_some_and(|c| c.is_alphanumeric() || c == '_');
        let rest = &text[from..];
        let gap = rest.len() - rest.trim_start_matches([' ', '\t']).len();
        if !before_ok || gap == 0 || !rest[gap..].starts_with(name) {
            continue;
        }
        let end = from + gap + name.len();
        if text[end..]
            .chars()
            .next()
            .is_some_and(|c| c.is_alphanumeric() || c == '_')
        {
            continue;
        }
        return Some((from + gap, end));
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn files() -> BTreeMap<String, String> {
        BTreeMap::from([
            (
                "lib/shop.module".to_string(),
                "/// Kiln-dried oak.\nmaterial oak = { mass_density = 700 kg/m^3, color = \"#a0703c\", elastic = { youngs_modulus = 11 GPa, poissons_ratio = 0.35 } }\ninput wall_t : length = 3 mm\nprivate input secret : length = 1 mm\nfeature_def boss {\n    input h : length = 5 mm\n}\n".to_string(),
            ),
            (
                "mech/arm.part".to_string(),
                "import { oak } from \"../lib/shop.module\"\n\npart arm {\n    input length : length = 88.2 mm\n    private input hidden : length = 1 mm\n    let reach = input.length * 2\n}\n".to_string(),
            ),
        ])
    }

    #[test]
    fn a_namespace_import_reads_a_modules_values_and_materials_in_si() {
        let f = files();
        let shop = namespace(&f, "scripts/run.m", "../lib/shop.module").unwrap();
        assert_eq!(
            shop.field("path"),
            Some(&MValue::Text("lib/shop.module".into()))
        );
        assert_eq!(shop.field("wall_t"), Some(&MValue::Number(0.003)));
        let oak = shop.field("oak").unwrap();
        assert_eq!(oak.field("mass_density"), Some(&MValue::Number(700.0)));
        assert_eq!(oak.field("color"), Some(&MValue::Text("#a0703c".into())));
        let elastic = oak.field("elastic").unwrap();
        assert_eq!(elastic.field("youngs_modulus"), Some(&MValue::Number(11e9)));
        // Private names and names with no `.m` value are left out.
        assert!(shop.field("secret").is_none());
        assert!(shop.field("boss").is_none());
    }

    #[test]
    fn a_namespace_import_of_a_part_gives_its_inputs_and_materials() {
        let f = files();
        let arm = namespace(&f, "run.m", "mech/arm.part").unwrap();
        let inputs = arm.field("inputs").unwrap();
        let length = match inputs.field("length") {
            Some(MValue::Number(v)) => *v,
            other => panic!("{other:?}"),
        };
        assert!((length - 0.0882).abs() < 1e-12);
        assert!(inputs.field("hidden").is_none());
        let oak = arm.field("materials").unwrap().field("oak").unwrap();
        assert_eq!(oak.field("mass_density"), Some(&MValue::Number(700.0)));
    }

    #[test]
    fn named_imports_resolve_as_design_file_imports_do_and_report_what_is_missing() {
        let f = files();
        assert_eq!(
            named(&f, "run.m", "lib/shop.module", "wall_t"),
            Ok(MValue::Number(0.003))
        );
        let e = named(&f, "run.m", "lib/shop.module", "wal_t").unwrap_err();
        assert!(
            e.contains("has no `wal_t`") && e.contains("did you mean `wall_t`"),
            "{e}"
        );
        let e = named(&f, "run.m", "lib/shop.module", "boss").unwrap_err();
        assert!(e.contains("feature definition"), "{e}");
        let e = named(&f, "run.m", "lib/missing.module", "oak").unwrap_err();
        assert!(e.contains("no file `lib/missing.module`"), "{e}");
        let e = named(&f, "run.m", "data.csv", "oak").unwrap_err();
        assert!(e.contains("`.module`, `.part` or `.assembly`"), "{e}");
        let e = named(&f, "run.m", "mech/arm.part", "hidden").unwrap_err();
        assert!(e.contains("has no `hidden`"), "{e}");
    }

    #[test]
    fn root_paths_work_in_a_project_on_a_network_folder() {
        let shop = files().remove("lib/shop.module").unwrap();
        let f = BTreeMap::from([
            ("//server/share/p/runmat.toml".to_string(), String::new()),
            ("//server/share/p/lib/shop.module".to_string(), shop),
        ]);
        assert_eq!(
            named(&f, "//server/share/p/run.m", "//lib/shop.module", "wall_t"),
            Ok(MValue::Number(0.003))
        );
    }

    #[test]
    fn root_paths_read_from_the_outermost_folder_holding_runmat_toml() {
        let shop = files().remove("lib/shop.module").unwrap();
        let mut f = BTreeMap::from([
            ("/w/p/runmat.toml".to_string(), String::new()),
            ("/w/p/tools/runmat.toml".to_string(), String::new()),
            ("/w/p/lib/shop.module".to_string(), shop),
            (
                "/w/p/tools/lib/more.module".to_string(),
                "export { oak } from \"//lib/shop.module\"\n".to_string(),
            ),
        ]);
        let script = "/w/p/tools/scripts/run.m";
        assert_eq!(project_root(&f, script).as_deref(), Some("/w/p"));
        assert_eq!(
            named(&f, script, "//lib/shop.module", "wall_t"),
            Ok(MValue::Number(0.003))
        );
        // A module's own `//` imports read from the same root.
        let oak = named(&f, script, "../lib/more.module", "oak").unwrap();
        assert_eq!(oak.field("mass_density"), Some(&MValue::Number(700.0)));
        assert_eq!(
            candidates(script, "//lib/shop.module")[..4],
            [
                "/w/p/tools/scripts/runmat.toml",
                "/w/p/tools/scripts/lib/shop.module",
                "/w/p/tools/runmat.toml",
                "/w/p/tools/lib/shop.module",
            ]
        );
        f.retain(|path, _| !path.ends_with("runmat.toml"));
        let e = named(&f, script, "//lib/shop.module", "oak").unwrap_err();
        assert!(e.contains("no runmat.toml marks the project root"), "{e}");
    }
}
