//! Materials and other shared declarations a part or assembly imports from `.module` files
//! ([`runmat_language::shared`]): `import { oak } from "//lib/shop.module"`, then
//! `material = material.oak`.
//!
//! An import of a name the module doesn't export (undeclared, or written `private`) is an
//! error on the import line. A module the workspace doesn't hold is an error when the folder it
//! names is part of the workspace; a file read on its own (no workspace) skips the check.

use super::ModuleScope;
use runmat_language::document::UseItem;
use runmat_language::json::Json;
use runmat_language::semantic::workspace_path::folder_of;
use runmat_language::shared::material::Material;
use runmat_language::shared::resolve::{self, ModuleFiles};
use runmat_language::shared::{SharedKind, SharedValue};
use std::collections::BTreeMap;

impl ModuleFiles for ModuleScope {
    fn text(&self, path: &str) -> Option<String> {
        self.module_texts.get(path).cloned()
    }

    fn locate(&self, importer: &str, from: &str) -> Option<String> {
        self.path_of(folder_of(importer), from).ok()
    }
}

/// The materials `uses` import from modules, by local name, and each import that names
/// nothing a module exports, as `(index in uses, message)`.
pub fn imported_materials(
    path: &str,
    uses: &[UseItem],
    scope: &ModuleScope,
) -> (BTreeMap<String, Material>, Vec<(usize, String)>) {
    let known: Vec<UseItem> = uses
        .iter()
        .map(|u| {
            let held = ModuleFiles::locate(scope, path, &u.from).is_some_and(|f| {
                scope.module_texts.contains_key(&f) || {
                    // A folder the workspace indexes but no such module in it: report it.
                    scope.scope.folders.contains_key(folder_of(&f))
                        && !scope.module_texts.is_empty()
                }
            });
            if u.from.ends_with(".module") && !held {
                // Not checked: the module is outside what this read holds.
                UseItem {
                    symbol: None,
                    ..u.clone()
                }
            } else {
                u.clone()
            }
        })
        .collect();
    resolve::imported_materials(scope, path, &known)
}

/// The uses whose module this read holds; the rest lose their symbol, so they are skipped.
fn held(path: &str, uses: &[UseItem], scope: &ModuleScope) -> Vec<UseItem> {
    uses.iter()
        .map(|u| {
            let held = ModuleFiles::locate(scope, path, &u.from)
                .is_some_and(|f| scope.module_texts.contains_key(&f));
            if u.from.ends_with(".module") && !held {
                UseItem {
                    symbol: None,
                    ..u.clone()
                }
            } else {
                u.clone()
            }
        })
        .collect()
}

/// The `input`s `uses` import from modules, as the `let` records a part or assembly evaluates
/// them with (`{ name, kind, value, import }`), by local name. An imported input is a
/// constant: it needs a number or a quantity as its value. Errors are `(index in uses,
/// message)`.
pub fn imported_constants(
    path: &str,
    uses: &[UseItem],
    scope: &ModuleScope,
) -> (Vec<(String, Json)>, resolve::ImportErrors) {
    let uses = held(path, uses, scope);
    let (found, _) = resolve::imported_of_kind(scope, path, &uses, SharedKind::Input);
    let mut out = Vec::new();
    let mut errors = Vec::new();
    for (local, f) in found {
        let Some(decl) = &f.decl else { continue };
        let value = match decl.value.as_ref().and_then(value_json) {
            Some(value) => value,
            None => {
                let index = runmat_language::shared::resolve::import_index(&uses, local.as_str())
                    .unwrap_or(0);
                errors.push((
                    index,
                    format!(
                        "input `{}` ({}) is imported as a constant, so it needs a number or a quantity as its value: `input {} : length = 3 mm`",
                        f.name, f.file, f.name
                    ),
                ));
                continue;
            }
        };
        let mut record = vec![("name".into(), Json::String(local.clone()))];
        if let Some(kind) = &decl.type_text {
            record.push(("kind".into(), Json::String(kind.clone())));
        }
        record.push(("value".into(), value));
        record.push(("import".into(), Json::String(f.file.clone())));
        out.push((local, Json::Object(record)));
    }
    (out, errors)
}

fn number(value: f64) -> Json {
    serde_json::Number::from_f64(value).map_or(Json::Null, Json::Number)
}

/// The density (kg/m^3) each module material gives, by its local name, or why it has none.
/// The display look of the module materials a file imports, by local name: each one's
/// `color` and `section_lining` ([`crate::appearance::MaterialLook`]).
pub fn looks(materials: &BTreeMap<String, Material>) -> crate::appearance::Looks {
    use crate::model::materials::SectionSymbol;
    materials
        .iter()
        .map(|(local, m)| {
            let look = crate::appearance::MaterialLook {
                color: m.color().and_then(crate::appearance::parse_srgb_hex),
                section: m
                    .section_lining()
                    .and_then(SectionSymbol::from_word)
                    .unwrap_or_default(),
                declaration: crate::appearance::MaterialDeclaration {
                    module: m.file.clone(),
                    name: m.name.clone(),
                },
            };
            (local.clone(), look)
        })
        .collect()
}

pub fn densities(materials: &BTreeMap<String, Material>) -> crate::model::materials::Declared {
    materials
        .iter()
        .map(|(local, m)| (local.clone(), m.quantity(None, "mass_density")))
        .collect()
}

/// The weldment `profile`s `uses` import from modules, each as the profile record a member
/// group holds (`{ profile = rect_tube, width = …, … }`), by local name. A profile's fields
/// are numbers or quantities. Errors are `(index in uses, message)`.
pub fn imported_profiles(
    path: &str,
    uses: &[UseItem],
    scope: &ModuleScope,
) -> (Vec<(String, Json)>, resolve::ImportErrors) {
    let uses = held(path, uses, scope);
    let (found, _) = resolve::imported_of_kind(scope, path, &uses, SharedKind::Profile);
    let mut out = Vec::new();
    let mut errors = Vec::new();
    for (local, f) in found {
        let Some(decl) = &f.decl else { continue };
        let fields = match (&decl.type_text, &decl.value) {
            (Some(family), Some(SharedValue::Record(fields))) => {
                let mut record = vec![("profile".to_string(), Json::String(family.clone()))];
                let mut ok = true;
                for (name, value) in fields {
                    match value_json(value) {
                        Some(v) => record.push((name.clone(), v)),
                        None => ok = false,
                    }
                }
                ok.then_some(record)
            }
            _ => None,
        };
        match fields {
            Some(record) => out.push((local, Json::Object(record))),
            None => {
                let index = runmat_language::shared::resolve::import_index(&uses, local.as_str())
                    .unwrap_or(0);
                errors.push((
                    index,
                    format!(
                        "profile `{}` ({}) needs a family and sizes as numbers or quantities: `profile {} : rect_tube = {{ width = 20 mm, height = 20 mm, wall = 1.5 mm }}`",
                        f.name, f.file, f.name
                    ),
                ));
            }
        }
    }
    (out, errors)
}

/// The `feature_def`s `uses` import from modules, each as the definition record a part holds
/// (`{ name, params, features, import }`) under its local name, so an instance finds it as it
/// finds one written in the part ([`crate::syntax::feature_calls`]). A definition's block reads
/// as a part's body: its `input`s are the parameters and its sketches and features the
/// template. Errors are `(index in uses, message)`.
pub fn imported_feature_defs(
    path: &str,
    uses: &[UseItem],
    scope: &ModuleScope,
) -> (Vec<Json>, resolve::ImportErrors) {
    let uses = held(path, uses, scope);
    let (found, _) = resolve::imported_of_kind(scope, path, &uses, SharedKind::FeatureDef);
    let mut out = Vec::new();
    let mut errors = Vec::new();
    for (local, f) in found {
        let Some(body) = f.decl.as_ref().and_then(|d| d.body.as_deref()) else {
            continue;
        };
        let index =
            runmat_language::shared::resolve::import_index(&uses, local.as_str()).unwrap_or(0);
        // The block as the body of a part named after it, in the module's folder.
        let as_part = format!("{}/{}.part", folder_of(&f.file), f.name);
        let parsed = crate::syntax::parse_part(&as_part, &format!("part {} {body}\n", f.name));
        let first = parsed.diagnostics.first().map(|d| d.message.clone());
        let def = match (parsed.document, first) {
            (Some(document), None) if document.lets.is_empty() => {
                crate::model::detail::FeatureDef {
                    name: local.clone(),
                    params: document.inputs,
                    slots: Vec::new(),
                    features: document.features,
                    import: Some(f.file.clone()),
                }
            }
            (Some(_), None) => {
                errors.push((
                    index,
                    format!(
                        "feature_def `{}` ({}) computes `let` values; a feature definition takes its sizes from inputs",
                        f.name, f.file
                    ),
                ));
                continue;
            }
            (_, message) => {
                errors.push((
                    index,
                    format!(
                        "feature_def `{}` ({}) doesn't read as a part body: {}",
                        f.name,
                        f.file,
                        message.unwrap_or_default()
                    ),
                ));
                continue;
            }
        };
        match Json::from_serialize(&def) {
            Ok(json) => out.push(json),
            Err(e) => errors.push((index, e.to_string())),
        }
    }
    (out, errors)
}

/// The gauge tables, bend tables and bend rules `uses` import from modules, by local name, for
/// a part's `sheet_metal = { gauges = …, bend_table = … }`. A rule of another type (a design
/// or drafting rule) is not a bend rule: it is kept as [`Imported::Unchecked`], which no check
/// reads yet. Errors are `(index in uses, message)`.
pub fn imported_sheet_metal(
    path: &str,
    uses: &[UseItem],
    scope: &ModuleScope,
) -> (
    crate::model::sheet_metal::tables::Imports,
    resolve::ImportErrors,
) {
    use crate::model::sheet_metal::tables::Imported;
    let uses = held(path, uses, scope);
    let mut out = crate::model::sheet_metal::tables::Imports::new();
    let mut errors = Vec::new();
    for kind in [SharedKind::Table, SharedKind::Rule] {
        let (found, _) = resolve::imported_of_kind(scope, path, &uses, kind);
        for (local, f) in found {
            let Some(decl) = &f.decl else { continue };
            let index =
                runmat_language::shared::resolve::import_index(&uses, local.as_str()).unwrap_or(0);
            let read = match (kind, decl.type_text.as_deref()) {
                (SharedKind::Table, Some("gauge")) => {
                    sheet_rows(decl, gauge_row).map(|rows| Imported::Gauges {
                        table: crate::model::sheet_metal::GaugeTable {
                            name: f.name.clone(),
                            rows,
                        },
                    })
                }
                (SharedKind::Table, Some("bend")) => {
                    sheet_rows(decl, bend_row).map(|rows| Imported::Bends {
                        table: crate::model::sheet_metal::BendTable {
                            name: f.name.clone(),
                            rows,
                        },
                    })
                }
                (SharedKind::Table, other) => Err(format!(
                    "a table's type is `gauge` or `bend`, not `{}`",
                    other.unwrap_or_default()
                )),
                (_, Some(rule)) => match bend_rule(rule, decl.value.as_ref()) {
                    Some(read) => read.map(|rule| Imported::Rule { rule }),
                    // Kept, so the part says no check reads it and naming it in
                    // `sheet_metal` says why.
                    None => Ok(Imported::Unchecked {
                        rule_type: rule.to_owned(),
                    }),
                },
                _ => continue,
            };
            match read {
                Ok(imported) => {
                    out.insert(local, imported);
                }
                Err(e) => errors.push((
                    index,
                    format!("{} `{}` ({}): {e}", kind.word(), f.name, f.file),
                )),
            }
        }
    }
    (out, errors)
}

/// The rows of a table record (`{ rows = [ { … }, … ] }`), each read by `row`.
fn sheet_rows<T>(
    decl: &runmat_language::shared::SharedDecl,
    row: fn(&SharedValue) -> Result<T, String>,
) -> Result<Vec<T>, String> {
    match decl.value.as_ref().and_then(|v| v.field("rows")) {
        Some(SharedValue::List(items)) => items
            .iter()
            .enumerate()
            .map(|(i, item)| row(item).map_err(|e| format!("row {}: {e}", i + 1)))
            .collect(),
        _ => Err("it needs `rows = [ { … }, … ]`".into()),
    }
}

/// A field of a record as SI: a length in metres, an angle in radians, a number as written.
fn si(
    record: &SharedValue,
    key: &str,
    dimension: runmat_types::PhysicalDimension,
) -> Result<f64, String> {
    match record.field(key) {
        Some(SharedValue::Quantity { value, unit, .. }) => {
            runmat_types::physical::parse_unit_expecting(unit, dimension)
                .ok()
                .filter(|u| u.dimension() == dimension)
                .ok_or_else(|| {
                    format!("`{key}` is in {unit}, which doesn't measure what it holds")
                })?
                .to_canonical(*value)
                .map_err(|e| e.to_string())
        }
        Some(SharedValue::Number { value, .. })
            if dimension == runmat_types::PhysicalDimension::DIMENSIONLESS =>
        {
            Ok(*value)
        }
        Some(_) => Err(format!("`{key}` needs a unit (`{key} = 1.5 mm`)")),
        None => Err(format!("it has no `{key}`")),
    }
}

fn gauge_row(row: &SharedValue) -> Result<crate::model::sheet_metal::GaugeRow, String> {
    use runmat_types::PhysicalDimension as D;
    let gauge = match row.field("gauge") {
        Some(SharedValue::Number { text, .. }) => text.clone(),
        Some(SharedValue::Text(text)) => text.clone(),
        _ => return Err("it needs `gauge = 16` or `gauge = \"16\"`".into()),
    };
    Ok(crate::model::sheet_metal::GaugeRow {
        gauge,
        thickness: si(row, "thickness", D::LENGTH)?,
        bend_radius: si(row, "bend_radius", D::LENGTH)?,
        k_factor: si(row, "k", D::DIMENSIONLESS)?,
    })
}

fn bend_row(row: &SharedValue) -> Result<crate::model::sheet_metal::BendTableRow, String> {
    use runmat_types::PhysicalDimension as D;
    Ok(crate::model::sheet_metal::BendTableRow {
        thickness: si(row, "thickness", D::LENGTH)?,
        radius: si(row, "radius", D::LENGTH)?,
        angle: si(row, "angle", D::DIMENSIONLESS)?,
        allowance: si(row, "allowance", D::LENGTH)?,
    })
}

/// A bend rule of type `rule` (one of [`BEND_RULE_TYPES`]), or `None` for a rule of another
/// type.
///
/// [`BEND_RULE_TYPES`]: crate::model::sheet_metal::tables::BEND_RULE_TYPES
fn bend_rule(
    rule: &str,
    value: Option<&SharedValue>,
) -> Option<Result<crate::model::sheet_metal::BendRule, String>> {
    use crate::model::sheet_metal::BendRule;
    use crate::value::ValueExpr;
    let length = |key: &str| -> Result<ValueExpr, String> {
        match value.and_then(|v| v.field(key)) {
            Some(SharedValue::Quantity { value, unit, .. }) => Ok(ValueExpr::Quantity {
                value: *value,
                unit: unit.clone(),
            }),
            _ => Err(format!("it needs `{key} = <length>` (`{key} = 3.2 mm`)")),
        }
    };
    Some(match rule {
        "k_factor" => match value.and_then(|v| v.field("k")) {
            Some(SharedValue::Number { value, .. }) => Ok(BendRule::KFactor {
                k: ValueExpr::number(*value),
            }),
            _ => Err("it needs `k = <number>` (`k = 0.44`)".into()),
        },
        "din6935" => Ok(BendRule::Din6935),
        "bend_deduction" => length("value").map(|value| BendRule::Deduction { value }),
        "bend_allowance" => length("value").map(|value| BendRule::Allowance { value }),
        _ => return None,
    })
}

/// A number or a quantity as the value record a model holds.
fn value_json(value: &SharedValue) -> Option<Json> {
    Some(match value {
        SharedValue::Quantity { value, unit, .. } => Json::Object(vec![
            ("form".into(), Json::String("quantity".into())),
            ("value".into(), number(*value)),
            ("unit".into(), Json::String(unit.clone())),
        ]),
        SharedValue::Number { value, .. } => Json::Object(vec![
            ("form".into(), Json::String("number".into())),
            ("value".into(), number(*value)),
        ]),
        _ => return None,
    })
}

/// The materials a part or assembly names (`material = material.x`, a member group's
/// `material`, `assign material.x to …`) that no import brings in, as `(json path, name)`.
/// There is no built-in material table: every material is a declaration in a `.module` that the
/// file imports, by name or through a namespace (`import * as lib from …` and `lib.x`).
pub fn undeclared_materials(json: &Json, uses: &[UseItem]) -> Vec<(String, String)> {
    let mut names = std::collections::BTreeSet::new();
    let mut namespaces = std::collections::BTreeSet::new();
    for u in uses {
        match (&u.symbol, &u.alias) {
            (Some((_, name)), alias) => {
                names.insert(alias.clone().unwrap_or_else(|| name.clone()));
            }
            (None, Some(alias)) => {
                namespaces.insert(alias.clone());
            }
            (None, None) => {}
        }
    }
    let mut out = Vec::new();
    material_fields(json, "", &mut |at, written| {
        let name = crate::model::materials::material_name(written);
        let declared = names.contains(name)
            || name
                .split_once('.')
                .is_some_and(|(space, _)| namespaces.contains(space));
        if !declared && !name.is_empty() {
            out.push((at.to_owned(), name.to_owned()));
        }
    });
    out
}

/// Each string under a `material` key, with its json path.
fn material_fields(json: &Json, at: &str, visit: &mut dyn FnMut(&str, &str)) {
    match json {
        Json::Object(obj) => {
            for (key, value) in obj {
                let path = if at.is_empty() {
                    key.clone()
                } else {
                    format!("{at}.{key}")
                };
                match value {
                    Json::String(text) if key == "material" => visit(&path, text),
                    _ => material_fields(value, &path, visit),
                }
            }
        }
        Json::Array(items) => {
            for (i, item) in items.iter().enumerate() {
                material_fields(item, &format!("{at}[{i}]"), visit);
            }
        }
        _ => {}
    }
}
