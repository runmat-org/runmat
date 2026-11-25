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
                let index = uses
                    .iter()
                    .position(|u| runmat_language::shared::local_name(u) == Some(local.as_str()))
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
                let index = uses
                    .iter()
                    .position(|u| runmat_language::shared::local_name(u) == Some(local.as_str()))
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
