//! Materials and other shared declarations a part or assembly imports from `.module` files
//! ([`runmat_language::shared`]): `import { oak } from "//lib/shop.module"`, then
//! `material = material.oak`.
//!
//! An import of a name the module doesn't export (undeclared, or written `private`) is an
//! error on the import line. A module the workspace doesn't hold is an error when the folder it
//! names is part of the workspace; a file read on its own (no workspace) skips the check.

use super::ModuleScope;
use runmat_language::document::UseItem;
use runmat_language::semantic::workspace_path::folder_of;
use runmat_language::shared::material::Material;
use runmat_language::shared::resolve::{self, ModuleFiles};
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

/// The density (kg/m^3) a module material gives the part output's `material.<name>`, keyed by
/// that reference text, or why the material has none.
pub fn densities(materials: &BTreeMap<String, Material>) -> BTreeMap<String, Result<f64, String>> {
    materials
        .iter()
        .map(|(local, m)| {
            (
                format!("material.{local}"),
                m.quantity(None, "mass_density"),
            )
        })
        .collect()
}
