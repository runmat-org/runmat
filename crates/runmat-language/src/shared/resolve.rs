//! What an import of a module names (0.7.4 language §3.3, §3.4).
//!
//! - `import { oak } from "./shop.module"` names `oak` when the module declares it and does
//!   not write it `private`, or passes it on with `export { oak } from "…"`.
//! - A part passes on the materials it imports (decision 37: a part's inputs, materials and
//!   configurations are its interface by default): `import { oak } from "./table.part"` in a
//!   study names the material the part imported as `oak`.
//! - `extends = oak` names a material of the same module, else one the module imports.
//! - `import * as shop from "./shop.module"` names every name the module exports, each as
//!   `shop.<name>` ([`named_imports`]); `shop.oak`, `shop.boss(…)` and `gauges = shop.gauges`
//!   then find it as a named import's `oak` is found.
//!
//! A cycle of re-exports or of `extends` is refused, and the message names the chain.

use super::material::{self, Material};
use super::{read_module, ModuleFile, SharedDecl, SharedKind};
use crate::document::{import_items, UseItem};
use crate::semantic::workspace_path::resolve_path;
use crate::Dialect;
use std::collections::BTreeMap;

/// The files a resolution reads: texts by workspace path, and how a written `from` becomes a
/// path.
pub trait ModuleFiles {
    fn text(&self, path: &str) -> Option<String>;
    /// The file `from` names, seen from `importer`. The default resolves `./`, `../` and `/`
    /// paths against the importer's folder.
    fn locate(&self, importer: &str, from: &str) -> Option<String> {
        Some(resolve_path(importer, from))
    }
}

impl ModuleFiles for BTreeMap<String, String> {
    fn text(&self, path: &str) -> Option<String> {
        self.get(path).cloned()
    }
}

/// A name an import resolved to.
#[derive(Debug, Clone, PartialEq)]
pub struct Found {
    /// The module that declares it.
    pub file: String,
    /// Its declared name there.
    pub name: String,
    /// The shared declaration; `None` for a circuit library entry.
    pub decl: Option<SharedDecl>,
}

impl Found {
    pub fn kind(&self) -> Option<SharedKind> {
        self.decl.as_ref().map(|d| d.kind)
    }
}

fn read(files: &dyn ModuleFiles, path: &str) -> Result<ModuleFile, String> {
    files
        .text(path)
        .map(|t| read_module(&t))
        .ok_or_else(|| format!("no module `{path}` in this workspace"))
}

/// Each import as the names it brings in, with the index of its import line. A namespace
/// import of a module (`import * as shop from "./shop.module"`) brings in every name the module
/// exports, each under the local name `shop.<name>`; any other import stands as written. A
/// namespace whose module `files` doesn't hold brings in nothing.
pub fn named_imports(
    files: &dyn ModuleFiles,
    importer: &str,
    imports: &[UseItem],
) -> Vec<(usize, UseItem)> {
    let mut out = Vec::new();
    for (index, item) in imports.iter().enumerate() {
        let namespace = match (&item.symbol, &item.alias) {
            (None, Some(namespace))
                if matches!(Dialect::for_path(&item.from), Some(Dialect::Module)) =>
            {
                namespace
            }
            _ => {
                out.push((index, item.clone()));
                continue;
            }
        };
        let Some(module) = files
            .locate(importer, &item.from)
            .and_then(|target| files.text(&target))
            .map(|text| read_module(&text))
        else {
            continue;
        };
        for name in module.exported_names() {
            out.push((
                index,
                UseItem {
                    symbol: Some((String::new(), name.clone())),
                    alias: Some(format!("{namespace}.{name}")),
                    ..item.clone()
                },
            ));
        }
    }
    out
}

/// The index of the import line that brings `local` in: the named import of that local name,
/// or the namespace import `shop` of `shop.oak`.
pub fn import_index(imports: &[UseItem], local: &str) -> Option<usize> {
    imports
        .iter()
        .position(|u| super::local_name(u) == Some(local))
        .or_else(|| {
            let (namespace, _) = local.split_once('.')?;
            imports
                .iter()
                .position(|u| u.symbol.is_none() && u.alias.as_deref() == Some(namespace))
        })
}

/// `name` as module `file` exports it, following re-exports.
pub fn exported(files: &dyn ModuleFiles, file: &str, name: &str) -> Result<Found, String> {
    exported_in(files, file, name, &mut Vec::new())
}

fn exported_in(
    files: &dyn ModuleFiles,
    file: &str,
    name: &str,
    seen: &mut Vec<String>,
) -> Result<Found, String> {
    let key = format!("{file}#{name}");
    if seen.contains(&key) {
        seen.push(key);
        return Err(format!(
            "re-exports go round in a cycle: {}",
            seen.join(" → ")
        ));
    }
    seen.push(key);
    let module = read(files, file)?;
    if let Some(decl) = module.declaration(name) {
        if decl.private {
            return Err(format!(
                "`{name}` is private to `{file}`; only that module uses it"
            ));
        }
        return Ok(Found {
            file: file.to_string(),
            name: name.to_string(),
            decl: Some(decl.clone()),
        });
    }
    if let Some((_, n, private)) = module.library_entries.iter().find(|(_, n, _)| n == name) {
        if *private {
            return Err(format!(
                "`{name}` is private to `{file}`; only that module uses it"
            ));
        }
        return Ok(Found {
            file: file.to_string(),
            name: n.clone(),
            decl: None,
        });
    }
    if let Some(item) = module
        .reexports
        .iter()
        .find(|u| super::local_name(u) == Some(name))
    {
        let target = files
            .locate(file, &item.from)
            .ok_or_else(|| format!("`{}` names no file", item.from))?;
        let declared = item
            .symbol
            .as_ref()
            .map(|(_, n)| n.as_str())
            .unwrap_or(name);
        return exported_in(files, &target, declared, seen);
    }
    let exports = module
        .declarations
        .iter()
        .filter(|d| !d.private)
        .map(|d| d.name.as_str())
        .chain(
            module
                .library_entries
                .iter()
                .filter(|(_, _, private)| !private)
                .map(|(_, n, _)| n.as_str()),
        )
        .chain(module.reexports.iter().filter_map(super::local_name));
    match closest(name, exports) {
        // The name first, so the editor's quick fix replaces it with the suggestion.
        Some(close) => Err(format!(
            "`{name}` is not declared in `{file}`; did you mean `{close}`?"
        )),
        None => Err(format!("`{file}` declares no `{name}`")),
    }
}

/// The export nearest `name` when it is a plausible misspelling: at most a third of its letters
/// off.
pub fn closest<'a>(name: &str, candidates: impl Iterator<Item = &'a str>) -> Option<&'a str> {
    let limit = (name.chars().count().max(3) / 3).max(1);
    candidates
        .filter(|c| *c != name)
        .map(|c| (distance(name, c), c))
        .filter(|(d, _)| *d <= limit)
        .min()
        .map(|(_, c)| c)
}

/// Edit distance between two names (insertions, deletions, substitutions and adjacent swaps).
fn distance(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let mut d = vec![vec![0usize; b.len() + 1]; a.len() + 1];
    for (i, row) in d.iter_mut().enumerate() {
        row[0] = i;
    }
    for j in 0..=b.len() {
        d[0][j] = j;
    }
    for i in 1..=a.len() {
        for j in 1..=b.len() {
            let cost = usize::from(a[i - 1] != b[j - 1]);
            d[i][j] = (d[i - 1][j] + 1)
                .min(d[i][j - 1] + 1)
                .min(d[i - 1][j - 1] + cost);
            if i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1] {
                d[i][j] = d[i][j].min(d[i - 2][j - 2] + 1);
            }
        }
    }
    d[a.len()][b.len()]
}

/// What one import item names, when its `from` is a module or a part. `None` for any other
/// file kind (designs resolve through the CAD and circuit scopes).
pub fn import_target(
    files: &dyn ModuleFiles,
    importer: &str,
    item: &UseItem,
) -> Option<Result<Found, String>> {
    let (_, name) = item.symbol.as_ref()?;
    let dialect = Dialect::for_path(&item.from)?;
    let target = match files.locate(importer, &item.from) {
        Some(t) => t,
        None => return Some(Err(format!("`{}` names no file", item.from))),
    };
    match dialect {
        Dialect::Module => Some(exported(files, &target, name)),
        Dialect::Part => {
            // The part itself is a design, resolved elsewhere; its materials pass on.
            if Dialect::Part.stem(&target) == *name {
                return None;
            }
            let text = files.text(&target)?;
            let syntax = crate::parse_source(Dialect::Part, text);
            let passed = syntax.file().items().into_iter().find_map(|i| match i {
                crate::ast::Item::Import(import) => import_items(&import)
                    .into_iter()
                    .find(|u| super::local_name(u) == Some(name.as_str())),
                _ => None,
            })?;
            let found = import_target(files, &target, &passed)?;
            Some(found.and_then(|f| match f.kind() {
                Some(SharedKind::Material) | Some(SharedKind::Input) => Ok(f),
                _ => Err(format!(
                    "`{name}` is not part of `{}`'s interface: a part passes on its inputs, materials and configurations",
                    item.from
                )),
            }))
        }
        _ => None,
    }
}

/// The material `name` of module `file`, with its `extends` chain applied.
pub fn material(files: &dyn ModuleFiles, file: &str, name: &str) -> Result<Material, String> {
    material_in(files, file, name, &mut Vec::new())
}

fn material_in(
    files: &dyn ModuleFiles,
    file: &str,
    name: &str,
    chain: &mut Vec<String>,
) -> Result<Material, String> {
    let key = format!("{file}#{name}");
    if chain.contains(&key) {
        chain.push(key);
        return Err(format!(
            "`extends` goes round in a cycle: {}",
            chain.join(" → ")
        ));
    }
    chain.push(key);
    let module = read(files, file)?;
    let decl = match module.declaration(name) {
        Some(d) if d.kind == SharedKind::Material => d.clone(),
        Some(d) => {
            return Err(format!(
                "`{name}` in `{file}` is {} `{}`, not a material",
                if d.kind.word().starts_with(['a', 'e', 'i', 'o', 'u']) {
                    "an"
                } else {
                    "a"
                },
                d.kind.word()
            ))
        }
        None => {
            // A re-export or an import of the module.
            let found = exported(files, file, name).or_else(|e| {
                module
                    .imports
                    .iter()
                    .find(|u| super::local_name(u) == Some(name))
                    .and_then(|u| import_target(files, file, u))
                    .unwrap_or(Err(e))
            })?;
            if found.file == file && found.name == name {
                return Err(format!("`{file}` declares no material `{name}`"));
            }
            return material_in(files, &found.file, &found.name, chain);
        }
    };
    let base = match material::extends(&decl) {
        Some(base) => Some(
            material_in(files, file, base, chain)
                .map_err(|e| format!("material `{name}` extends `{base}`: {e}"))?,
        ),
        None => None,
    };
    Ok(material::applied(&decl, file, base.as_ref()))
}

/// The materials a file's imports name, by local name, and each import that fails, with its
/// item index and message. Imports of designs are left out.
pub fn imported_materials(
    files: &dyn ModuleFiles,
    importer: &str,
    imports: &[UseItem],
) -> (BTreeMap<String, Material>, Vec<(usize, String)>) {
    let mut out = BTreeMap::new();
    let mut errors = Vec::new();
    for (index, item) in named_imports(files, importer, imports) {
        let Some(found) = import_target(files, importer, &item) else {
            continue;
        };
        match found {
            Ok(f) if f.kind() == Some(SharedKind::Material) => {
                match material(files, &f.file, &f.name) {
                    Ok(m) => {
                        if let Some(local) = super::local_name(&item) {
                            out.insert(local.to_string(), m);
                        }
                    }
                    Err(e) => errors.push((index, e)),
                }
            }
            Ok(_) => {}
            Err(e) => errors.push((index, e)),
        }
    }
    (out, errors)
}

/// Imports that name nothing a module exports, as `(index in imports, message)`.
pub type ImportErrors = Vec<(usize, String)>;

/// The declarations of `kind` that `imports` name, by local name, with the module that
/// declares each; and each import that names nothing a module exports, as
/// `(index in imports, message)`. Imports of other kinds are skipped.
pub fn imported_of_kind(
    files: &dyn ModuleFiles,
    importer: &str,
    imports: &[UseItem],
    kind: SharedKind,
) -> (Vec<(String, Found)>, ImportErrors) {
    let mut out = Vec::new();
    let mut errors = Vec::new();
    for (index, item) in named_imports(files, importer, imports) {
        match import_target(files, importer, &item) {
            Some(Ok(found)) if found.kind() == Some(kind) => {
                if let Some(local) = super::local_name(&item) {
                    out.push((local.to_string(), found));
                }
            }
            Some(Err(e)) => errors.push((index, e)),
            _ => {}
        }
    }
    (out, errors)
}
