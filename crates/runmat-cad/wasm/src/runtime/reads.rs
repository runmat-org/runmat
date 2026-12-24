//! The files a design is built from: the `reads` of a compile's answer.
//!
//! `files` are the workspace files the answer rests on besides the design itself, and `missing`
//! those it asked for that the workspace doesn't have. An assembly's `byFile` says the same for
//! each part, board and sub-assembly in it: what that file's own shape needs.
//!
//! A list is whole or it isn't given. A design that calls a `.m` function can read files the
//! lists don't name, so it has no `reads`, and in an assembly neither has the file that does or
//! any sub-assembly that places it. No entry means the files aren't known.
//!
//! Two things a build looks at aren't listed: the other designs of a folder a name is looked up
//! in, and a release store the project doesn't have yet.

use super::{
    definitions, is_assembly, module_closure, module_imports, module_scope, part_dependencies,
    releases, resolve_path, Files,
};
use runmat_cad::assembly::model::DefinitionKind;
use runmat_cad::modules::ModuleScope;
use runmat_cad::refs::release_store::store_path;
use runmat_cad::syntax::parse_assembly_in;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};

/// What one design is built from besides itself.
#[derive(Clone, Debug, Default, PartialEq)]
struct Reads {
    files: BTreeSet<String>,
    missing: BTreeSet<String>,
    /// It calls a `.m` function, whose own files aren't listed.
    calls: bool,
}

impl Reads {
    fn add(&mut self, file: String, files: &Files) {
        if files.contains_key(&file) {
            self.files.insert(file);
        } else {
            self.missing.insert(file);
        }
    }

    fn join(&mut self, other: &Reads) {
        self.files.extend(other.files.iter().cloned());
        self.missing.extend(other.missing.iter().cloned());
        self.calls |= other.calls;
    }
}

/// The STEP files, library files and gauge and bend tables the part `path` reads, and those a
/// library file reads in turn: the ones among `files`, and the ones asked for that aren't.
pub(super) fn part_files(path: &str, text: &str, files: &Files) -> [BTreeSet<String>; 2] {
    let name = |path: &str| path.rsplit('/').next().map(str::to_owned);
    let mut read = BTreeSet::new();
    let mut missing = BTreeSet::new();
    let mut seen = BTreeSet::new();
    let mut queue = vec![(path.to_owned(), text)];
    while let Some((at, text)) = queue.pop() {
        for file in part_dependencies(&at, text).iter() {
            if file == path
                || file.ends_with('/')
                || file.ends_with(".module")
                || file.contains(runmat_cad::refs::release_store::STORE_FOLDER)
                || !seen.insert(file.clone())
            {
                continue;
            }
            // The kernel's host finds a STEP file by the end of its path, so any file of that
            // name can be the one it reads.
            let lower = file.to_ascii_lowercase();
            let step = lower.ends_with(".step") || lower.ends_with(".stp");
            let resolved = resolve_path(&at, file, files);
            let mut found = false;
            for (p, content) in files
                .iter()
                .filter(|(p, _)| *p == file || **p == resolved || (step && name(p) == name(file)))
            {
                found = true;
                if read.insert(p.clone()) && p.ends_with(".part") {
                    queue.push((p.clone(), content));
                }
            }
            if !found {
                missing.insert(resolved);
            }
        }
    }
    [read, missing]
}

/// The modules `path` imports, in turn.
fn modules(path: &str, text: &str, files: &Files, out: &mut Reads) {
    let closure = module_closure(path, text, files);
    let imported = closure
        .iter()
        .flat_map(|(module, text)| module_imports(module, text))
        .chain(module_imports(path, text));
    for module in imported {
        out.add(module, files);
    }
}

fn part(path: &str, text: &str, files: &Files) -> Reads {
    let mut out = Reads::default();
    modules(path, text, files, &mut out);
    let [read, missing] = part_files(path, text, files);
    out.files.extend(read);
    out.missing.extend(missing);
    // The part's own folder is among its dependencies only for the functions it calls.
    let folder = format!("{}/", super::folder(path));
    out.calls = part_dependencies(path, text).contains(&folder);
    out
}

/// A circuit's board: its layout, the circuit, the sheets, modules and libraries they name.
fn board(path: &str, files: &Files) -> Reads {
    use runmat_circuit::runtime::{dependency_files, values};
    let mut out = Reads::default();
    let mut queue = vec![crate::board::layout_path(path), path.to_owned()];
    let mut seen = BTreeSet::new();
    while let Some(file) = queue.pop() {
        if !seen.insert(file.clone()) {
            continue;
        }
        if let Some(text) = files.get(&file) {
            queue.extend(dependency_files(&file, text, files));
            out.calls |= is_circuit(&file)
                && runmat_circuit::syntax::parse_circuit(&file, text)
                    .design
                    .is_some_and(|design| values::has_calls(&design));
        }
        // A project without a lock has the built-in library's versions.
        let optional = file.ends_with(".lock");
        if file != path && (!optional || files.contains_key(&file)) {
            out.add(file, files);
        }
    }
    out
}

fn is_circuit(path: &str) -> bool {
    path.to_ascii_lowercase().ends_with(".circuit")
}

/// The designs one assembly text places, by file, with what else it reads itself. `released`
/// takes the texts of the revisions it pins, which come from a release store.
struct Placed {
    own: Reads,
    designs: Vec<(String, DefinitionKind)>,
    released: Vec<(String, DefinitionKind, String)>,
}

fn placed(path: &str, text: &str, files: &Files, scope: &ModuleScope) -> Placed {
    let mut out = Placed {
        own: Reads::default(),
        designs: Vec::new(),
        released: Vec::new(),
    };
    modules(path, text, files, &mut out.own);
    let Some(doc) = parse_assembly_in(path, text, scope).document else {
        return out;
    };
    let pinned = releases::pinned(&doc);
    for def in definitions(&doc) {
        let file = resolve_path(path, &def.file.0, files);
        out.own.add(file.clone(), files);
        let at = store_path(&file);
        if files.contains_key(&at) {
            out.own.files.insert(at);
        }
        if let (Some(store), Some((_, revisions))) =
            (releases::store(&file, files), pinned.get(&def.file.0))
        {
            for text in revisions.iter().filter_map(|r| store.text(r)) {
                out.released.push((file.clone(), def.kind, text.to_owned()));
            }
        }
        out.designs.push((file, def.kind));
    }
    out
}

/// What each design in the assembly `path` is built from, `path` itself among them.
fn assembly(path: &str, text: &str, files: &Files) -> BTreeMap<String, Reads> {
    let scope = module_scope(path, text, files);
    let mut out: BTreeMap<String, Reads> = BTreeMap::new();
    let mut inside: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut queue = vec![(path.to_owned(), text.to_owned())];
    while let Some((at, text)) = queue.pop() {
        if out.contains_key(&at) {
            continue;
        }
        let placed = placed(&at, &text, files, &scope);
        let mut own = placed.own;
        let mut held: BTreeSet<String> = BTreeSet::new();
        let mut designs = placed.designs;
        // A released revision's text is the store's; the files it reads are the workspace's.
        let mut released = placed.released;
        while let Some((file, kind, text)) = released.pop() {
            match kind {
                DefinitionKind::Assembly => {
                    let more = self::placed(&file, &text, files, &scope);
                    own.join(&more.own);
                    designs.extend(more.designs);
                    released.extend(more.released.into_iter().filter(|r| r.0 != file));
                }
                DefinitionKind::Part => own.join(&part(&file, &text, files)),
                _ => {}
            }
        }
        for (file, kind) in designs {
            held.insert(file.clone());
            let Some(text) = files.get(&file) else {
                continue;
            };
            match kind {
                DefinitionKind::Assembly => queue.push((file, text.clone())),
                DefinitionKind::Circuit => {
                    out.entry(file.clone())
                        .or_insert_with(|| board(&file, files));
                }
                _ => {
                    out.entry(file.clone())
                        .or_insert_with(|| part(&file, text, files));
                }
            }
        }
        inside.insert(at.clone(), held);
        out.insert(at, own);
    }
    // An assembly needs what everything in it needs, at any depth.
    for file in inside.keys() {
        let mut all = BTreeSet::new();
        let mut queue: Vec<&String> = inside[file].iter().collect();
        while let Some(next) = queue.pop() {
            if next != file && all.insert(next) {
                queue.extend(inside.get(next).into_iter().flatten());
            }
        }
        let mut reads = out[file].clone();
        for next in all {
            if let Some(more) = out.get(next) {
                reads.join(more);
            }
        }
        reads.files.remove(file);
        out.insert(file.clone(), reads);
    }
    out
}

/// The `reads` of the answer for `path`, or `None` when its files aren't all known.
pub fn json_of(path: &str, text: &str, files: &Files) -> Option<Value> {
    let mut by_file = None;
    let mut reads = if is_assembly(path) {
        let mut each = assembly(path, text, files);
        let top = each.remove(path)?;
        by_file = Some(each);
        top
    } else if path.ends_with(".drawing") {
        let mut out = Reads::default();
        for file in crate::drawing::dependency_files(path, text, files) {
            if let Some(text) = files.get(&file) {
                if is_assembly(&file) {
                    out.join(&assembly(&file, text, files)[&file]);
                } else if is_circuit(&file) {
                    out.join(&board(&file, files));
                } else if file.ends_with(".part") {
                    out.join(&part(&file, text, files));
                }
            }
            out.add(file, files);
        }
        modules(path, text, files, &mut out);
        out
    } else {
        let mut out = part(path, text, files);
        // The answer lists what the project's library offers.
        out.files.extend(super::library_files(path, files));
        out
    };
    if reads.calls {
        return None;
    }
    reads.files.remove(path);
    let (listed, missing): (Vec<&String>, Vec<&String>) =
        (reads.files.iter().collect(), reads.missing.iter().collect());
    let mut out = json!({ "files": listed, "missing": missing });
    if let Some(each) = by_file {
        let at = |list: &[&String], wanted: &BTreeSet<String>| -> Vec<usize> {
            wanted
                .iter()
                .filter_map(|f| list.binary_search(&f).ok())
                .collect()
        };
        out["byFile"] = each
            .iter()
            .filter(|(_, r)| !r.calls)
            .map(|(file, r)| {
                let lists =
                    json!({ "files": at(&listed, &r.files), "missing": at(&missing, &r.missing) });
                (file.clone(), lists)
            })
            .collect::<serde_json::Map<String, Value>>()
            .into();
    }
    Some(out)
}
