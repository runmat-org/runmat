//! How a `.circuit` or `.circuit.layout` names the circuits it imports: by name, from a file
//! or a folder, as parts and assemblies name designs (0.7.4 language §3.3).
//!
//! - `import { esc } from "./esc.circuit"`: the circuit, sheet, interface or net class `esc`
//!   declared by that file;
//! - `import { "LDO-3V3", sot23 } from "lib/regulators.module"`: library entries a module
//!   declares;
//! - `import { power } from "./power"`: the one declared by a `.circuit` file in that folder;
//! - `import { buck as reg } from "./power/power.circuit"`: one sheet, under a local name.
//!
//! An import names no kind: each name keeps the kind it is declared with.

use super::{resolve_path, Files, CIRCUIT_SUFFIX, MODULE_SUFFIX};
use crate::syntax::parse_circuit;
use runmat_language::semantic::workspace_path::{ancestors, folder_of, package_path};

fn join(folder: &str, rel: &str) -> String {
    match folder {
        "" => resolve_path("x", rel),
        "/" => resolve_path("/x", rel),
        f => resolve_path(&format!("{f}/x"), rel),
    }
}

/// Whether `from` names a folder by path rather than an alias or package.
fn is_path(from: &str) -> bool {
    from.starts_with('.') || from.starts_with('/') || from.contains('/')
}

/// Whether `from` names one file rather than a folder.
pub fn is_file_form(from: &str) -> bool {
    let lower = from.to_ascii_lowercase();
    [
        CIRCUIT_SUFFIX,
        MODULE_SUFFIX,
        ".circuit.layout",
        ".part",
        ".assembly",
        ".drawing",
    ]
    .iter()
    .any(|ext| lower.ends_with(ext))
}

/// The folders, nearest first, where `from` (as written in the file `doc`) looks: the file's
/// own folder for `""`, the folder a path names, or each `+pkg` folder from `doc`'s folder up.
pub fn folders(doc: &str, from: &str) -> Vec<String> {
    let here = folder_of(doc);
    if from.is_empty() {
        return vec![here.to_owned()];
    }
    if is_path(from) {
        let target = if from.starts_with('/') {
            resolve_path("/x", from)
        } else {
            join(here, from)
        };
        return vec![target];
    }
    let package = package_path(from);
    ancestors(here)
        .into_iter()
        .map(|at| {
            if at.is_empty() {
                package.clone()
            } else {
                join(&at, &package)
            }
        })
        .collect()
}

/// Whether `path` is a `.circuit` or `.module` file, the two an import reads circuit names from.
fn is_import_file(path: &str) -> bool {
    let lower = path.to_ascii_lowercase();
    lower.ends_with(CIRCUIT_SUFFIX) || lower.ends_with(MODULE_SUFFIX)
}

/// The folder listings (`<folder>/`) a host reads so the imports of `doc` can resolve; for an
/// import from a file (`import { io } from "./io.circuit"`), the file itself.
pub fn folder_dependencies(doc: &str, from: &str) -> Vec<String> {
    if is_import_file(from) {
        return vec![resolve_path(doc, from)];
    }
    folders(doc, from)
        .into_iter()
        .map(|f| if f.ends_with('/') { f } else { format!("{f}/") })
        .collect()
}

/// Whether the circuit file `text` declares `circuit name`: a line-start scan, so a large
/// circuit isn't parsed on every compile of its layout.
fn declares_circuit(text: &str, name: &str) -> bool {
    text.lines().any(|line| {
        line.trim_start()
            .strip_prefix("circuit")
            .and_then(|rest| rest.strip_prefix(char::is_whitespace))
            .map(str::trim_start)
            .and_then(|rest| rest.strip_prefix(name))
            .is_some_and(|rest| {
                rest.is_empty() || rest.starts_with(|c: char| c.is_whitespace() || c == '{')
            })
    })
}

/// Whether the circuit file `path` declares the `kind name` an import asks for; with no kind,
/// whether it declares `name` as anything an import can name ([`declared_kind`]).
fn declares(path: &str, text: &str, kind: &str, name: &str) -> bool {
    if kind == "circuit" {
        return declares_circuit(text, name);
    }
    let Some(design) = parse_circuit(path, text).design else {
        return false;
    };
    match kind {
        "" => declared_kind(&design, name).is_some(),
        kind => declared_kind(&design, name) == Some(kind),
    }
}

/// The kind `design` declares `name` as: `circuit`, `sheet`, `interface` or `net_class`, or
/// `library` for an entry (part, footprint or symbol) of a module.
pub fn declared_kind(design: &crate::ir::Design, name: &str) -> Option<&'static str> {
    if design.library {
        let entry = design.parts.contains_key(name)
            || design.footprints.contains_key(name)
            || design.symbols.contains_key(name);
        return entry.then_some("library");
    }
    if design.name == name {
        Some("circuit")
    } else if design.sheets.contains_key(name) {
        Some("sheet")
    } else if design.interfaces.contains_key(name) {
        Some("interface")
    } else if design.net_classes.contains_key(name) {
        Some("net_class")
    } else {
        None
    }
}

/// The `.circuit` or `.module` file that declares `kind name`, seen from `doc` through `from` (`""` for the
/// file's own folder), among `files`.
pub fn locate(
    doc: &str,
    kind: &str,
    name: &str,
    from: &str,
    files: &Files,
) -> Result<String, String> {
    let what = if kind.is_empty() {
        format!("`{name}`")
    } else {
        format!("`{kind} {name}`")
    };
    if is_file_form(from) {
        if !is_import_file(from) {
            return Err(format!(
                "\"{from}\" is not a `.circuit` or `.module` file; a circuit imports circuits, sheets, interfaces and net classes from `.circuit` files, and library entries from `.module` files"
            ));
        }
        let path = resolve_path(doc, from);
        let Some(text) = files.get(&path) else {
            return Err(format!("\"{from}\" can't be read: no file {path}"));
        };
        if declares(&path, text, kind, name) {
            return Ok(path);
        }
        return Err(format!("\"{from}\" declares no {what}"));
    }
    for folder in folders(doc, from) {
        let found: Vec<&String> = files
            .iter()
            .filter(|(p, _)| p.as_str() != doc)
            .filter(|(p, _)| is_import_file(p) && folder_of(p) == folder)
            .filter(|(p, t)| declares(p, t, kind, name))
            .map(|(p, _)| p)
            .collect();
        match found.as_slice() {
            [one] => return Ok((*one).clone()),
            [a, b, ..] => {
                return Err(format!(
                    "{what} is declared twice in one folder: {a} and {b}"
                ))
            }
            [] => {}
        }
    }
    let place = if from.is_empty() {
        "this folder".to_owned()
    } else {
        format!("`{from}`")
    };
    Err(format!("no {what} in {place}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn files(entries: &[(&str, &str)]) -> Files {
        entries
            .iter()
            .map(|(p, t)| (p.to_string(), t.to_string()))
            .collect()
    }

    #[test]
    fn a_circuit_is_found_by_its_declaration_in_the_named_folder() {
        let f = files(&[
            (
                "/p/esc/power_stage.circuit",
                "// circuit esc is the other file\ncircuit esc_power {\n}\n",
            ),
            ("/p/esc/main.circuit", "circuit esc {\n}\n"),
            ("/p/+parts/filter.circuit", "circuit rc_filter {\n}\n"),
        ]);
        assert_eq!(
            locate("/p/esc/esc.circuit.layout", "circuit", "esc", "", &f),
            Ok("/p/esc/main.circuit".into())
        );
        assert_eq!(
            locate("/p/top.circuit", "circuit", "esc", "./esc", &f),
            Ok("/p/esc/main.circuit".into())
        );
        // A package is searched for from the file's folder up.
        assert_eq!(
            locate("/p/esc/main.circuit", "circuit", "rc_filter", "parts", &f),
            Ok("/p/+parts/filter.circuit".into())
        );
        assert_eq!(
            locate("/p/top.circuit", "circuit", "esc", "", &f),
            Err("no `circuit esc` in this folder".into())
        );
        assert_eq!(
            folder_dependencies("/p/esc/main.circuit", "parts"),
            ["/p/esc/+parts/", "/p/+parts/", "/+parts/"]
        );
        // A file path names the file; an import names no kind.
        assert_eq!(
            locate(
                "/p/a.circuit.layout",
                "circuit",
                "esc",
                "./esc/main.circuit",
                &f
            ),
            Ok("/p/esc/main.circuit".into())
        );
        assert_eq!(
            locate("/p/a.circuit.layout", "", "esc", "./esc/main.circuit", &f),
            Ok("/p/esc/main.circuit".into())
        );
        assert_eq!(
            locate("/p/a.circuit", "", "esc", "./esc", &f),
            Ok("/p/esc/main.circuit".into())
        );
        assert!(locate("/p/a.circuit", "", "nope", "./esc/main.circuit", &f)
            .unwrap_err()
            .contains("declares no `nope`"));
    }

    #[test]
    fn a_library_use_depends_on_its_file() {
        // The browser server marks an import of a library file "not loaded yet" while this path
        // is pending.
        assert_eq!(
            folder_dependencies("/p/electrical/fc/fc.circuit", "../library/parts.circuit"),
            ["/p/electrical/library/parts.circuit"]
        );
    }
}
