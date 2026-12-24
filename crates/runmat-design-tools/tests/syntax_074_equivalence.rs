//! The 0.7.4 syntax conversion keeps every design's meaning: each design file in the corpus
//! resolves to the same model after `scripts/design/convert.mjs` rewrote it.
//!
//! `syntax_074/equivalence.tsv` holds one line per file: its path under its corpus root and a
//! digest of its resolved model, recorded with the 0.7.2 parser before the conversion. Each
//! corpus root is one workspace: a CAD file is parsed in the folder scope of every design file
//! under it, so the designs it names are bound to their files, and its model text ends with the
//! designs, folders and libraries it names, each resolved to its file. A circuit or board ends
//! with the files its `use` lines (or imports) resolve to. Local names, source offsets, the
//! checkout's location and the removed version header are left out, since the conversion moves
//! text and imports name designs by path, and words the language renamed read as their new
//! spelling (`at_least_one` is `one_or_more`). An import from the project's `materials.module`
//! is left out: those materials were names the removed material table read.
//!
//! One density changes with that move, on purpose. `examples/fea/battery-cold-plate`'s
//! `materials.module` already declared `aluminum_3003` at 2730 kg/m^3, the density of 3003
//! alloy; the removed table read 2700 kg/m^3, a generic aluminum value, for
//! `m01_cold_plate.part`. The part now uses the module's 2730 kg/m^3, so its mass rises by
//! 1.1%. The density is not part of the model text, so its digest is unchanged.
//!
//! Eight digests were recorded again with rule `material_table`, each for a material the 0.7.2
//! file wrote in a form 0.7.4 has no reading for. The densities are unchanged (2700 kg/m^3).
//!
//! - Six files imported `aluminum` from `./materials`, a source that does not exist, so their
//!   0.7.2 text listed `unresolved aluminum`. The rule moves that import to the project's
//!   `materials.module`, which declares `aluminum`, and the line goes:
//!   `runmat-cad/tests/corpus/documents/{block,bracket,rich}.part`,
//!   `runmat-cad/tests/fixtures/{drawing,hand-built}/bracket.part` and
//!   `runmat-geometry/wasm-host/tests/fixtures/drawings/bracket.part`.
//! - Two files wrote the material as a label, `material = "Aluminum 6061"` in
//!   `runmat-cad/tests/fixtures/notes/l_bracket.part` and `"Aluminum 6061-T6"` in
//!   `runmat-cad/tests/fixtures/showcase/angle_bracket.part`. The rule writes the name
//!   (`material.aluminum_6061`, `material.aluminum_6061_t6`) and declares it with the label as
//!   its `///` comment.
//!
//! The board layouts' digests were recorded again when the board model gained flex construction.
//! Their model texts differ only in the new fields, each at its default, in the property ranges
//! of the named materials, and in a dielectric's `core` flag, which reads as its `role`.
//!
//! Footprint texts read in the board exchange spelling (`${REFERENCE}`), which 0.7.2 files held
//! and rule `placeholders` writes as `{reference}`.
//!
//! The corpus is this repository, plus the examples repository when `RUNMAT_EXAMPLES_DIR`
//! names its checkout. `RUNMAT_074_RECORD=1` rewrites the manifest instead of checking it, and
//! `RUNMAT_074_DUMP=<dir>` writes each model text under `<dir>`.

use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

const MANIFEST: &str = "tests/syntax_074/equivalence.tsv";

/// A footprint text's placeholders as 0.7.2 wrote them: rule `placeholders` writes
/// `"${REFERENCE}"` as `"{reference}"`, the one placeholder syntax, so the model text reads
/// the new spelling in the old one.
fn exchange_placeholders(line: &str) -> String {
    let trimmed = line.trim_start();
    match trimmed
        .strip_prefix("text: \"")
        .and_then(|rest| rest.strip_suffix("\","))
    {
        Some(text) if text.contains('{') => format!(
            "{}text: \"{}\",",
            &line[..line.len() - trimmed.len()],
            runmat_language::template::to_exchange(text)
        ),
        _ => line.to_owned(),
    }
}

const EXTENSIONS: &[&str] = &[
    ".part",
    ".assembly",
    ".drawing",
    ".circuit",
    ".circuit.layout",
    ".module",
];

fn design_files(root: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(root) else {
        return;
    };
    let mut entries: Vec<_> = entries.flatten().map(|entry| entry.path()).collect();
    entries.sort();
    for path in entries {
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default();
        if path.is_dir() {
            if ["target", "node_modules", ".git"].contains(&name) {
                continue;
            }
            design_files(&path, out);
        } else if EXTENSIONS.iter().any(|ext| name.ends_with(ext)) {
            out.push(path);
        }
    }
}

/// Pretty `Debug` text with source offsets blanked.
fn scrub(debug: String) -> String {
    let mut previous = String::new();
    debug
        .lines()
        .map(|line| {
            let trimmed = line.trim_start();
            // A source order's offset (after its `file_rank`) is a source offset too.
            let after_rank = previous.trim_start().starts_with("file_rank: ");
            previous = line.to_string();
            if after_rank {
                if let Some(rest) = trimmed.strip_prefix("offset: ") {
                    if rest
                        .trim_end_matches(',')
                        .chars()
                        .all(|c| c.is_ascii_digit())
                    {
                        return format!("{}offset: _,", &line[..line.len() - trimmed.len()]);
                    }
                }
            }
            for key in ["start: ", "end: ", "head_end: "] {
                if let Some(rest) = trimmed.strip_prefix(key) {
                    if rest
                        .trim_end_matches(',')
                        .chars()
                        .all(|c| c.is_ascii_digit())
                    {
                        return format!("{}{key}_,", &line[..line.len() - trimmed.len()]);
                    }
                }
            }
            line.to_string()
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn without_header(mut value: serde_json::Value) -> serde_json::Value {
    if let Some(object) = value.as_object_mut() {
        object.remove("header");
    }
    value
}

/// One corpus root's files by workspace path (relative to the root): the design files, `.m`
/// files and `runmat.toml` files, and the CAD folder scope over them.
struct Workspace {
    files: BTreeMap<String, String>,
    scope: runmat_cad::modules::ModuleScope,
}

fn workspace(root: &Path) -> Workspace {
    fn walk(root: &Path, at: &Path, out: &mut BTreeMap<String, String>) {
        let Ok(entries) = std::fs::read_dir(at) else {
            return;
        };
        for path in entries.flatten().map(|entry| entry.path()) {
            let name = path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or_default();
            if path.is_dir() {
                if !["target", "node_modules", ".git"].contains(&name) {
                    walk(root, &path, out);
                }
                continue;
            }
            let wanted = name == "runmat.toml"
                || name.ends_with(".m")
                || EXTENSIONS.iter().any(|ext| name.ends_with(ext));
            if !wanted {
                continue;
            }
            let text = if name.ends_with(".m") {
                String::new()
            } else {
                std::fs::read_to_string(&path).unwrap_or_default()
            };
            let key = path
                .strip_prefix(root)
                .unwrap()
                .to_string_lossy()
                .replace('\\', "/");
            out.insert(key, text);
        }
    }
    let mut files = BTreeMap::new();
    walk(root, root, &mut files);
    let scope = runmat_cad::modules::ModuleScope::from_files(
        files.iter().map(|(p, t)| (p.as_str(), t.as_str())),
    );
    Workspace { files, scope }
}

/// The designs, folders and libraries a CAD file names, each resolved to its file: its
/// file-level imports and every design its model names. Local names are left out (the bound
/// model holds the files they resolve to), and so are `.m` functions.
fn cad_names(
    grammar: &runmat_language::document::DocumentGrammar,
    path: &str,
    source: &str,
    uses: &[runmat_cad::scope::UseDecl],
    ws: &Workspace,
) -> String {
    use runmat_cad::modules::{self, folder_of};
    let mut out = std::collections::BTreeSet::new();
    let pin = |revision: &Option<String>| {
        revision
            .as_ref()
            .map(|r| format!(" @ {r}"))
            .unwrap_or_default()
    };
    let target = |kind: &str, name: &str, from: Option<&str>| {
        // An import names a design without its kind; the declaration gives it.
        let kind = match kind {
            "" => ["part", "assembly", "drawing", "circuit", "material"]
                .into_iter()
                .find(|kind| ws.scope.locate(path, kind, name, from).is_ok())
                .unwrap_or_default()
                .to_string(),
            kind => kind.to_string(),
        };
        match ws.scope.locate(path, &kind, name, from) {
            Ok(file) => format!("{kind} {name} in {file}"),
            Err(_) => format!("unresolved {name}"),
        }
    };
    for u in uses {
        // The project's `materials.module` holds the materials the 0.7.2 material table named
        // (rule `material_table`); importing them names what the table did.
        if u.from.ends_with("materials.module") {
            continue;
        }
        match &u.symbol {
            Some((kind, name)) => {
                out.insert(target(kind, name, Some(&u.from)) + &pin(&u.revision));
            }
            None => {
                let folder = ws
                    .scope
                    .module_folder(folder_of(path), &u.from)
                    .unwrap_or_else(|_| format!("unresolved {}", u.from));
                out.insert(format!("folder {folder}{}", pin(&u.revision)));
            }
        }
    }
    // The model before binding: an empty scope leaves every symbol as written.
    let unbound = runmat_cad::syntax::grammar_parse_in::<serde_json::Value>(
        grammar,
        path,
        source,
        &modules::ModuleScope::default(),
    );
    for r in modules::references(&unbound.syntax.json) {
        out.insert(target(&r.kind, &r.name, r.from.as_deref()));
    }
    out.into_iter().collect::<Vec<_>>().join("\n")
}

/// The files a circuit or board names through its `use` lines or imports, resolved. An import
/// names no kind, so each name reads with the kind its file declares it as, and a library
/// entry reads as the library file it comes from, as a `use "<library>.circuit"` line did.
fn circuit_names(
    path: &str,
    uses: &[(Option<(String, String)>, String)],
    ws: &Workspace,
) -> String {
    use runmat_cad::modules::{folder_of, normalize};
    let mut out = std::collections::BTreeSet::new();
    for (symbol, from) in uses {
        let file_path = from.ends_with(".circuit");
        let joined = || normalize(&format!("{}/{from}", folder_of(path)));
        match symbol {
            Some((kind, name)) => {
                let found = if file_path {
                    Ok(joined())
                } else {
                    runmat_circuit::runtime::modules::locate(path, kind, name, from, &ws.files)
                };
                let Ok(file) = found else {
                    let e = found.unwrap_err();
                    out.insert(format!("{kind} {name} in unresolved ({e})"));
                    continue;
                };
                let declared = ws
                    .files
                    .get(&file)
                    .and_then(|text| runmat_circuit::syntax::parse_circuit(&file, text).design)
                    .and_then(|d| runmat_circuit::runtime::modules::declared_kind(&d, name));
                match (kind.as_str(), declared) {
                    ("", Some("library")) | ("library", _) => {
                        out.insert(format!("library {file}"));
                    }
                    ("", Some(declared)) => {
                        out.insert(format!("{declared} {name} in {file}"));
                    }
                    (kind, _) => {
                        out.insert(format!("{kind} {name} in {file}"));
                    }
                }
            }
            None if file_path => {
                out.insert(format!("library {}", joined()));
            }
            None => {
                out.insert(format!("folder {from}"));
            }
        }
    }
    out.into_iter().collect::<Vec<_>>().join("\n")
}

/// A design reference that did not resolve keeps its symbol; its `from` is left out, since the
/// conversion writes it as a file where it can.
fn unresolved_without_from(value: &mut serde_json::Value, key: &str) {
    match value {
        serde_json::Value::Object(object) => {
            let symbolic = !object.contains_key("file")
                && (matches!(key, "definition" | "family" | "model")
                    || object.get("frame").and_then(|f| f.as_str()) == Some("interface"));
            if symbolic {
                object.remove("from");
            }
            for (k, v) in object.iter_mut() {
                unresolved_without_from(v, k);
            }
        }
        serde_json::Value::Array(items) => {
            for item in items {
                unresolved_without_from(item, key);
            }
        }
        _ => {}
    }
}

/// The model text of one design source (`path` is its workspace path), by its extension.
fn model_text(path: &str, source: &str, ws: &Workspace) -> String {
    use runmat_cad::syntax::{self, grammar_parse_in};
    let errors = |diagnostics: usize| format!("errors {diagnostics}\n");
    if path.ends_with(".circuit.layout") {
        let parsed = runmat_circuit::syntax::board::parse_board(path, source);
        let uses: Vec<_> = parsed
            .uses
            .iter()
            .map(|u| (u.symbol.clone(), u.from.clone()))
            .collect();
        let board = format!("{:#?}", parsed.board)
            .lines()
            .map(exchange_placeholders)
            .collect::<Vec<_>>()
            .join("\n");
        return errors(parsed.diagnostics.len())
            + &scrub(board)
            + "\n"
            + &circuit_names(path, &uses, ws);
    }
    if path.ends_with(".circuit") || path.ends_with(".module") {
        let parsed = runmat_circuit::syntax::parse_circuit(path, source);
        let mut design = parsed.design;
        let uses: Vec<_> = design
            .as_mut()
            .map(|d| std::mem::take(&mut d.uses))
            .unwrap_or_default()
            .into_iter()
            .map(|u| (u.symbol, u.from))
            .collect();
        // A module's `private` entries are new in 0.7.4: a design without any reads as before.
        // How the file was written (`written`: field order, written defaults) is not meaning.
        let mut skipping: Option<usize> = None;
        let design = format!("{design:#?}")
            .lines()
            .filter(|line| {
                let indent = line.len() - line.trim_start().len();
                if let Some(at) = skipping {
                    if indent == at && line.trim() == "}," {
                        skipping = None;
                    }
                    return false;
                }
                if line.trim() == "written: Written {" {
                    skipping = Some(indent);
                    return false;
                }
                line.trim() != "private: {},"
            })
            .map(exchange_placeholders)
            .collect::<Vec<_>>()
            .join("\n");
        return errors(parsed.diagnostics.len())
            + &scrub(design)
            + "\n"
            + &circuit_names(path, &uses, ws);
    }
    let grammar = if path.ends_with(".part") {
        &syntax::PART
    } else if path.ends_with(".assembly") {
        &syntax::ASSEMBLY
    } else {
        &syntax::DRAWING
    };
    let parsed = grammar_parse_in::<serde_json::Value>(grammar, path, source, &ws.scope);
    // The lowered model through the typed model, as a run reads it. A symbol that does not
    // resolve stays as written, so the rest of the model still counts.
    // A file with a syntax error is not bound by the parse; bind it here so the designs it
    // names compare by file all the same (binding is idempotent).
    let mut json = parsed.syntax.json.clone();
    runmat_cad::modules::bind(&mut json, path, &ws.scope);
    let mut raw = without_header(json.decode().unwrap_or_default());
    unresolved_without_from(&mut raw, "");
    let typed = if path.ends_with(".part") {
        serde_json::from_value::<runmat_cad::model::PartDocument>(raw.clone())
            .and_then(serde_json::to_value)
    } else if path.ends_with(".assembly") {
        serde_json::from_value::<runmat_cad::assembly::model::AssemblyDocument>(raw.clone())
            .and_then(serde_json::to_value)
    } else {
        serde_json::from_value::<runmat_cad::drawing::DrawingDocument>(raw.clone())
            .and_then(serde_json::to_value)
    };
    let model = match typed {
        Ok(model) => model,
        Err(error) => serde_json::json!({ "untyped": raw, "error": error.to_string() }),
    };
    errors(parsed.diagnostics.len())
        + &serde_json::to_string_pretty(&without_header(model))
            .unwrap()
            .replace("\"at_least_one\"", "\"one_or_more\"")
        + "\n"
        + &cad_names(grammar, path, source, &parsed.uses, ws)
}

/// Each corpus root: its label and folder.
fn roots() -> Vec<(String, PathBuf)> {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut roots = vec![("runmat".to_string(), repo.canonicalize().unwrap())];
    if let Ok(examples) = std::env::var("RUNMAT_EXAMPLES_DIR") {
        roots.push(("examples".to_string(), PathBuf::from(examples)));
    }
    roots
}

fn digest(text: &str) -> String {
    hex::encode(Sha256::digest(text.as_bytes()))
}

#[test]
fn every_converted_design_parses_to_the_model_it_had_before() {
    let manifest_path = Path::new(env!("CARGO_MANIFEST_DIR")).join(MANIFEST);
    let mut digests = BTreeMap::new();
    let dump = std::env::var("RUNMAT_074_DUMP").ok();
    for (label, root) in roots() {
        let ws = workspace(&root);
        let mut found = Vec::new();
        design_files(&root, &mut found);
        let root_text = root.to_string_lossy().to_string();
        for path in found {
            let relative = path
                .strip_prefix(&root)
                .unwrap()
                .to_string_lossy()
                .replace('\\', "/");
            let key = format!("{label}/{relative}");
            let source = std::fs::read_to_string(&path).unwrap();
            let text = model_text(&relative, &source, &ws).replace(&root_text, "<root>");
            if let Some(dir) = &dump {
                let out = Path::new(dir).join(&key);
                std::fs::create_dir_all(out.parent().unwrap()).unwrap();
                std::fs::write(out, &text).unwrap();
            }
            digests.insert(key, digest(&text));
        }
    }
    if std::env::var("RUNMAT_074_RECORD").as_deref() == Ok("1") {
        let text: String = digests
            .iter()
            .map(|(key, digest)| format!("{key}\t{digest}\n"))
            .collect();
        std::fs::create_dir_all(manifest_path.parent().unwrap()).unwrap();
        std::fs::write(&manifest_path, text).unwrap();
        return;
    }
    let recorded = std::fs::read_to_string(&manifest_path).unwrap();
    let has_examples = digests.keys().any(|key| key.starts_with("examples/"));
    let mut differ = Vec::new();
    let mut missing = Vec::new();
    for line in recorded.lines() {
        let (key, expected) = line.split_once('\t').unwrap();
        if key.starts_with("examples/") && !has_examples {
            continue;
        }
        match digests.get(key) {
            Some(actual) if actual == expected => {}
            Some(_) => differ.push(key.to_string()),
            None => missing.push(key.to_string()),
        }
    }
    assert!(
        differ.is_empty() && missing.is_empty(),
        "{} design(s) changed meaning: {differ:#?}\n{} recorded design(s) are missing: {missing:#?}",
        differ.len(),
        missing.len()
    );
}
