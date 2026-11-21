//! The 0.7.4 syntax conversion keeps every design's meaning: each design file in the corpus
//! parses to the same model after `scripts/design/convert-074.mjs` rewrote it.
//!
//! `syntax_074/equivalence.tsv` holds one line per file: its path under its corpus root and a
//! digest of its model, recorded with the 0.7.2 parser before the conversion. The model is
//! the front end's own: the CAD document JSON and its `use` lines for `.part`, `.assembly` and
//! `.drawing`; the circuit design and the board for `.circuit` and `.circuit.layout`. Source
//! offsets, the checkout's location and the removed version header are left out, since the
//! conversion moves text, and
//! words the language renamed read as their new spelling (`at_least_one` is `one_or_more`).
//!
//! The corpus is this repository, plus the examples repository when `RUNMAT_EXAMPLES_DIR`
//! names its checkout. `RUNMAT_074_RECORD=1` rewrites the manifest instead of checking it.

use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

const MANIFEST: &str = "tests/syntax_074/equivalence.tsv";

const EXTENSIONS: &[&str] = &[
    ".part",
    ".assembly",
    ".drawing",
    ".circuit",
    ".circuit.layout",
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
                    if rest.trim_end_matches(',').chars().all(|c| c.is_ascii_digit()) {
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

/// The model text of one design source, by its extension.
fn model_text(path: &str, source: &str) -> String {
    use runmat_cad::syntax;
    let errors = |diagnostics: usize| format!("errors {diagnostics}\n");
    if path.ends_with(".circuit.layout") {
        let parsed = runmat_circuit::syntax::board::parse_board(path, source);
        return errors(parsed.diagnostics.len()) + &scrub(format!("{:#?}", parsed.board));
    }
    if path.ends_with(".circuit") {
        let parsed = runmat_circuit::syntax::parse_circuit(path, source);
        return errors(parsed.diagnostics.len()) + &scrub(format!("{:#?}", parsed.design));
    }
    let cad = |document: serde_json::Value, uses: String, diagnostics: usize| {
        errors(diagnostics)
            + &serde_json::to_string_pretty(&without_header(document))
                .unwrap()
                .replace("\"at_least_one\"", "\"one_or_more\"")
            + "\n"
            + &scrub(uses)
    };
    if path.ends_with(".part") {
        let parsed = syntax::parse_part(path, source);
        return cad(
            serde_json::to_value(&parsed.document).unwrap(),
            format!("{:#?}", parsed.uses),
            parsed.diagnostics.len(),
        );
    }
    if path.ends_with(".assembly") {
        let parsed = syntax::parse_assembly(path, source);
        return cad(
            serde_json::to_value(&parsed.document).unwrap(),
            format!("{:#?}", parsed.uses),
            parsed.diagnostics.len(),
        );
    }
    let parsed = syntax::parse_drawing(path, source);
    cad(
        serde_json::to_value(&parsed.document).unwrap(),
        format!("{:#?}", parsed.uses),
        parsed.diagnostics.len(),
    )
}

/// Each design file: its manifest key, its path and its corpus root as text (models hold
/// absolute paths, and the root is written `<root>` so the checkout's location never counts).
fn corpus() -> Vec<(String, PathBuf, String)> {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut roots = vec![("runmat".to_string(), repo)];
    if let Ok(examples) = std::env::var("RUNMAT_EXAMPLES_DIR") {
        roots.push(("examples".to_string(), PathBuf::from(examples)));
    }
    let mut files = Vec::new();
    for (label, root) in roots {
        let mut found = Vec::new();
        design_files(&root, &mut found);
        for path in found {
            let relative = path
                .strip_prefix(&root)
                .unwrap()
                .to_string_lossy()
                .replace('\\', "/");
            files.push((
                format!("{label}/{relative}"),
                path,
                root.to_string_lossy().to_string(),
            ));
        }
    }
    files
}

fn digest(text: &str) -> String {
    hex::encode(Sha256::digest(text.as_bytes()))
}

#[test]
fn every_converted_design_parses_to_the_model_it_had_before() {
    let manifest_path = Path::new(env!("CARGO_MANIFEST_DIR")).join(MANIFEST);
    let mut digests = BTreeMap::new();
    let dump = std::env::var("RUNMAT_074_DUMP").ok();
    for (key, path, root) in corpus() {
        let source = std::fs::read_to_string(&path).unwrap();
        let text = model_text(&path.to_string_lossy(), &source).replace(&root, "<root>");
        if let Some(dir) = &dump {
            let out = Path::new(dir).join(&key);
            std::fs::create_dir_all(out.parent().unwrap()).unwrap();
            std::fs::write(out, &text).unwrap();
        }
        digests.insert(key, digest(&text));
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
