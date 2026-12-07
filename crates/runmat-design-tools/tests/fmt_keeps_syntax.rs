//! `runmat fmt` changes layout only. A formatted file has the source's syntax tree (apart from
//! whitespace, comments' placement and `,`/`;` separators), keeps every import, alias and
//! field as written, and formats to itself.
//!
//! The rack project in `fixtures/fmt_rack` (its files carry a `.txt` suffix, so the repository's
//! own formatting check skips them) is the one that showed the bug: formatting `rack.assembly`,
//! which imports `l_bracket` from the folder `../bracket`, added
//! `import { l_bracket as l_bracket_2 } from "../bracket/l_bracket.part"` and renamed every use,
//! and the parts' outputs came back with their fields in another order.
//!
//! The corpus test reads every design file of this repository and, when `RUNMAT_EXAMPLES_DIR`
//! names its checkout, of the examples repository.

use runmat_design_tools::format::{format_design, same_syntax, FormatError};
use runmat_design_tools::workspace::{project_root, read_workspace, source_path};
use runmat_design_tools::Files;
use runmat_language::Dialect;
use std::path::{Path, PathBuf};

const RACK: &[(&str, &str)] = &[
    (
        "runmat.toml",
        include_str!("fixtures/fmt_rack/runmat.toml.txt"),
    ),
    (
        "materials.module",
        include_str!("fixtures/fmt_rack/materials.module.txt"),
    ),
    (
        "bracket/l_bracket.part",
        include_str!("fixtures/fmt_rack/bracket/l_bracket.part.txt"),
    ),
    (
        "bracket/l_bracket.drawing",
        include_str!("fixtures/fmt_rack/bracket/l_bracket.drawing.txt"),
    ),
    (
        "rack/rack.assembly",
        include_str!("fixtures/fmt_rack/rack/rack.assembly.txt"),
    ),
    (
        "rack/post.part",
        include_str!("fixtures/fmt_rack/rack/post.part.txt"),
    ),
    (
        "rack/shelf.part",
        include_str!("fixtures/fmt_rack/rack/shelf.part.txt"),
    ),
    (
        "rack/equipment.part",
        include_str!("fixtures/fmt_rack/rack/equipment.part.txt"),
    ),
];

fn rack() -> Files {
    let mut files = Files::new();
    for (path, text) in RACK {
        files.insert(format!("/w/{path}"), text.to_string());
    }
    files
}

/// Formats `path` in `files`, checks the result keeps the syntax tree and formats to itself,
/// and returns it.
fn format_checked(path: &str, files: &Files) -> String {
    let text = &files[path];
    let dialect = Dialect::for_path(path).unwrap();
    let once = format_design(path, text, files).unwrap_or_else(|e| panic!("{path}: {e}"));
    assert!(same_syntax(dialect, text, &once), "{path} changed:\n{once}");
    let twice = format_design(path, &once, files).unwrap_or_else(|e| panic!("{path}: {e}"));
    assert_eq!(twice, once, "{path}: formatting twice differs");
    once
}

#[test]
fn formatting_the_rack_keeps_its_imports_aliases_and_fields() {
    let files = rack();
    let assembly = format_checked("/w/rack/rack.assembly", &files);
    assert!(
        assembly.contains("import { l_bracket } from \"../bracket\"\n"),
        "{assembly}"
    );
    assert!(!assembly.contains("l_bracket_2"), "{assembly}");
    assert_eq!(assembly.matches("import {").count(), 4, "{assembly}");
    assert_eq!(assembly.matches(": l_bracket = {").count(), 4, "{assembly}");
    assert!(
        assembly.contains("inputs = { width = 300 mm, height = 220 mm }"),
        "{assembly}"
    );

    let part = format_checked("/w/bracket/l_bracket.part", &files);
    let fields = [
        "body = feature.base.body",
        "material = aluminum_6061",
        "part_number = \"BR-6061-60\"",
    ];
    let at: Vec<usize> = fields
        .iter()
        .map(|f| part.find(f).unwrap_or_else(|| panic!("{f}:\n{part}")))
        .collect();
    assert!(
        at.windows(2).all(|w| w[0] < w[1]),
        "fields reordered:\n{part}"
    );

    let drawing = format_checked("/w/bracket/l_bracket.drawing", &files);
    assert!(drawing.contains("rev = \"A\""), "{drawing}");
    assert!(drawing.contains("by = \"RunMat\""), "{drawing}");

    for path in [
        "/w/rack/post.part",
        "/w/rack/shelf.part",
        "/w/rack/equipment.part",
        "/w/materials.module",
    ] {
        format_checked(path, &files);
    }
}

#[test]
fn formatting_keeps_a_field_the_model_does_not_know() {
    let mut files = rack();
    let path = "/w/rack/post.part";
    let text = files[path].replace(
        "part_number = \"RP-40-900\"",
        "part_number = \"RP-40-900\"\n        finish = \"powder coat\"\n        vendor_code = 4471",
    );
    assert_ne!(&text, &files[path]);
    files.insert(path.to_string(), text);
    match format_design(path, &files[path], &files) {
        Ok(_) => {
            let once = format_checked(path, &files);
            assert!(once.contains("finish = \"powder coat\""), "{once}");
            assert!(once.contains("vendor_code = 4471"), "{once}");
        }
        // A checker that refuses the field leaves the file as it is, which keeps it too.
        Err(FormatError::Errors(_)) => {}
        Err(e) => panic!("{e}"),
    }
}

const EXTENSIONS: &[&str] = &[
    ".part",
    ".assembly",
    ".drawing",
    ".circuit",
    ".module",
    ".circuit.layout",
];

fn design_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    entries.sort();
    for path in entries {
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        if name.starts_with('.') || name == "target" || name == "node_modules" {
            continue;
        }
        if path.is_dir() {
            design_files(&path, out);
        } else if EXTENSIONS.iter().any(|x| name.ends_with(x)) {
            out.push(path);
        }
    }
}

#[test]
fn every_design_file_formats_to_the_same_syntax_tree() {
    let repo = std::fs::canonicalize(Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")).unwrap();
    let mut roots = vec![repo];
    if let Some(examples) = std::env::var("RUNMAT_EXAMPLES_DIR")
        .ok()
        .and_then(|d| std::fs::canonicalize(d).ok())
    {
        roots.push(examples);
    }
    let (mut checked, mut problems) = (0usize, Vec::new());
    for root in &roots {
        let mut files = Vec::new();
        design_files(root, &mut files);
        let mut whole = Files::new();
        for file in &files {
            whole.insert(source_path(file), std::fs::read_to_string(file).unwrap());
        }
        let mut workspaces: std::collections::BTreeMap<PathBuf, Files> = Default::default();
        for file in files {
            let base = project_root(&file);
            let workspace = workspaces.entry(base.clone()).or_insert_with(|| {
                let mut files = read_workspace(&base);
                files.extend(whole.clone());
                files
            });
            let path = source_path(&file);
            let text = workspace[&path].clone();
            let dialect = Dialect::for_path(&path).unwrap();
            let once = match format_design(&path, &text, workspace) {
                Ok(once) => once,
                Err(FormatError::Errors(_)) => continue,
                Err(e) => {
                    problems.push(format!("{}: {e}", file.display()));
                    continue;
                }
            };
            checked += 1;
            if !same_syntax(dialect, &text, &once) {
                problems.push(format!(
                    "{}: formatting changed the syntax tree",
                    file.display()
                ));
            }
            match format_design(&path, &once, workspace) {
                Ok(twice) if twice == once => {}
                Ok(_) => problems.push(format!("{}: formatting twice differs", file.display())),
                Err(e) => problems.push(format!("{}: the formatted text {e}", file.display())),
            }
        }
    }
    eprintln!("{checked} design files checked");
    assert!(checked > 0);
    assert!(problems.is_empty(), "{}", problems.join("\n"));
}
