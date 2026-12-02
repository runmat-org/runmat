//! Every design file in this repository is in its canonical form: `runmat fmt --check` would
//! pass. The examples repository is checked too when `RUNMAT_EXAMPLES_DIR` names its checkout.
//!
//! Formatting twice gives the same text, and a formatted file keeps every comment. A file
//! with errors (a test input that is wrong on purpose) is skipped. `RUNMAT_FMT_WRITE=1`
//! rewrites the files that aren't formatted instead of failing.

use runmat_design_tools::format::{format_design, FormatError};
use runmat_design_tools::workspace::{project_root, read_workspace, source_path};
use runmat_design_tools::Files;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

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
fn design_files_are_formatted() {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut roots = vec![std::fs::canonicalize(&repo).unwrap()];
    if let Ok(examples) = std::env::var("RUNMAT_EXAMPLES_DIR") {
        if let Ok(examples) = std::fs::canonicalize(examples) {
            roots.push(examples);
        }
    }
    // More corpus roots (the private repo's Desktop fixtures), separated by `:`.
    for extra in std::env::var("RUNMAT_FMT_ROOTS")
        .unwrap_or_default()
        .split(':')
    {
        if let Ok(extra) = std::fs::canonicalize(extra) {
            roots.push(extra);
        }
    }
    let write = std::env::var("RUNMAT_FMT_WRITE").is_ok_and(|v| v == "1");
    let mut workspaces: BTreeMap<PathBuf, Files> = BTreeMap::new();
    let (mut checked, mut skipped) = (0usize, Vec::new());
    let mut unformatted = Vec::new();
    let mut problems = Vec::new();
    for root in &roots {
        let mut files = Vec::new();
        design_files(root, &mut files);
        // Each corpus root is one workspace, so a design imports from folders above its own.
        let mut whole = Files::new();
        for file in &files {
            whole.insert(source_path(file), std::fs::read_to_string(file).unwrap());
        }
        for file in files {
            let base = project_root(&file);
            let workspace = workspaces.entry(base.clone()).or_insert_with(|| {
                let mut files = read_workspace(&base);
                files.extend(whole.clone());
                files
            });
            let path = source_path(&file);
            let text = std::fs::read_to_string(&file).unwrap();
            match format_design(&path, &text, workspace) {
                Ok(once) => {
                    checked += 1;
                    match format_design(&path, &once, workspace) {
                        Ok(twice) if twice == once => {}
                        Ok(_) => {
                            problems.push(format!("{}: formatting twice differs", file.display()))
                        }
                        Err(e) => {
                            problems.push(format!("{}: the formatted text {e}", file.display()))
                        }
                    }
                    if once != text {
                        if write {
                            std::fs::write(&file, &once).unwrap();
                            workspace.insert(path, once);
                        }
                        unformatted.push(file.display().to_string());
                    }
                }
                Err(FormatError::Errors(errors)) => skipped.push(format!(
                    "{}: {}",
                    file.display(),
                    errors.first().map_or("", String::as_str)
                )),
                Err(e) => problems.push(format!("{}: {e}", file.display())),
            }
        }
    }
    for file in &skipped {
        eprintln!("skipped (errors): {file}");
    }
    eprintln!(
        "{checked} design files formatted-checked; {} with errors skipped; {} not formatted{}",
        skipped.len(),
        unformatted.len(),
        if write { " (rewritten)" } else { "" }
    );
    assert!(problems.is_empty(), "{}", problems.join("\n"));
    assert!(
        write || unformatted.is_empty(),
        "not formatted (run `runmat fmt` or RUNMAT_FMT_WRITE=1):\n{}",
        unformatted.join("\n")
    );
}
