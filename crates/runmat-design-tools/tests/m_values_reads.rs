//! A host that keeps a design value's result computes it again when a file it came from changes.
//! The session says which files those are, however the function reads them.
#![cfg(feature = "m-values")]

use runmat_design_tools::inspect::m_values::SessionRunner;
use runmat_filesystem::{NativeFsProvider, ProjectReads};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// A project's folder, removed when the test ends.
struct Project(PathBuf);

impl Drop for Project {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn project(name: &str) -> Project {
    let folder = format!("runmat-value-reads-{}-{name}", std::process::id());
    let root = std::env::temp_dir().canonicalize().unwrap().join(folder);
    std::fs::create_dir_all(root.join("data")).unwrap();
    std::fs::write(root.join("data/lift.csv"), "3,4\n").unwrap();
    std::fs::write(root.join("data/notes.txt"), "unrelated").unwrap();
    Project(root)
}

/// The result of `body` as the function `value`, and the files it depends on.
fn value(root: &Path, body: &str) -> (Result<Vec<f64>, String>, Vec<String>) {
    let text = format!("function v = value()\n{body}\nend\n");
    let path = root.join("value.m");
    std::fs::write(&path, &text).unwrap();
    let reads = ProjectReads::default();
    let result = SessionRunner::for_project(Arc::new(NativeFsProvider), root.to_path_buf())
        .noting_reads(reads.clone())
        .call_until(
            &[(path.to_string_lossy().into_owned(), text)],
            "value",
            &[],
            &|| false,
        );
    (result.map_err(|error| error.message), reads.paths())
}

#[test]
fn every_way_to_read_a_file_reports_it() {
    let Project(root) = &project("ways");
    for body in [
        "v = sum(readmatrix('data/lift.csv'));",
        "v = numel(fileread('data/lift.csv'));",
        "v = numel(readlines('data/lift.csv'));",
        "c = readcell('data/lift.csv'); v = c{1};",
        "v = sum(csvread('data/lift.csv'));",
        "v = sum(importdata('data/lift.csv'));",
        "f = fopen('data/lift.csv'); l = fgetl(f); fclose(f); v = numel(l);",
        "v = exist('data/lift.csv', 'file');",
    ] {
        let (result, reads) = value(root, body);
        assert!(result.is_ok(), "{body}: {result:?}");
        assert!(
            reads.contains(&"/data/lift.csv".to_owned()),
            "{body}: {reads:?}"
        );
        assert!(
            !reads.contains(&"/data/notes.txt".to_owned()),
            "{body}: {reads:?}"
        );
    }
}

#[test]
fn a_missing_file_and_a_listed_folder_are_reported_and_a_calculation_reports_no_data() {
    let Project(root) = &project("missing");
    let (result, reads) = value(root, "v = sum(readmatrix('data/drag.csv'));");
    assert!(result.unwrap_err().contains("drag.csv"));
    assert!(reads.contains(&"/data/drag.csv".to_owned()), "{reads:?}");
    let (result, reads) = value(root, "v = numel(dir('data/*.csv'));");
    assert_eq!(result, Ok(vec![1.0]));
    assert!(reads.contains(&"/data/".to_owned()), "{reads:?}");
    let (result, reads) = value(root, "v = 2 * cos(0);");
    assert_eq!(result, Ok(vec![2.0]));
    assert!(
        !reads.iter().any(|path| path.starts_with("/data")),
        "{reads:?}"
    );
    println!("a calculation looked for {reads:?}");
}
