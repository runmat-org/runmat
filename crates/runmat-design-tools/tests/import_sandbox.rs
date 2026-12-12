//! The design tools as a server runs them: a part's `import(source = …)` reads only the files the
//! host passed with the call. A part that names a file outside them (an absolute path, or a
//! `../` path that leaves the project, a device such as `/dev/zero`) fails with an error that
//! names the source, and the server's own disk is never read; a STEP file among the files still
//! imports.
#![cfg(feature = "occt")]

use runmat_design_tools::{call, Files};
use serde_json::{json, Value};

const BRACKET_STEP: &str = include_str!("../../../docs/simulation/examples/geometry/bracket.step");

/// A STEP file on the host's disk, outside the files any call passes; removed on drop.
struct OutsideFile {
    dir: std::path::PathBuf,
    absolute: String,
}

impl OutsideFile {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "runmat-design-import-{name}-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("secret.step");
        std::fs::write(&file, BRACKET_STEP).unwrap();
        let absolute = std::fs::canonicalize(file)
            .unwrap()
            .to_string_lossy()
            .into_owned();
        Self { dir, absolute }
    }

    /// The file named from `/p/parts/` by `../` steps up to the root.
    fn traversal(&self) -> String {
        format!("../../../../../../../..{}", self.absolute)
    }
}

impl Drop for OutsideFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn part(source: &str) -> String {
    format!(
        "part imported {{\n    feature step = import(source = \"{source}\", digest = sha256_test)\n}}\n"
    )
}

/// The files a server gathers for `/p/parts/imported.part`: the part and the project's STEP file.
fn files(source: &str) -> Files {
    [
        ("/p/parts/imported.part".to_owned(), part(source)),
        (
            "/p/geometry/bracket.step".to_owned(),
            BRACKET_STEP.to_owned(),
        ),
    ]
    .into()
}

fn check(source: &str) -> Value {
    call(
        "design.check",
        json!({ "path": "/p/parts/imported.part" }),
        &files(source),
    )
    .expect("the check answers")
}

#[test]
fn an_import_outside_the_passed_files_is_refused_and_reads_no_disk() {
    let outside = OutsideFile::new("check");
    for source in [
        outside.absolute.clone(),
        outside.traversal(),
        "/dev/zero".to_owned(),
        "../../../../../../../../dev/zero".to_owned(),
    ] {
        let report = check(&source);
        assert_eq!(report["ok"], false, "{source}: {report:#}");
        let text = report.to_string();
        assert!(
            text.contains("isn't among the files passed"),
            "{source}: {report:#}"
        );
    }
}

#[test]
fn an_import_among_the_passed_files_still_imports() {
    let report = check("../geometry/bracket.step");
    assert_eq!(report["ok"], true, "{report:#}");
    assert!(!report.to_string().contains("cannot read"), "{report:#}");
}

/// Hosts also call `check` and `overview` directly, outside [`call`] (the server's write checks
/// and the agent's overview): they read only the files passed too.
#[test]
fn the_tools_hosts_call_directly_read_only_the_passed_files() {
    runmat_design_tools::kernel::install();
    let outside = OutsideFile::new("direct");
    let files = files(&outside.absolute);
    let checked = runmat_design_tools::check::check(
        &runmat_design_tools::check::CheckInput {
            path: "/p/parts/imported.part".into(),
        },
        &files,
    )
    .unwrap();
    assert!(!checked.ok);
    assert!(
        serde_json::to_string(&checked)
            .unwrap()
            .contains("isn't among the files passed"),
        "{checked:#?}"
    );
    let overview: runmat_design_tools::overview::OverviewInput =
        serde_json::from_value(json!({ "path": "/p/parts/imported.part" })).unwrap();
    let overview = runmat_design_tools::overview::overview(&overview, &files).unwrap();
    let text = serde_json::to_string(&overview).unwrap();
    assert!(!text.contains("\"ok\":true"), "{text}");
}
