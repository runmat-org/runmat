use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("test-command")
}

fn run(arguments: &[&str], report_dir: &Path) -> Output {
    let workspace = tempfile::tempdir().expect("temporary test workspace");
    copy_tree(&fixture(), workspace.path());
    let cache = workspace.path().join(".runmat-package-cache");
    Command::new(env!("CARGO_BIN_EXE_runmat"))
        .current_dir(workspace.path())
        .env("RUNMAT_PACKAGE_CACHE_DIR", cache)
        .args([
            "--color",
            "never",
            "--no-jit",
            "--plot-mode",
            "headless",
            "test",
        ])
        .args(arguments)
        .arg("--report-dir")
        .arg(report_dir)
        .output()
        .expect("runmat test command")
}

fn copy_tree(source: &Path, destination: &Path) {
    std::fs::create_dir_all(destination).expect("create fixture directory");
    for entry in std::fs::read_dir(source).expect("read fixture directory") {
        let entry = entry.expect("fixture entry");
        let target = destination.join(entry.file_name());
        if entry.file_type().expect("fixture metadata").is_dir() {
            copy_tree(&entry.path(), &target);
        } else {
            std::fs::copy(entry.path(), target).expect("copy fixture file");
        }
    }
}

#[test]
fn buildtool_lists_and_runs_the_nearest_selected_buildfile() {
    let workspace = tempfile::tempdir().unwrap();
    let project = workspace.path().join("project");
    let nested = project.join("nested");
    std::fs::create_dir_all(&nested).unwrap();
    std::fs::write(
        workspace.path().join("buildfile.m"),
        "error('wrong BuildFile');",
    )
    .unwrap();
    std::fs::write(
        project.join("buildfile.m"),
        r#"
function plan = buildfile()
plan = buildplan(localfunctions);
plan.DefaultTasks = "make";
plan("make").Dependencies = "prepare";
end
function prepareTask(context)
assert(strcmp(context.Task.Name,'prepare'));
fid = fopen('marker.txt','a');
assert(fid >= 0);
fprintf(fid,'prepare ');
fclose(fid);
end
function makeTask(context)
% Produce the fixture marker.
assert(strcmp(context.Task.Name,'make'));
assert(strcmp(fileread('marker.txt'),'prepare '));
fid = fopen('marker.txt','a');
assert(fid >= 0);
fprintf(fid,'make');
fclose(fid);
end
function failTask(context)
assert(strcmp(context.Task.Name,'fail'));
error('RunMat:BuildToolFixture:Failure','fixture task failure');
end
"#,
    )
    .unwrap();
    let run = |arguments: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_runmat"))
            .current_dir(&nested)
            .env(
                "RUNMAT_PACKAGE_CACHE_DIR",
                workspace.path().join("package-cache"),
            )
            .args(["--color", "never", "--no-jit", "buildtool"])
            .args(arguments)
            .output()
            .unwrap()
    };
    let marker = project.join("marker.txt");
    let help = run(&["--help"]);
    assert!(help.status.success(), "{help:#?}");
    assert!(String::from_utf8_lossy(&help.stdout).contains("--build-file"));
    let list = run(&["--tasks"]);
    assert!(list.status.success(), "{list:#?}");
    let listing = String::from_utf8_lossy(&list.stdout);
    assert!(
        listing.contains("make - Produce the fixture marker."),
        "{listing}"
    );
    assert!(!marker.exists(), "listing must not execute actions");

    let defaults = run(&[]);
    assert!(defaults.status.success(), "{defaults:#?}");
    assert_eq!(std::fs::read_to_string(&marker).unwrap(), "prepare make");
    assert!(!nested.join("marker.txt").exists());

    std::fs::remove_file(&marker).unwrap();
    let named = run(&["--build-file", "..", "make", "prepare", "make"]);
    assert!(named.status.success(), "{named:#?}");
    assert_eq!(std::fs::read_to_string(&marker).unwrap(), "prepare make");
    std::fs::remove_file(&marker).unwrap();
    let failed = run(&["--build-file", "../buildfile.m", "fail", "make"]);
    assert_eq!(failed.status.code(), Some(1), "{failed:#?}");
    assert!(
        String::from_utf8_lossy(&failed.stderr).contains("fixture task failure"),
        "{failed:#?}"
    );
    assert!(!marker.exists(), "a task after the failure must not run");
    let unknown = run(&["make", "absent"]);
    assert_eq!(unknown.status.code(), Some(1), "{unknown:#?}");
    assert!(
        String::from_utf8_lossy(&unknown.stderr).contains("absent"),
        "{unknown:#?}"
    );
    assert!(
        !marker.exists(),
        "all task names must be validated before execution"
    );
}

#[test]
fn list_uses_static_discovery_without_starting_workers() {
    let temporary = tempfile::tempdir().unwrap();
    let output = run(&["--list", "--name", "testPasses"], temporary.path());
    assert!(output.status.success(), "{output:#?}");
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("testPasses"), "{stdout}");
    assert!(!stdout.contains("testFails"), "{stdout}");
}

#[test]
fn process_worker_returns_stable_success_and_failure_exits() {
    let passing_reports = tempfile::tempdir().unwrap();
    let passing = run(
        &[
            "--name",
            "testPasses",
            "--report",
            "json",
            "--report",
            "json",
            "--report",
            "junit",
        ],
        passing_reports.path(),
    );
    assert!(passing.status.success(), "{passing:#?}");
    let json_path = passing_reports.path().join("test-results.json");
    let json: serde_json::Value =
        serde_json::from_slice(&std::fs::read(json_path).unwrap()).unwrap();
    assert_eq!(
        json["result"]["tests"][0]["report_identity"]["display_name"],
        "arithmeticTest/testPasses"
    );
    let junit_path = passing_reports.path().join("test-results.xml");
    let junit = std::fs::read_to_string(junit_path).unwrap();
    assert!(junit.contains("classname=\"arithmeticTest\""), "{junit}");
    assert!(junit.contains("name=\"testPasses\""), "{junit}");

    let failing_reports = tempfile::tempdir().unwrap();
    let failing = run(&["--name", "testFails"], failing_reports.path());
    assert_eq!(failing.status.code(), Some(1), "{failing:#?}");
    assert!(
        String::from_utf8_lossy(&failing.stdout).contains("Failed"),
        "{failing:#?}"
    );
}

#[test]
fn explicit_native_session_and_none_modes_execute_without_claiming_process_isolation() {
    for isolation in ["session", "none"] {
        let reports = tempfile::tempdir().unwrap();
        let output = run(
            &[
                "--name",
                "testPasses",
                "--isolation",
                isolation,
                "--report",
                "json",
            ],
            reports.path(),
        );
        assert!(output.status.success(), "{isolation}: {output:#?}");
        assert!(
            reports.path().join("test-results.json").is_file(),
            "{isolation}: {output:#?}"
        );
    }
}

#[test]
fn process_workers_merge_backend_coverage_and_emit_all_formats() {
    let reports = tempfile::tempdir().unwrap();
    let output = run(
        &[
            "--name",
            "testPasses",
            "--coverage-format",
            "json",
            "--coverage-format",
            "lcov",
            "--coverage-format",
            "cobertura",
            "--coverage-format",
            "html",
        ],
        reports.path(),
    );
    assert!(output.status.success(), "{output:#?}");
    for name in [
        "coverage.json",
        "coverage.lcov",
        "coverage.xml",
        "coverage.html",
    ] {
        assert!(reports.path().join(name).is_file(), "{name}: {output:#?}");
    }
    let path = reports.path().join("coverage.json");
    let coverage: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    assert!(
        coverage["sites"]
            .as_array()
            .is_some_and(|sites| !sites.is_empty()),
        "{coverage:#?}"
    );
}

#[test]
fn empty_selection_is_a_configuration_exit() {
    let temporary = tempfile::tempdir().unwrap();
    let output = run(&["--name", "does-not-exist"], temporary.path());
    assert_eq!(output.status.code(), Some(2), "{output:#?}");
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("no tests matched"),
        "{output:#?}"
    );
}

#[test]
fn timeout_is_a_test_failure_and_does_not_strand_the_worker() {
    let temporary = tempfile::tempdir().unwrap();
    let output = run(
        &["--name", "testHangs", "--timeout-ms", "25"],
        temporary.path(),
    );
    assert_eq!(output.status.code(), Some(1), "{output:#?}");
    assert!(
        String::from_utf8_lossy(&output.stdout).contains("TimedOut"),
        "{output:#?}"
    );
}

#[test]
fn hard_timeout_recovers_capacity_for_the_next_fixture_group_test() {
    let temporary = tempfile::tempdir().unwrap();
    let output = run(
        // The timeout covers lazy source preparation and test-body execution after each worker
        // starts. Leave enough headroom for a loaded CI host to prepare the trivial passing case;
        // the other case loops forever, so this still exercises forced process recovery.
        &["--name", "testRecovery", "--timeout-ms", "5000"],
        temporary.path(),
    );
    assert_eq!(output.status.code(), Some(1), "{output:#?}");
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("TimedOut"), "{output:#?}");
    assert!(stdout.contains("Passed"), "{output:#?}");
    assert!(stdout.contains("2 tests"), "{output:#?}");
}
