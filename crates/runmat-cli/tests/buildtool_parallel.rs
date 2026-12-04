//! `buildtool -parallel` (R2026a): tasks run on the workers of the current
//! parallel pool, each starting only after its dependencies finish.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use tempfile::TempDir;

fn run_script(root: &Path, source: &str) -> Output {
    let config = root.join("runmat.toml");
    fs::write(
        &config,
        "[runtime.accelerate]\nenabled = false\nprovider = \"inprocess\"\n",
    )
    .expect("write configuration");
    let script = root.join("client.m");
    fs::write(&script, source).expect("write client script");
    Command::new(env!("CARGO_BIN_EXE_runmat"))
        .current_dir(root)
        .args(["--color", "never", "--no-jit", "--offline", "run"])
        .arg(&script)
        .env("RUNMAT_CONFIG", &config)
        .env("RUNMAT_EXECUTION_STATE_DIR", root.join("execution-state"))
        .env("RUNMAT_PACKAGE_CACHE_DIR", root.join("package-cache"))
        .env("NO_GUI", "1")
        .output()
        .expect("runmat starts")
}

/// The R2026a "Run Tasks in Parallel" graph: t1 depends on t2, t3 and t5,
/// and t3 depends on t4. Each task records its wall-clock start and end in
/// seconds. The independent tasks t2, t4 and t5 meet: each marks that it has
/// started, then waits until all three have started before it ends. Overlap
/// is proven by that meeting, so a slow worker start on a loaded machine does
/// not decide the result; tasks run one after another never meet and record
/// `0` after the 60-second limit.
const GRAPH_BUILDFILE: &str = r#"function plan = buildfile
plan = buildplan(localfunctions);
plan("t1").Dependencies = ["t2" "t3" "t5"];
plan("t3").Dependencies = "t4";
plan.DefaultTasks = "t1";
end
function t1Task(context)
stamp(context, 0);
end
function t2Task(context)
stamp(context, true);
end
function t3Task(context)
stamp(context, false);
end
function t4Task(context)
stamp(context, true);
end
function t5Task(context)
stamp(context, true);
end
function stamp(context, meets)
name = char(context.Task.Name);
root = context.Plan.RootFolder;
started = now * 86400;
met = 1;
if meets
    fid = fopen(fullfile(root, [name '.started']), 'w');
    assert(fid >= 0);
    fclose(fid);
    peers = {fullfile(root, 't2.started'), fullfile(root, 't4.started'), fullfile(root, 't5.started')};
    met = 0;
    waited = tic;
    while toc(waited) < 60
        if all(cellfun(@isfile, peers))
            met = 1;
            break;
        end
        pause(0.05);
    end
end
finished = now * 86400;
fid = fopen(fullfile(root, [name '.time']), 'w');
assert(fid >= 0);
fprintf(fid, '%.6f %.6f %d', started, finished, met);
fclose(fid);
end
"#;

/// a fails at once; b takes one second; c depends on a and d on b.
const FAILURE_BUILDFILE: &str = r#"function plan = buildfile
plan = buildplan(localfunctions);
plan("c").Dependencies = "a";
plan("d").Dependencies = "b";
end
function aTask(~)
error('RunMat:BuildToolParallelFixture:Failure', 'task a failed');
end
function bTask(~)
pause(1);
touch('b.done');
end
function cTask(~)
touch('c.done');
end
function dTask(~)
touch('d.done');
end
function touch(name)
fid = fopen(name, 'w');
assert(fid >= 0);
fclose(fid);
end
"#;

fn times(folder: &Path, task: &str) -> (f64, f64) {
    let (start, end, _) = record(folder, task);
    (start, end)
}

/// A task's start, end and whether it met the other independent tasks.
fn record(folder: &Path, task: &str) -> (f64, f64, bool) {
    let text = fs::read_to_string(folder.join(format!("{task}.time")))
        .unwrap_or_else(|error| panic!("{task} did not run: {error}"));
    let mut parts = text
        .split_whitespace()
        .map(|part| part.parse::<f64>().unwrap());
    (
        parts.next().unwrap(),
        parts.next().unwrap(),
        parts.next().unwrap() == 1.0,
    )
}

/// t2, t4 and t5 were all running at one time: each saw the other two
/// start before it ended.
fn independent_tasks_met(folder: &Path) -> bool {
    ["t2", "t4", "t5"]
        .iter()
        .all(|task| record(folder, task).2)
}

fn project(root: &Path, name: &str, buildfile: &str) -> PathBuf {
    let folder = root.join(name);
    fs::create_dir_all(&folder).unwrap();
    fs::write(folder.join("buildfile.m"), buildfile).unwrap();
    folder
}

fn text(output: &Output) -> (String, String) {
    (
        String::from_utf8_lossy(&output.stdout).into_owned(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
    )
}

fn position(stdout: &str, line: &str) -> usize {
    stdout
        .find(line)
        .unwrap_or_else(|| panic!("missing {line:?} in {stdout}"))
}

#[test]
fn buildtool_parallel_runs_independent_tasks_concurrently_after_their_dependencies() {
    let workspace = TempDir::new().unwrap();
    let root = workspace.path();
    // Command syntax and the function form are the same command.
    for (name, command) in [
        ("command", "buildtool -parallel"),
        ("function", "buildtool(\"-parallel\")"),
    ] {
        let folder = project(root, name, GRAPH_BUILDFILE);
        let output = run_script(
            root,
            &format!(
                "pool = parpool(3);\ncd('{}');\n{command}\ndelete(pool);\nfprintf('BUILD_RETURNED\\n');\n",
                folder.display()
            ),
        );
        let (stdout, stderr) = text(&output);
        assert!(
            output.status.success() && stdout.contains("BUILD_RETURNED"),
            "{name}: stdout {stdout} stderr {stderr}"
        );
        assert!(!stderr.contains("ParallelUnavailable"), "{stderr}");
        // The three independent tasks overlap: each starts before any of
        // them ends.
        assert!(
            independent_tasks_met(&folder),
            "{name}: t2, t4 and t5 were not running at one time\n{stdout}"
        );
        let (t2, t4, t5) = (
            times(&folder, "t2"),
            times(&folder, "t4"),
            times(&folder, "t5"),
        );
        let latest_start = t2.0.max(t4.0).max(t5.0);
        let earliest_end = t2.1.min(t4.1).min(t5.1);
        assert!(
            latest_start < earliest_end,
            "{name}: t2 {t2:?} t4 {t4:?} t5 {t5:?} ran one after another"
        );
        // Each task starts only after its dependencies finish.
        let (t3, t1) = (times(&folder, "t3"), times(&folder, "t1"));
        assert!(t3.0 >= t4.1, "{name}: t3 {t3:?} started before t4 {t4:?}");
        for dependency in [t2, t3, t5] {
            assert!(
                t1.0 >= dependency.1,
                "{name}: t1 {t1:?} before {dependency:?}"
            );
        }
        for line in [
            "== Scheduled t2 (Worker ",
            "== Scheduled t4 (Worker ",
            "== Scheduled t5 (Worker ",
            "== Completed t4 (Worker ",
            "** Done t4",
            "** Done t1",
            "Build Successful:",
            "    5 Tasks: 0 Failed, 0 Skipped",
            "sec total build time",
        ] {
            position(&stdout, line);
        }
        assert!(position(&stdout, "** Done t4") < position(&stdout, "== Scheduled t3 ("));
        assert!(position(&stdout, "** Done t3") < position(&stdout, "== Scheduled t1 ("));
        assert!(!stdout.contains("** Starting"), "{stdout}");
    }
}

#[test]
fn buildtool_parallel_failures_stop_or_continue_the_build() {
    let workspace = TempDir::new().unwrap();
    let root = workspace.path();
    // Without -continueOnFailure no task starts after a failure: b, already
    // running, finishes; c (needs a) and d (after the failure) do not run.
    let folder = project(root, "stop", FAILURE_BUILDFILE);
    let output = run_script(
        root,
        &format!(
            "pool = parpool(2);\ncd('{}');\nbuildtool c d -parallel\n",
            folder.display()
        ),
    );
    let (stdout, stderr) = text(&output);
    assert!(!output.status.success(), "stdout {stdout} stderr {stderr}");
    assert!(
        stderr.contains("task a failed") || stdout.contains("task a failed"),
        "stdout {stdout} stderr {stderr}"
    );
    for line in [
        "** Failed a",
        "** Done b",
        "** Skipped c",
        "** Skipped d",
        "Build Failed:",
        "    4 Tasks: 1 Failed, 2 Skipped",
    ] {
        position(&stdout, line);
    }
    assert!(folder.join("b.done").exists());
    assert!(!folder.join("c.done").exists() && !folder.join("d.done").exists());

    // With -continueOnFailure every task whose dependencies succeeded runs;
    // the dependent of the failed task is skipped and the build still fails.
    let folder = project(root, "continue", FAILURE_BUILDFILE);
    let output = run_script(
        root,
        &format!(
            "pool = parpool(2);\ncd('{}');\nbuildtool(\"c\", \"d\", \"-parallel\", \"-continueOnFailure\")\n",
            folder.display()
        ),
    );
    let (stdout, stderr) = text(&output);
    assert!(!output.status.success(), "stdout {stdout} stderr {stderr}");
    for line in [
        "** Failed a",
        "** Done b",
        "** Skipped c",
        "** Done d",
        "Build Failed:",
        "    4 Tasks: 1 Failed, 1 Skipped",
    ] {
        position(&stdout, line);
    }
    assert!(folder.join("b.done").exists() && folder.join("d.done").exists());
    assert!(!folder.join("c.done").exists());
}

/// A task whose `Inputs` are another task's `Outputs` depends on it (R2026a
/// Plan.plot example), so `-parallel` starts `archive` only after `mex`
/// finishes, as the serial run order does.
#[test]
fn buildtool_parallel_orders_tasks_by_inferred_output_dependencies() {
    let workspace = TempDir::new().unwrap();
    let root = workspace.path();
    let folder = project(
        root,
        "inferred",
        r#"function plan = buildfile
plan = buildplan(localfunctions);
plan("mex").Outputs = "out/lib.txt";
plan("archive").Inputs = plan("mex").Outputs;
plan("archive").Outputs = "out/archive.txt";
plan.DefaultTasks = "archive";
end
function archiveTask(~)
assert(isfile("out/lib.txt"), "archive ran before mex");
copyfile("out/lib.txt", "out/archive.txt");
end
function mexTask(~)
pause(1);
if ~isfolder("out")
    mkdir("out");
end
fid = fopen("out/lib.txt", "w");
fprintf(fid, "lib");
fclose(fid);
end
"#,
    );
    let output = run_script(
        root,
        &format!(
            "pool = parpool(2);\ncd('{}');\nbuildtool -parallel\ndelete(pool);\nfprintf('BUILD_RETURNED\\n');\n",
            folder.display()
        ),
    );
    let (stdout, stderr) = text(&output);
    assert!(
        output.status.success() && stdout.contains("BUILD_RETURNED"),
        "stdout {stdout} stderr {stderr}"
    );
    assert!(folder.join("out").join("archive.txt").is_file(), "{stdout}");
    assert!(position(&stdout, "** Done mex") < position(&stdout, "== Scheduled archive ("));
    position(&stdout, "    2 Tasks: 0 Failed, 0 Skipped");
}

/// `runmat buildtool -parallel` (the documented spelling) and
/// `--parallel` run the same graph on the automatic parallel pool: t2, t4
/// and t5 overlap, and t1 starts after its dependencies end.
#[test]
fn buildtool_parallel_command_line_flag_runs_the_graph_in_parallel() {
    let workspace = TempDir::new().unwrap();
    let root = workspace.path();
    let config = root.join("runmat.toml");
    fs::write(
        &config,
        "[runtime.accelerate]\nenabled = false\nprovider = \"inprocess\"\n",
    )
    .unwrap();
    for (name, flag) in [("documented", "-parallel"), ("long", "--parallel")] {
        let folder = project(root, name, GRAPH_BUILDFILE);
        let output = Command::new(env!("CARGO_BIN_EXE_runmat"))
            .current_dir(&folder)
            .args([
                "--color",
                "never",
                "--no-jit",
                "--offline",
                "buildtool",
                flag,
            ])
            .env("RUNMAT_CONFIG", &config)
            .env("RUNMAT_EXECUTION_STATE_DIR", root.join("execution-state"))
            .env("RUNMAT_PACKAGE_CACHE_DIR", root.join("package-cache"))
            .env("NO_GUI", "1")
            .output()
            .expect("runmat starts");
        let (stdout, stderr) = text(&output);
        assert!(
            output.status.success(),
            "{flag}\nstdout:\n{stdout}\nstderr:\n{stderr}"
        );
        position(&stdout, "** Done t1");
        let (t1_start, _) = times(&folder, "t1");
        let ends = ["t2", "t3", "t5"].map(|task| times(&folder, task).1);
        assert!(
            ends.iter().all(|end| *end <= t1_start + 1e-3),
            "{flag}: t1 started before its dependencies ended\n{stdout}"
        );
        assert!(
            independent_tasks_met(&folder),
            "{flag}: t2, t4 and t5 were not running at one time\n{stdout}"
        );
        let independent = ["t2", "t4", "t5"].map(|task| times(&folder, task));
        let latest_start = independent.iter().map(|t| t.0).fold(f64::MIN, f64::max);
        let earliest_end = independent.iter().map(|t| t.1).fold(f64::MAX, f64::min);
        assert!(
            latest_start < earliest_end,
            "{flag}: independent tasks did not overlap {independent:?}\n{stdout}"
        );
    }
}
