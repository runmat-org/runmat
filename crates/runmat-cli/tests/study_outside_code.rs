//! Load signals that Python or a MEX file computes, on the command line: refused before any
//! geometry is prepared unless the person allows the project, and equal to a plain signal's
//! when they do.
#![cfg(all(feature = "occt-native", unix))]

use runmat_runtime::analysis::storage::{AnalysisArtifactStore, FilesystemAnalysisArtifactStore};
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::time::{Duration, Instant};

#[path = "support/fea_admission.rs"]
mod fea_admission;
#[path = "support/local_offline.rs"]
mod local_offline;
#[path = "support/terminal.rs"]
mod terminal;

const OPTION: &str = "--allow-programs";
const SETTING: &str = "Allow running Python and external programs";
const CONTINUE: &str = "Allow Python and external programs for this project to continue.";

/// Heats a unit box, insulated all around, from the temperature its signal starts at. The
/// temperature stays where the signal puts it.
const STUDY: &str = include_str!("fixtures/oven.fea");

const PLAIN: &str = "412.5";
const PYTHON: &str = "double(py.oven.level())";
const MEX: &str = "times_two(206.25)";

struct Project(tempfile::TempDir);

impl Project {
    /// A study whose signal is `level` at every time.
    fn new(level: &str) -> Self {
        let project = Self(tempfile::tempdir().unwrap());
        std::fs::create_dir_all(project.loads()).unwrap();
        project.write(
            "runmat.toml",
            "[package]\nname = \"oven\"\n[sources]\nroots = [\"loads\"]\n",
        );
        project.write("loads/oven.fea", STUDY);
        project.write(
            "loads/materials.module",
            include_str!("fixtures/materials.module"),
        );
        project.write(
            "loads/startTemperature.m",
            &format!(
                "function y = startTemperature(t)\narguments\n    t (:,1) double\nend\ny = t * 0 + {level};\nend\n"
            ),
        );
        project
    }

    fn python(body: &str) -> Self {
        let project = Self::new(PYTHON);
        project.write("loads/oven.py", &format!("def level():\n{body}\n"));
        project
    }

    fn mex() -> Self {
        let project = Self::new(MEX);
        project.write(
            "loads/times_two.c",
            "#include \"mex.h\"\n\
             void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[]) {\n\
             plhs[0] = mxCreateDoubleScalar(2.0 * mxGetScalar(prhs[0]));\n}\n",
        );
        let built = project
            .command(&["mex", "times_two.c"])
            .current_dir(project.loads())
            .output()
            .unwrap();
        assert!(built.status.success(), "{}", text(&built));
        project
    }

    fn write(&self, name: &str, text: &str) {
        std::fs::write(self.folder().join(name), text).unwrap();
    }

    fn folder(&self) -> PathBuf {
        self.0.path().canonicalize().unwrap()
    }

    fn loads(&self) -> PathBuf {
        self.folder().join("loads")
    }

    fn command(&self, args: &[&str]) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_runmat"));
        local_offline::configure(&mut command, &self.folder());
        command
            .current_dir(self.folder())
            .args(args)
            .stdin(Stdio::null())
            .env_remove("RUNMAT_CONFIG")
            .env("RUNMAT_PACKAGE_CACHE_DIR", self.folder().join("packages"))
            .env("RUNMAT_EXECUTION_STATE_DIR", self.state());
        command
    }

    /// Where a run keeps its workers' files, meshes included.
    fn state(&self) -> PathBuf {
        self.folder().join("state")
    }

    fn run(&self, options: &[&str]) -> Output {
        let mut command = self.command(&["run", "loads/oven.fea", "--json"]);
        command.args(options);
        let _admission = fea_admission::AdmissionServer::for_command(&mut command, &self.folder());
        command.output().unwrap()
    }

    fn allowed(&self) -> Output {
        self.run(&[OPTION, self.folder().to_str().unwrap()])
    }
}

fn text(output: &Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

/// The study's temperatures at every node and time, read from its saved results.
fn temperatures(project: &Project, output: &Output) -> Vec<f64> {
    assert!(output.status.success(), "{}", text(output));
    assert!(project.state().join("sessions/whole-studies").exists());
    let shown = String::from_utf8_lossy(&output.stdout);
    // The geometry engine may print a line before the summary.
    let summary = shown.find("\n{").map_or(0, |at| at + 1);
    let summary: serde_json::Value = serde_json::from_str(&shown[summary..]).unwrap();
    let store = FilesystemAnalysisArtifactStore::new(project.folder().join(".artifacts"));
    let saved = store
        .load_run(summary["step_run_ids"][0].as_str().unwrap())
        .unwrap()
        .unwrap();
    let fields = saved.thermal_results.unwrap().temperature_snapshots;
    let values = fields
        .iter()
        .flat_map(|field| field.as_host_f64().unwrap().to_vec())
        .collect::<Vec<_>>();
    assert!(!values.is_empty());
    values
}

/// A run keeps its workers' files here from the moment it starts to prepare the geometry.
fn starts_no_work(project: &Project) {
    assert!(!project.state().join("sessions/whole-studies").exists());
}

#[test]
fn a_python_signal_gives_the_same_study_as_a_plain_one() {
    let plain = Project::new(PLAIN);
    let expected = temperatures(&plain, &plain.run(&[]));
    assert!(expected.iter().all(|kelvin| (kelvin - 412.5).abs() < 1e-6));
    let python = Project::python("    return 412.5");
    assert_eq!(temperatures(&python, &python.allowed()), expected);
}

#[test]
fn a_mex_signal_gives_the_same_study_as_a_plain_one() {
    let plain = Project::new(PLAIN);
    let expected = temperatures(&plain, &plain.run(&[]));
    let mex = Project::mex();
    assert_eq!(temperatures(&mex, &mex.allowed()), expected);
}

#[test]
fn a_study_that_is_not_allowed_stops_before_meshing() {
    for (project, uses, line) in [
        (Project::python("    return 412.5"), "Python", 5),
        (Project::mex(), "a compiled MEX file", 5),
    ] {
        let refused = project.run(&[]);
        let shown = text(&refused);
        assert!(!refused.status.success(), "{shown}");
        for part in [
            &format!("startTemperature.m:{line}: the load signal 'start' uses {uses}."),
            SETTING,
            CONTINUE,
            &format!("{OPTION} {}", project.folder().display()),
        ] {
            assert!(shown.contains(part), "{part}: {shown}");
        }
        starts_no_work(&project);
        // Another project's permission doesn't cover this one.
        let other = tempfile::tempdir().unwrap();
        let refused = project.run(&[OPTION, other.path().to_str().unwrap()]);
        assert!(!refused.status.success(), "{}", text(&refused));
        starts_no_work(&project);
    }
}

/// The study in a terminal, whose question gets `answers`. It ends by itself within a minute.
fn at_the_question(options: &[&str], answers: &[(&str, f64)]) -> (Project, String) {
    let project = Project::python("    return 412.5");
    let mut study = project.command(&["run", "loads/oven.fea"]);
    study.args(options);
    let _admission = fea_admission::AdmissionServer::for_command(&mut study, &project.folder());
    let ended = terminal::run(&study, answers, 60);
    let shown = text(&ended);
    assert!(!ended.status.success(), "{shown}");
    assert_eq!(shown.matches("[y/N]").count(), 1, "{shown}");
    assert!(!shown.contains("went on past"), "{shown}");
    (project, shown)
}

#[test]
fn ctrl_c_at_the_question_ends_the_study() {
    let (project, shown) = at_the_question(&[], &[(terminal::CTRL_C, 1.0)]);
    assert!(
        shown.contains("the run was cancelled; no result was saved"),
        "{shown}"
    );
    starts_no_work(&project);
}

#[test]
fn the_time_limit_ends_the_study_while_its_question_is_open() {
    let (project, shown) = at_the_question(&["--time-limit", "20s"], &[]);
    assert!(shown.contains("`--time-limit`"), "{shown}");
    starts_no_work(&project);
}

#[test]
fn a_study_without_such_signals_raises_no_question() {
    let plain = Project::new(PLAIN);
    let output = plain.run(&[]);
    let shown = text(&output);
    assert!(output.status.success(), "{shown}");
    assert!(
        !shown.contains(SETTING) && !shown.contains(OPTION),
        "{shown}"
    );
}

/// The same start temperature through other `.m` code of the project, one way at a time.
#[test]
fn a_signal_that_calls_other_m_code_raises_no_question() {
    let gives = |name: &str| format!("function y = {name}()\ny = 412.5;\nend\n");
    let class = "classdef Heater\nproperties\nlevel = 412.5;\nend\nmethods\n\
                 function y = warmth(self)\ny = self.level;\nend\nend\n\
                 methods (Static)\nfunction y = usual()\ny = 412.5;\nend\nend\nend\n";
    for (level, file, code) in [
        ("held()", "private/held.m", gives("held")),
        ("beside()", "beside.m", gives("beside")),
        ("ovens.level()", "+ovens/level.m", gives("level")),
        ("warmth(Heater())", "Heater.m", class.to_owned()),
        ("Heater.usual()", "Heater.m", class.to_owned()),
        ("sum(arrayfun(@(x) x * 137.5, [1 2]))", "", String::new()),
        ("feval('beside')", "beside.m", gives("beside")),
        (
            "0; names = {'beside'}; y = y + feval(names{1})",
            "beside.m",
            gives("beside"),
        ),
        ("feval(@beside)", "beside.m", gives("beside")),
        ("feval('max', [400 412.5])", "", String::new()),
        ("feval(@max, [400 412.5])", "", String::new()),
        // A function in the signal's own file.
        ("own()", "startTemperature.m", String::new()),
    ] {
        let project = Project::new(level);
        let path = project.loads().join(file);
        if level == "own()" {
            let signal = std::fs::read_to_string(&path).unwrap();
            std::fs::write(&path, signal + &gives("own")).unwrap();
        } else if !file.is_empty() {
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(&path, code).unwrap();
        }
        let output = project.run(&[]);
        let shown = text(&output);
        assert!(output.status.success(), "{level}: {shown}");
        assert!(
            !shown.contains(SETTING) && !shown.contains(OPTION),
            "{level}: {shown}"
        );
        for kelvin in temperatures(&project, &output) {
            assert!((kelvin - 412.5).abs() < 1e-6, "{level}: {kelvin}");
        }
    }
}

#[test]
fn a_signal_whose_helper_uses_python_needs_permission() {
    let project = Project::new("held()");
    project.write("loads/oven.py", "def level():\n    return 412.5\n");
    std::fs::create_dir_all(project.loads().join("private")).unwrap();
    project.write(
        "loads/private/held.m",
        "function y = held()\ny = double(py.oven.level());\nend\n",
    );
    let refused = project.run(&[]);
    let shown = text(&refused);
    assert!(!refused.status.success(), "{shown}");
    for part in ["held.m:2: the load signal 'start' uses Python.", SETTING] {
        assert!(shown.contains(part), "{part}: {shown}");
    }
    starts_no_work(&project);
}

/// `feval` calls the function a text names. The check reads a name that is in the code.
/// A name from a list is known when the signal runs: its session refuses the call then,
/// and the person reads what to do as before a run.
#[test]
fn a_mex_file_called_by_name_needs_permission() {
    for (code, line) in [
        ("y = t * 0 + feval('times_two', 206.25);", ":5"),
        (
            "names = {'times_two'};\ny = t * 0 + feval(names{1}, 206.25);",
            "",
        ),
    ] {
        let project = Project::mex();
        project.write(
            "loads/startTemperature.m",
            &format!(
                "function y = startTemperature(t)\narguments\n    t (:,1) double\nend\n{code}\nend\n"
            ),
        );
        let refused = project.run(&[]);
        let shown = text(&refused);
        assert!(!refused.status.success(), "{code}: {shown}");
        for part in [
            &format!("startTemperature.m{line}: the load signal 'start' uses a compiled MEX file."),
            SETTING,
            CONTINUE,
            &format!("{OPTION} {}", project.folder().display()),
        ] {
            assert!(shown.contains(part), "{code}: {part}: {shown}");
        }
        if !line.is_empty() {
            starts_no_work(&project);
        }
        // The stopped run left nothing among the project's results.
        let results = FilesystemAnalysisArtifactStore::new(project.folder().join(".artifacts"));
        assert!(results.list_runs().unwrap().is_empty(), "{code}");
        // The run that follows the message works.
        for kelvin in temperatures(&project, &project.allowed()) {
            assert!((kelvin - 412.5).abs() < 1e-6, "{code}: {kelvin}");
        }
    }
}

#[test]
fn stopping_a_study_ends_the_program_its_signal_runs() {
    let project = Project::python(
        "    import os, time\n    open(os.path.join(os.path.dirname(__file__), 'running'), 'w').write(str(os.getpid()))\n    time.sleep(120)\n    return 412.5",
    );
    let folder = project.folder();
    let mut command = project.command(&["run", "loads/oven.fea", OPTION, folder.to_str().unwrap()]);
    let _admission = fea_admission::AdmissionServer::for_command(&mut command, &folder);
    let mut run = command
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let noted = project.loads().join("running");
    let program = wait_for(Duration::from_secs(90), || {
        std::fs::read_to_string(&noted).ok()?.parse::<i32>().ok()
    })
    .expect("the signal's Python runs");
    assert!(alive(program));
    // What Ctrl+C sends.
    let stopped = Command::new("kill")
        .args(["-INT", &run.id().to_string()])
        .status()
        .unwrap();
    assert!(stopped.success());
    wait_for(Duration::from_secs(20), || (!alive(program)).then_some(()))
        .expect("the program ends with the study");
    wait_for(Duration::from_secs(20), || run.try_wait().unwrap()).expect("the command ends");
}

fn alive(process: i32) -> bool {
    Path::new(&format!("/proc/{process}")).exists()
        || Command::new("kill")
            .args(["-0", &process.to_string()])
            .stderr(Stdio::null())
            .status()
            .unwrap()
            .success()
}

fn wait_for<T>(limit: Duration, mut found: impl FnMut() -> Option<T>) -> Option<T> {
    let started = Instant::now();
    loop {
        if let Some(found) = found() {
            return Some(found);
        }
        if started.elapsed() > limit {
            return None;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}
