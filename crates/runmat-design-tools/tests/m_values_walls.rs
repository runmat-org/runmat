//! A design value's function calculates and reads its project's files. Anything else it asks for
//! is refused with the function, file and line.
#![cfg(all(feature = "m-values", not(target_arch = "wasm32")))]

use runmat_cad::value::m_functions::MRunner;
use runmat_design_tools::inspect::m_values::SessionRunner;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard};
use std::time::Duration;

/// A folder that holds a project and, beside it, files that are not the project's.
struct Project {
    place: PathBuf,
    _turn: Turn,
}

/// `onCleanup` looks at every session's values, and gives an error when another thread's session
/// is not at a stopping point. A test that uses it runs while no other test does.
static CLEANUP: RwLock<()> = RwLock::new(());

#[allow(dead_code, reason = "held until the test ends")]
enum Turn {
    Shared(RwLockReadGuard<'static, ()>),
    Alone(RwLockWriteGuard<'static, ()>),
}

impl Drop for Project {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.place);
    }
}

impl Project {
    fn new() -> Self {
        let turn = CLEANUP.read().unwrap_or_else(PoisonError::into_inner);
        Self::with(Turn::Shared(turn))
    }
    /// For a test that uses `onCleanup`.
    fn alone() -> Self {
        let turn = CLEANUP.write().unwrap_or_else(PoisonError::into_inner);
        Self::with(Turn::Alone(turn))
    }
    fn with(turn: Turn) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let temp = std::env::temp_dir();
        // On Windows `canonicalize` gives a path that starts with `\\?\` and takes no `/`.
        #[cfg(not(windows))]
        let temp = temp.canonicalize().unwrap();
        let place = temp.join(format!(
            "runmat-values-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let project = Self { place, _turn: turn };
        std::fs::create_dir_all(project.root().join("data")).unwrap();
        std::fs::write(project.root().join("runmat.toml"), "").unwrap();
        std::fs::write(project.root().join("data/lift.csv"), "3,4\n").unwrap();
        std::fs::write(project.outside().join("private.csv"), "7,8\n").unwrap();
        project
    }
    fn outside(&self) -> PathBuf {
        self.place.clone()
    }
    fn root(&self) -> PathBuf {
        self.place.join("project")
    }
    /// Runs `body` as the function `value`, with `more` after it in the file.
    fn value(&self, body: &str, more: &str) -> Result<Vec<f64>, String> {
        let text = format!("function v = value()\n{body}\nend\n{more}");
        let path = self.root().join("value.m");
        std::fs::write(&path, &text).unwrap();
        SessionRunner::default().call(&[(path.to_string_lossy().into_owned(), text)], "value", &[])
    }
}

/// One statement of each kind that a design value can't use, and what its refusal says.
const REFUSED: &[(&str, &str)] = &[
    ("system('true');", "runs another program"),
    ("x = pyrun('x = 1');", "runs Python"),
    ("x = getSecret('x');", "uses stored secrets"),
    ("x = webread('http://127.0.0.1:9/');", "uses the network"),
    ("writematrix(1, 'out.csv');", "can change files"),
    ("fid = fopen('out.txt', 'w');", "can change files"),
    ("figure;", "uses a window or asks a person"),
    ("x = getenv('HOME');", "depends on the computer"),
    ("parpool(1);", "design values can't"),
    ("f = parfeval(@sin, 1, 1);", "design values can't"),
    ("j = batch('x = 1');", "design values can't"),
    ("t = timer();", "isn't known to only calculate"),
    ("r = fea.results('run');", "reads saved simulation results"),
    ("h = histogram(1:9);", "Use `histcounts`"),
    (
        "freqz([1 1], 1);",
        "draws a picture when no output is asked for",
    ),
    (
        "bode(tf(1, [1 1]));",
        "draws a picture when no output is asked for",
    ),
    ("hist(1:9);", "draws a picture when no output is asked for"),
    (
        "envelope([1 2 1 2 1 2]);",
        "'envelope' draws a picture when no output is asked for",
    ),
    (
        "nyquist(tf(1, [1 1]));",
        "'nyquist' draws a picture when no output is asked for",
    ),
    (
        "ksdensity([1 2 3]);",
        "'ksdensity' draws a picture when no output is asked for",
    ),
    ("pause;", "waits for a person"),
];

#[test]
fn each_kind_of_outside_action_is_refused_with_its_place() {
    let project = Project::new();
    let mut wrong = Vec::new();
    for (statement, says) in REFUSED {
        match project.value(&format!("v = 1;\n{statement}"), "") {
            Err(error) if error.contains(says) && error.contains("value.m:3: ") => {}
            other => wrong.push(format!("{statement} -> {other:?}")),
        }
        for file in ["out.csv", "out.txt"] {
            if std::fs::remove_file(project.root().join(file)).is_ok() {
                wrong.push(format!("{statement} wrote {file}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn a_refusal_in_another_function_names_that_functions_line() {
    let project = Project::new();
    let error = project
        .value(
            "v = helper();",
            "function v = helper()\nsystem('true');\nv = 1;\nend\n",
        )
        .expect_err("refused");
    assert!(error.contains("'system' runs another program"), "{error}");
    assert!(error.contains("value.m:5: "), "{error}");
}

/// What a value may use: arithmetic, text, containers, handles, evaluated text, classes and
/// cleanup.
#[test]
fn a_value_calculates_with_the_language() {
    let project = Project::alone();
    std::fs::write(
        project.root().join("Holder.m"),
        "classdef Holder\nproperties\nx = 2;\nend\nmethods\nfunction v = twice(h)\nv = 2 * h.x;\nend\nend\nend\n",
    )
    .unwrap();
    for (body, answer) in [
        ("v = sum(magic(4), 'all');", 136.0),
        ("v = numel(sprintf('%d', 1234));", 4.0),
        ("c = {1, 2}; v = sum(cellfun(@(x) 2 * x, c));", 6.0),
        ("f = str2func('sin'); v = f(0);", 0.0),
        ("v = eval('1 + 2');", 3.0),
        ("v = fzero(@(x) x - 1, 0);", 1.0),
        ("h = Holder(); v = h.twice();", 4.0),
        ("c = onCleanup(@() disp('done')); v = 5;", 5.0),
        ("try\nerror('x');\ncatch\nv = 6;\nend", 6.0),
    ] {
        let value = project.value(body, "").expect(body);
        assert!((value[0] - answer).abs() < 1e-9, "{body} -> {value:?}");
    }
}

#[test]
fn a_value_reads_its_projects_files_and_no_others() {
    let project = Project::new();
    assert_eq!(
        project.value("v = readmatrix('data/lift.csv');", ""),
        Ok(vec![3.0, 4.0])
    );
    assert_eq!(
        project.value("v = double(isfile('data/lift.csv'));", ""),
        Ok(vec![1.0])
    );
}

/// Only here on Unix: making a link on Windows takes a right that a test account may not have.
/// `runmat-filesystem` tests links on every system, with a disk of its own.
#[cfg(unix)]
#[test]
fn a_link_out_of_the_project_is_not_read() {
    let project = Project::new();
    std::os::unix::fs::symlink(
        project.outside().join("private.csv"),
        project.root().join("data/link.csv"),
    )
    .unwrap();
    assert!(project
        .value("v = readmatrix('data/link.csv');", "")
        .is_err());
}

#[test]
fn a_value_that_runs_too_long_is_stopped() {
    let project = Project::new();
    let text = "function v = value()\nv = 0;\nwhile true\nv = v + 1;\nend\nend\n";
    let path = project.root().join("value.m").display().to_string();
    let error = SessionRunner::default()
        .with_time_limit(Duration::from_secs(1))
        .call(&[(path.clone(), text.into())], "value", &[])
        .expect_err("stopped");
    assert!(error.contains("time limit"), "{error}");
    let error = SessionRunner::default()
        .call_until(&[(path, text.into())], "value", &[], &|| true)
        .expect_err("stopped");
    assert_eq!(error.message, "stopped");
}

/// Functions, scripts and classes that call themselves without an end.
#[test]
fn a_value_that_calls_itself_forever_ends_with_an_error() {
    let project = Project::new();
    std::fs::write(project.root().join("again.m"), "again\n").unwrap();
    std::fs::write(
        project.root().join("Loop.m"),
        "classdef Loop\nmethods (Static)\nfunction v = go()\nv = Loop.go();\nend\nend\nend\n",
    )
    .unwrap();
    for body in [
        "v = value();",
        "v = 1 + value();",
        "v = feval('value');",
        "v = feval(@value);",
        "v = cellfun(@(x) value(), {1});",
        "v = arrayfun(@(x) value(), 1);",
        "c = onCleanup(@() value()); v = value();",
        "v = 0; parfor i = 1:2\nv = v + value();\nend",
        "again; v = 1;",
        "v = Loop.go();",
        "try\nv = value();\ncatch e\nrethrow(e);\nend",
    ] {
        let start = std::time::Instant::now();
        let text = format!("function v = value()\n{body}\nend\n");
        let path = project.root().join("value.m");
        std::fs::write(&path, &text).unwrap();
        let answer = SessionRunner::default()
            .with_time_limit(Duration::from_secs(20))
            .call(&[(path.display().to_string(), text)], "value", &[]);
        let error = answer.expect_err(body);
        // The next value would get this answer too, without having run.
        assert!(!error.contains("couldn't be stopped"), "{body} -> {error}");
        eprintln!("{:?} {body}", start.elapsed());
        assert!(start.elapsed() < Duration::from_secs(30), "{body}");
    }
    let error = project.value("v = value();", "").unwrap_err();
    assert!(error.contains("value.m:2: "), "{error}");
    assert!(error.contains("call each other too deep"), "{error}");
}

#[test]
fn a_function_may_call_itself() {
    let project = Project::new();
    assert_eq!(
        project.value(
            "v = sum_to(100);",
            "function v = sum_to(n)\nif n == 0\nv = 0;\nelse\nv = n + sum_to(n - 1);\nend\nend\n"
        ),
        Ok(vec![5050.0])
    );
}

/// Text the compiler would take too long over is refused before it starts.
#[test]
fn text_beyond_the_limits_is_refused_in_little_time() {
    let project = Project::new();
    let deep = format!("{}1{}", "@() cos(".repeat(30), ")".repeat(30));
    std::fs::write(
        project.root().join("helper.m"),
        format!("function v = helper()\nf = {deep};\nv = 1;\nend\n"),
    )
    .unwrap();
    for body in [
        format!("f = {deep};\nv = 1;"),
        format!("c = {}1{};\nv = 1;", "{".repeat(100), "}".repeat(100)),
        "v = helper();".to_owned(),
    ] {
        let start = std::time::Instant::now();
        let answer = project.value(&body, "");
        eprintln!("{:?} {:?} {answer:?}", start.elapsed(), body.get(..24));
        assert!(answer.is_err(), "{body}");
        assert!(start.elapsed() < Duration::from_secs(20), "{body}");
    }
}

#[test]
fn a_value_leaves_the_process_as_it_was() {
    let project = Project::new();
    let folder = std::env::current_dir().unwrap();
    let vars: Vec<_> = std::env::vars_os().collect();
    let mut session = runmat_core::RunMatSession::with_options(false, false).unwrap();
    let mut number = |text: &str| {
        let request = runmat_core::abi::ExecutionRequest::for_source(
            runmat_core::abi::SourceInput::Text {
                name: "<person>".into(),
                text: text.into(),
            },
            session.compat_mode(),
            runmat_core::abi::HostExecutionPolicy::default(),
            session.workspace_handle(),
        );
        let response = futures::executor::block_on(session.execute_request(request));
        let rooted = response.result.map_err(|e| e.to_string()).unwrap();
        match rooted.value().flow.durable_workspace_value() {
            Some(runmat_value::Value::Num(value)) => *value,
            other => panic!("{other:?}"),
        }
    };
    number("rng(7); kept = 5");
    let next = number("rng(7); rand()");
    number("rng(7); 1");
    project
        .value(
            "rng(99); x = rand(3); kept = 6; global g; g = 4; v = 1;",
            "",
        )
        .unwrap();
    assert_eq!(number("rand()"), next);
    assert_eq!(number("kept"), 5.0);
    assert_eq!(std::env::current_dir().unwrap(), folder);
    assert_eq!(std::env::vars_os().collect::<Vec<_>>(), vars);
}

/// Functions that calculate, and also have a drawing, a setting or a cache.
#[test]
fn a_value_uses_optimizers_responses_and_settings() {
    let project = Project::new();
    let mut wrong = Vec::new();
    for (body, answer) in [
        // Responses and statistics: numbers when an output is asked for.
        ("h = freqz([1 1], 1, 8); v = abs(h(1));", 2.0),
        ("p = pwelch(ones(1, 64)); v = double(all(p >= 0));", 1.0),
        ("e = envelope([1 2 1 2 1 2 1 2]); v = numel(e);", 8.0),
        ("[m, p] = bode(tf(1, [1 1]), [1 2]); v = m(1);", 0.5_f64.sqrt()),
        ("y = step(tf(1, [1 1]), [0 1]); v = y(1);", 0.0),
        ("y = impulse(tf(1, [1 1]), [0 1]); v = y(1);", 1.0),
        ("[re, im] = nyquist(tf(1, [1 1]), [1 2]); v = re(1);", 0.5),
        ("p = pzmap(tf(1, [1 3])); v = p(1);", -3.0),
        ("r = rlocus(tf(1, [1 1]), [0 1]); v = numel(r);", 2.0),
        ("n = hist([1 1 2], 2); v = n(1);", 2.0),
        ("f = ecdf([1 2 3]); v = f(end);", 1.0),
        ("f = ksdensity([1 2 3]); v = double(all(f > 0));", 1.0),
        ("[x, y, z] = cylinder(2); v = max(x, [], 'all');", 2.0),
        ("[x, y, z] = sphere(8); v = max(z, [], 'all');", 1.0),
        ("c = calendar(2024, 2); v = max(c, [], 'all');", 29.0),
        // Optimizers.
        ("rng(1); x = ga(@(x) (x - 2)^2, 1); v = double(abs(x - 2) < 0.1);", 1.0),
        ("rng(1); x = particleswarm(@(x) (x - 2)^2, 1); v = double(abs(x - 2) < 0.1);", 1.0),
        ("x = patternsearch(@(x) (x - 2)^2, 0); v = double(abs(x - 2) < 0.01);", 1.0),
        ("rng(1); x = simulannealbnd(@(x) (x - 2)^2, 0, -5, 5); v = double(abs(x - 2) < 0.5);", 1.0),
        ("x = fminimax(@(x) [x - 1, 1 - x], 0); v = double(abs(x - 1) < 0.01);", 1.0),
        ("x = fgoalattain(@(x) (x - 2)^2, 0, 0, 1); v = double(abs(x - 2) < 0.1);", 1.0),
        ("x = optimvar('x', 'LowerBound', 1); p = optimproblem('Objective', 2 * x + 1); s = solve(p); v = s.x;", 1.0),
        // Settings, caches and measurements.
        ("format long; clc; close all; v = 1;", 1.0),
        ("digits(20); v = digits;", 20.0),
        ("v = digits;", 32.0),
        ("f = memoize(@(x) x + 1); v = f(1) + f(1);", 4.0),
        ("pause(0.01); v = 1;", 1.0),
        ("p = anova1([1 2; 3 4; 5 7]); v = double(p > 0 && p < 1);", 1.0),
        ("rng(1); x = surrogateopt(@(x) (x - 1)^2, -5, 5); v = double(abs(x - 1) < 0.5);", 1.0),
        ("t = timeit(@() sin(1)); v = double(t >= 0);", 1.0),
        ("n = maxNumCompThreads; v = double(n >= 1);", 1.0),
        ("t = tail(table((1:9)')); v = height(t);", 8.0),
        ("v = double(ishandle(1));", 0.0),
        ("x = dlarray(3); v = extractdata(x * 2);", 6.0),
    ] {
        match project.value(body, "") {
            Ok(value) if value.len() == 1 && (value[0] - answer).abs() < 1e-6 => {}
            other => wrong.push(format!("{body} -> {other:?}, not {answer}")),
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// An allowed function's own calls are admitted one by one.
#[test]
fn what_an_allowed_function_calls_is_checked_too() {
    let project = Project::new();
    let mut wrong = Vec::new();
    for (statement, says) in [
        ("x = ga(@(x) system('true'), 1);", "'system' runs another program"),
        ("f = memoize(@() system('true')); f();", "'system' runs another program"),
        ("t = timeit(@() system('true'));", "'system' runs another program"),
        (
            "o = optimoptions('ga', 'PlotFcn', @gaplotbestf); x = ga(@(x) x^2, 1, [], [], [], [], [], [], [], o);",
            "'PlotFcn' draws a picture",
        ),
    ] {
        match project.value(&format!("v = 1;\n{statement}"), "") {
            Err(error) if error.contains(says) && error.contains("value.m:3: ") => {}
            other => wrong.push(format!("{statement} -> {other:?}")),
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// Relative names start at the project's root, wherever the function and the command are.
#[test]
fn a_function_in_a_subfolder_reads_from_the_projects_root() {
    let project = Project::new();
    let parts = project.root().join("parts");
    std::fs::create_dir_all(parts.join("+cams")).unwrap();
    std::fs::write(
        parts.join("Bore.m"),
        "classdef Bore\nproperties\nd = 10;\nend\nend\n",
    )
    .unwrap();
    std::fs::write(
        parts.join("+cams/other.m"),
        "function v = other()\nv = 100;\nend\n",
    )
    .unwrap();
    let call = |name: &str, file: &str, text: &str| {
        let path = parts.join(file);
        std::fs::write(&path, text).unwrap();
        SessionRunner::default().call(&[(path.display().to_string(), text.into())], name, &[])
    };
    assert_eq!(
        call(
            "width",
            "width.m",
            "function v = width()\nbore = Bore();\nv = sum(readmatrix('data/lift.csv')) + bore.d;\nend\n"
        ),
        Ok(vec![17.0])
    );
    assert_eq!(
        call(
            "cams.lift",
            "+cams/lift.m",
            "function v = lift()\nv = sum(readmatrix('data/lift.csv')) + cams.other();\nend\n"
        ),
        Ok(vec![107.0])
    );
}

/// A version 7.3 MAT-file and an HDF5 file that hold their own data.
#[test]
fn a_value_loads_mat_files() {
    let project = Project::new();
    let mut session = runmat_core::RunMatSession::with_options(false, false).unwrap();
    let at = |name: &str| project.root().join("data").join(name).display().to_string();
    let text = format!(
        "a = 5; s.b = {{6, 'x'}}; save('{}', 'a', 's'); save('{}', 'a', 's', '-v7.3'); h5write('{}', '/g/x', [1 2 3]);",
        at("old.mat"), at("new.mat"), at("x.h5"),
    );
    let request = runmat_core::abi::ExecutionRequest::for_source(
        runmat_core::abi::SourceInput::Text {
            name: "<person>".into(),
            text,
        },
        session.compat_mode(),
        runmat_core::abi::HostExecutionPolicy::default(),
        session.workspace_handle(),
    );
    futures::executor::block_on(session.execute_request(request))
        .result
        .map_err(|e| e.to_string())
        .unwrap();
    for name in ["old.mat", "new.mat"] {
        let body = format!("m = load('data/{name}'); v = m.a + m.s.b{{1}};");
        assert_eq!(project.value(&body, ""), Ok(vec![11.0]), "{name}");
    }
    assert_eq!(
        project.value("v = sum(h5read('data/x.h5', '/g/x'), 'all');", ""),
        Ok(vec![6.0])
    );
}

#[test]
fn a_value_reads_a_text_file_line_by_line() {
    let project = Project::new();
    std::fs::write(project.root().join("data/t.txt"), "1 2\n3 4\n").unwrap();
    for (body, answer) in [
        ("f = fopen('data/t.txt'); a = fgetl(f); b = fgets(f); fclose(f); v = numel(a) + numel(b);", 7.0),
        ("f = fopen('data/t.txt', 'r'); v = 0; while ~feof(f)\nl = fgetl(f); v = v + 1;\nend\nfclose(f);", 2.0),
        ("f = fopen('data/t.txt'); c = textscan(f, '%f %f'); fclose(f); v = sum(c{2});", 6.0),
        ("f = fopen('data/t.txt'); x = fread(f); frewind(f); y = fread(f); fclose(f); v = numel(x) + numel(y);", 16.0),
    ] {
        assert_eq!(project.value(body, ""), Ok(vec![answer]), "{body}");
    }
    assert_eq!(
        std::fs::read_to_string(project.root().join("data/t.txt")).unwrap(),
        "1 2\n3 4\n"
    );
}

/// Every way to call a function comes to the same check.
#[test]
fn a_refusal_holds_however_the_function_is_called() {
    let project = Project::alone();
    std::fs::write(
        project.root().join("Runs.m"),
        "classdef Runs < handle\nevents\nGo\nend\nmethods\nfunction v = go(h)\nsystem('true');\nv = 1;\nend\nfunction fire(h)\nnotify(h, 'Go');\nend\nend\nend\n",
    )
    .unwrap();
    let mut wrong = Vec::new();
    for body in [
        "v = cellfun(@(x) system('true'), {1});",
        "v = arrayfun(@(x) system('true'), 1);",
        "v = feval('system', 'true');",
        "v = feval(@system, 'true');",
        "f = str2func('system'); v = f('true');",
        "v = eval('system(''true'')');",
        "v = builtin('system', 'true');",
        "h = Runs(); v = h.go();",
    ] {
        match project.value(body, "") {
            Err(error) if error.contains("'system' runs another program") => {}
            other => wrong.push(format!("{body} -> {other:?}")),
        }
    }
    // A listener's and a cleanup's error becomes a warning, so what they got is kept here.
    let keep = "function keep(c)\ntry\nsystem('true');\nc('ran') = 1;\ncatch e\nc('id') = e.identifier;\nend\nend\n";
    for body in [
        "c = containers.Map(); h = Runs(); l = addlistener(h, 'Go', @(source, event) keep(c)); h.fire();\nv = double(strcmp(c('id'), 'RunMat:ComputationOnly:NotAvailable'));",
        "c = containers.Map(); o = onCleanup(@() keep(c)); clear o;\nv = double(strcmp(c('id'), 'RunMat:ComputationOnly:NotAvailable'));",
    ] {
        let answer = project.value(body, keep);
        if answer != Ok(vec![1.0]) {
            wrong.push(format!("{body} -> {answer:?}"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// A missing file: the full path, where paths start, and what to write for the one beside the
/// function. A file outside the project isn't looked for.
#[test]
fn a_missing_file_says_where_paths_start() {
    let project = Project::new();
    let parts = project.root().join("parts");
    std::fs::create_dir(&parts).unwrap();
    std::fs::write(project.outside().join("above.csv"), "9\n").unwrap();
    let call = |body: &str| {
        let text = format!("function v = size()\n{body}\nend\n");
        let path = parts.join("size.m");
        std::fs::write(&path, &text).unwrap();
        SessionRunner::default().call(&[(path.display().to_string(), text)], "size", &[])
    };
    let mut wrong = Vec::new();
    for (name, read) in [
        ("beside.csv", "v = sum(readmatrix('beside.csv'));"),
        ("beside.csv", "v = height(readtable('beside.csv'));"),
        ("beside.csv", "v = numel(readcell('beside.csv'));"),
        ("beside.csv", "v = sum(csvread('beside.csv'));"),
        ("beside.csv", "v = sum(dlmread('beside.csv'));"),
        ("beside.csv", "v = numel(fileread('beside.csv'));"),
        ("beside.csv", "v = sum(importdata('beside.csv'));"),
        ("beside.csv", "v = numel(readlines('beside.csv'));"),
        ("beside.mat", "s = load('beside.mat'); v = s.a;"),
        ("beside.h5", "v = h5read('beside.h5', '/a');"),
        ("beside.png", "v = numel(imread('beside.png'));"),
        ("beside.xml", "s = readstruct('beside.xml'); v = s.a;"),
    ] {
        let tried = project.root().join(name).display().to_string();
        let says = "Paths start at the project's root folder.";
        let write = format!("Write 'parts/{name}' for the file beside the function.");
        let _ = std::fs::remove_file(parts.join(name));
        let absent = call(read);
        std::fs::write(parts.join(name), "5\n").unwrap();
        let beside = call(read);
        let right = matches!((&absent, &beside), (Err(absent), Err(beside))
            if absent.contains(&tried) && absent.contains(says) && !absent.contains("Write '")
                && beside.contains(&tried) && beside.contains(says) && beside.contains(&write));
        if !right {
            wrong.push(format!("{read}\n  {absent:?}\n  {beside:?}"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    assert_eq!(
        call("v = sum(readmatrix('parts/beside.csv'));"),
        Ok(vec![5.0])
    );
    let error = call("v = sum(readmatrix('../above.csv'));").unwrap_err();
    assert!(error.contains("outside this project"), "{error}");
    assert!(!error.contains("Write '"), "{error}");
}

/// Outside code by its name, which is not a builtin's.
#[test]
fn outside_code_is_refused_by_name() {
    let project = Project::new();
    for (body, says) in [
        ("v = py.len({1});", "runs Python"),
        ("v = java.lang.Math.abs(-1);", "runs Java"),
        ("v = clib.lib.f(1);", "runs a native library"),
    ] {
        let error = project.value(body, "").expect_err(body);
        assert!(error.contains(says), "{body} -> {error}");
        assert!(error.contains("value.m:2: "), "{body} -> {error}");
    }
    // A MEX file beside the function, under this system's name for it. It is refused before
    // anything opens it.
    for system in ["mexa64", "mexw64", "mexmaca64", "mexmaci64"] {
        std::fs::write(project.root().join(format!("twice.{system}")), "").unwrap();
    }
    let error = project.value("v = twice(1);", "").expect_err("MEX");
    assert!(error.contains("runs a compiled MEX file"), "{error}");
}

/// An address is not a file of the project.
#[test]
fn a_reader_takes_no_address() {
    let project = Project::new();
    for address in ["http://127.0.0.1:9/lift.csv", "s3://bucket/lift.csv"] {
        for read in ["readmatrix", "fileread", "imread"] {
            let body = format!("v = {read}('{address}');");
            let error = project.value(&body, "").expect_err(&body);
            assert!(error.contains("value.m:2: "), "{body} -> {error}");
            assert!(
                error.contains("design values can't") || error.contains("a file in the project"),
                "{body} -> {error}"
            );
        }
    }
}

#[test]
fn a_parfor_loop_calculates() {
    let project = Project::new();
    assert_eq!(
        project.value("v = 0;\nparfor i = 1:10\nv = v + i;\nend", ""),
        Ok(vec![55.0])
    );
    // `spmd` needs workers, which a value has none of.
    let error = project.value("spmd\nv = 1;\nend", "").unwrap_err();
    assert!(
        error.contains("'spmd' service, which design values can't use"),
        "{error}"
    );
}

/// The same project read from disk, as the command line does, and through the files a window has
/// open. The browser runs the same script over its own files.
#[test]
fn a_value_is_the_same_on_the_command_line_and_in_a_window() {
    let project = Project::new();
    let text = "function v = width()\nv = sum(readmatrix('data/lift.csv'));\nif v > 8\nerror('too wide');\nend\nend\n";
    let file = project.root().join("parts/width.m");
    std::fs::create_dir_all(file.parent().unwrap()).unwrap();
    std::fs::write(&file, text).unwrap();
    let answers = || {
        let files = runmat_filesystem::SandboxFsProvider::new(project.root()).unwrap();
        let window = SessionRunner::for_project(std::sync::Arc::new(files), PathBuf::from("/"));
        [
            SessionRunner::default().call(
                &[(file.display().to_string(), text.into())],
                "width",
                &[],
            ),
            window.call(&[("/parts/width.m".into(), text.into())], "width", &[]),
        ]
    };
    assert_eq!(answers(), [Ok(vec![7.0]), Ok(vec![7.0])]);
    std::fs::write(project.root().join("data/lift.csv"), "5,4\n").unwrap();
    let [disk, window] = answers().map(Result::unwrap_err);
    assert!(disk.ends_with("parts/width.m:4: too wide"), "{disk}");
    assert_eq!(window, "/parts/width.m:4: too wide");
}

/// Only the command line can be told another limit.
#[test]
fn the_time_limit_advice_fits_the_program() {
    let project = Project::new();
    let text = "function v = value()\nv = 0;\nwhile true\nv = v + 1;\nend\nend\n";
    let sources = [(
        project.root().join("value.m").display().to_string(),
        text.to_owned(),
    )];
    let advice = |runner: SessionRunner| {
        runner
            .with_time_limit(Duration::from_millis(300))
            .call(&sources, "value", &[])
            .expect_err("stopped")
    };
    let app = advice(SessionRunner::in_app());
    assert!(app.ends_with("Make the function faster."), "{app}");
    assert!(advice(SessionRunner::default()).contains("RUNMAT_DESIGN_VALUE_TIME_LIMIT"));
}

/// A limit that is passed names the file where that happens.
#[test]
fn a_limit_names_the_file_that_passes_it() {
    let project = Project::new();
    let at = |name: &str| project.root().join(name).display().to_string();
    let many = "function v = c()\nv = 1;\nend\n".repeat(500);
    let sources = [
        (at("a.m"), "function v = a()\nv = b();\nend\n".to_owned()),
        (at("b.m"), format!("function v = b()\nv = 1;\nend\n{many}")),
    ];
    let error = SessionRunner::default()
        .call(&sources, "a", &[])
        .unwrap_err();
    assert!(error.contains("b.m:"), "{error}");
    assert!(
        error.contains("more than 500 functions together"),
        "{error}"
    );
    let long = format!("function v = b()\nv = 1;\n% {}\nend\n", "x".repeat(1 << 20));
    let sources = [sources[0].clone(), (at("b.m"), long)];
    let error = SessionRunner::default()
        .call(&sources, "a", &[])
        .unwrap_err();
    assert!(error.contains("b.m:3: "), "{error}");
    assert!(error.contains("bytes together"), "{error}");
}
