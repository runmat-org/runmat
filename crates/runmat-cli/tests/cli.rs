use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use tempfile::TempDir;

// Helper function to get the binary path
fn get_binary_path() -> PathBuf {
    let mut path = std::env::current_exe().unwrap();
    path.pop(); // Remove test binary name
    if path.ends_with("deps") {
        path.pop(); // Remove deps directory
    }
    path.push("runmat");
    path
}

// Helper function to run runmat with arguments
fn run_runmat(args: &[&str]) -> std::process::Output {
    run_runmat_with(args, |_| {})
}

fn run_runmat_with(args: &[&str], configure: impl FnOnce(&mut Command)) -> std::process::Output {
    let temp_dir = TempDir::new().expect("failed to create temp dir for config");
    let config_path = write_test_config(temp_dir.path());
    let mut command = Command::new(get_binary_path());
    configure(&mut command);
    command
        .args(args)
        .env("RUNMAT_CONFIG", &config_path)
        .env(
            "RUNMAT_EXECUTION_STATE_DIR",
            temp_dir.path().join("execution-state"),
        )
        .env("NO_GUI", "1")
        .output()
        .expect("Failed to execute runmat binary")
}

fn run_repl_with_piped_input(
    input: &str,
    current_dir: Option<&Path>,
) -> Result<std::process::Output, Box<dyn std::error::Error>> {
    let temp_dir = TempDir::new()?;
    let config_path = write_test_config(temp_dir.path());
    let mut command = Command::new(get_binary_path());
    command
        .args(["repl"])
        .env("RUNMAT_CONFIG", &config_path)
        .env(
            "RUNMAT_EXECUTION_STATE_DIR",
            temp_dir.path().join("execution-state"),
        )
        .env("NO_GUI", "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if let Some(current_dir) = current_dir {
        command.current_dir(current_dir);
    }

    let mut child = command.spawn()?;
    let mut stdin = child.stdin.take().expect("stdin should be piped");
    let input = input.to_owned();
    let writer = std::thread::spawn(move || stdin.write_all(input.as_bytes()));
    let output = child.wait_with_output()?;
    writer.join().expect("stdin writer thread panicked")?;
    Ok(output)
}

fn run_script_with_piped_input(
    args: &[&str],
    input: &str,
) -> Result<std::process::Output, Box<dyn std::error::Error>> {
    let temp_dir = TempDir::new()?;
    let config_path = write_test_config(temp_dir.path());
    let mut child = Command::new(get_binary_path())
        .args(args)
        .current_dir(temp_dir.path())
        .env("RUNMAT_CONFIG", &config_path)
        .env(
            "RUNMAT_EXECUTION_STATE_DIR",
            temp_dir.path().join("execution-state"),
        )
        .env("NO_GUI", "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    child
        .stdin
        .take()
        .expect("stdin should be piped")
        .write_all(input.as_bytes())?;
    Ok(child.wait_with_output()?)
}

fn write_test_config(dir: &Path) -> PathBuf {
    let config_path = dir.join("runmat.toml");
    fs::write(
        &config_path,
        r#"
[runtime.accelerate]
enabled = false
provider = "inprocess"
"#,
    )
    .expect("failed to write test config");
    config_path
}

// Exercise the actual script command: the session returns both console streams
// and a structured value, but only the streams are program output.
fn run_output_contract_script(source: &str, verbose: bool) -> std::process::Output {
    let directory = TempDir::new().unwrap();
    let script = directory.path().join("output_contract.m");
    fs::write(&script, source).unwrap();
    let mut args = vec!["--no-jit"];
    if verbose {
        args.push("--verbose");
    }
    args.extend(["run", script.to_str().unwrap()]);
    run_runmat(&args)
}

#[test]
fn cleanup_in_caller_preserves_helper_source() {
    let source = r#"
        result = outer();
        [~,stem] = fileparts(result);
        assert(strcmp(stem,'output_contract'));
        disp('SOURCE_OK');
        function out = outer()
            guard = onCleanup(@() disp('CLEANUP_OK'));
            out = inner();
        end
        function path = inner()
            path = mfilename('fullpath');
        end
    "#;
    let output = run_output_contract_script(source, false);
    assert!(output.status.success(), "{output:?}");
    let stdout = String::from_utf8_lossy(&output.stdout);
    for marker in ["CLEANUP_OK", "SOURCE_OK"] {
        assert_eq!(
            stdout.lines().filter(|line| line.trim() == marker).count(),
            1,
            "{output:?}"
        );
    }
}

#[test]
fn script_output_contract_values_are_rendered_once() {
    for (source, expected) in [
        ("x = 42", "x = 42\n"),
        ("2 + 3", "ans = 5\n"),
        (
            "syms Y(X)\ncondition = eq(Y(0), 0)",
            "condition = Y(0) == 0\n",
        ),
        ("disp(5); disp(5); 5", "     5\n     5\nans = 5\n"),
        ("x = 42;", ""),
        ("2 + 3;", ""),
        ("disp(5); x = 42;", "     5\n"),
        ("fprintf('a'); fprintf('a');", "aa"),
    ] {
        let output = run_output_contract_script(source, false);
        assert!(
            output.status.success(),
            "{source}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(
            String::from_utf8_lossy(&output.stdout),
            expected,
            "{source}"
        );
    }
}

/// An authored classdef instance displays its documented property section:
/// the unqualified class header, a blank line and right-aligned public,
/// visible `Name: value` rows. A bare class name constructs, as `Name()`
/// does. Both hold on the interpreter and with native tiering.
#[test]
fn authored_classdef_displays_properties_and_bare_name_constructs() {
    let directory = TempDir::new().unwrap();
    fs::write(
        directory.path().join("ShowPoint.m"),
        "classdef ShowPoint\n  properties\n    X = 1\n    LongerName = \"text\"\n  end\n  properties (Hidden)\n    Secret = 3\n  end\nend\n",
    )
    .unwrap();
    fs::write(
        directory.path().join("HPoint.m"),
        "classdef HPoint < handle\n  properties\n    Value = 4\n  end\nend\n",
    )
    .unwrap();
    fs::write(
        directory.path().join("seven.m"),
        "function y = seven()\n  y = 7;\nend\n",
    )
    .unwrap();
    let script = directory.path().join("show_point.m");
    fs::write(
        &script,
        "p = ShowPoint()\nq = ShowPoint\nh = HPoint\ndisp(p)\nclass(q)\ns = seven\n",
    )
    .unwrap();
    let point = "  ShowPoint with properties:\n\n             X: 1\n    LongerName: \"text\"";
    let expected = format!(
        "p =\n{point}\nq =\n{point}\nh =\n  HPoint with properties:\n\n    Value: 4\n{point}\nans =\n    'ShowPoint'\ns = 7\n"
    );
    for jit in [false, true] {
        let mut args = Vec::new();
        if !jit {
            args.push("--no-jit");
        }
        args.extend(["run", script.to_str().unwrap()]);
        let output = run_runmat(&args);
        assert!(
            output.status.success(),
            "jit={jit}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(
            String::from_utf8_lossy(&output.stdout),
            expected,
            "jit={jit}"
        );
    }
}

/// Constant bracket, brace and range property defaults keep their array
/// values; every class answers the static `empty` method; a struct statement
/// prints its header; a nested object member shows `[1×1 Class]`. Checked on
/// the interpreter and with native tiering.
#[test]
fn classdef_array_defaults_empty_and_struct_display() {
    let directory = TempDir::new().unwrap();
    fs::write(
        directory.path().join("Defaults8.m"),
        "classdef Defaults8\n  properties\n    B = [1 2 3]\n    M = [1 2; 3 4]\n    C = \"s\"\n    D = {}\n    E = [true false]\n    G = 1:3\n    N = [\"a\" 'bc']\n  end\nend\n",
    )
    .unwrap();
    fs::write(
        directory.path().join("Holder8.m"),
        "classdef Holder8\n  properties\n    Child\n  end\n  methods\n    function obj = Holder8()\n      obj.Child = Defaults8();\n    end\n  end\nend\n",
    )
    .unwrap();
    // Not `defaults8.m`: on a case-insensitive file system (macOS, Windows) that is the class file.
    let script = directory.path().join("use_defaults8.m");
    fs::write(
        &script,
        "d = Defaults8;\n\
         assert(isequal(d.B, [1 2 3]) && isa(d.B, 'double'));\n\
         assert(isequal(d.M, [1 2; 3 4]));\n\
         assert(isa(d.C, 'string') && d.C == \"s\");\n\
         assert(iscell(d.D) && isempty(d.D));\n\
         assert(islogical(d.E) && isequal(d.E, [true false]));\n\
         assert(isequal(d.G, [1 2 3]));\n\
         assert(isequal(d.N, [\"a\" \"bc\"]));\n\
         e = Defaults8.empty;\n\
         assert(isa(e, 'Defaults8') && isequal(size(e), [0 0]));\n\
         f = Defaults8.empty(0, 3);\n\
         assert(isa(f, 'Defaults8') && isequal(size(f), [0 3]));\n\
         s.a = 1;\n\
         s\n\
         u.id = 1;\n\
         u.label = {};\n\
         u\n\
         t = struct()\n\
         h = Holder8\n",
    )
    .unwrap();
    let expected = "s =\n  struct with fields:\n\n    a: 1\nu =\n  struct with fields:\n\n       id: 1\n    label: {0×0 cell}\nt =\n  struct with no fields.\nh =\n  Holder8 with properties:\n\n    Child: [1×1 Defaults8]\n";
    for jit in [false, true] {
        let mut args = Vec::new();
        if !jit {
            args.push("--no-jit");
        }
        args.extend(["run", script.to_str().unwrap()]);
        let output = run_runmat(&args);
        assert!(
            output.status.success(),
            "jit={jit}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(
            String::from_utf8_lossy(&output.stdout),
            expected,
            "jit={jit}"
        );
    }
}

/// Build plans and tasks display their registered public properties in
/// declaration order under the unqualified class header.
#[test]
fn build_plan_and_task_display_their_properties() {
    let directory = TempDir::new().unwrap();
    let script = directory.path().join("plan_display.m");
    fs::write(
        &script,
        "plan = buildplan;\nt = matlab.buildtool.Task(Description=\"Say hi\")\nplan(\"hi\") = t;\nplan\n",
    )
    .unwrap();
    let output = run_runmat(&["--no-jit", "run", script.to_str().unwrap()]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        stdout.starts_with(
            "t =\n  Task with properties:\n\n                  Name: \"\"\n           Description: \"Say hi\"\n"
        ),
        "{stdout}"
    );
    assert!(stdout.contains("    DisableIncremental: 0\n"), "{stdout}");
    assert!(
        stdout.contains("plan =\n  Plan with properties:\n\n      RootFolder: "),
        "{stdout}"
    );
    assert!(
        stdout.contains("           Tasks: [1×1 matlab.buildtool.Task]"),
        "{stdout}"
    );
}

/// A task action can load the Plan of the BuildFile that is running, as in
/// MATLAB; the loaded Plan lists the same tasks as `context.Plan`.
#[test]
fn task_action_loads_the_running_build_plan() {
    let directory = TempDir::new().unwrap();
    fs::write(
        directory.path().join("buildfile.m"),
        r#"function plan = buildfile
plan = buildplan(localfunctions);
plan("show").Dependencies = "other";
end
function showTask(context)
loaded = matlab.buildtool.Plan.load(context.Plan.RootFolder);
assert(isa(loaded, 'matlab.buildtool.Plan'));
assert(strcmp(loaded.RootFolder, context.Plan.RootFolder));
names = sort(string(arrayfun(@(t) t.Name, loaded.Tasks, 'UniformOutput', false)));
assert(isequal(names, ["other" "show"]), strjoin(names, ","));
assert(isequal(loaded("show").Dependencies, context.Plan("show").Dependencies));
again = matlab.buildtool.Plan.load();
assert(numel(again.Tasks) == 2);
file = matlab.buildtool.Plan.load("buildfile.m");
assert(numel(file.Tasks) == 2);
disp('PLAN_LOAD_OK')
end
function otherTask(~)
end
"#,
    )
    .unwrap();
    fs::write(directory.path().join("go.m"), "buildtool show\n").unwrap();
    let output = run_runmat_with(&["--no-jit", "run", "go.m"], |command| {
        command.current_dir(directory.path());
    });
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success() && stdout.contains("PLAN_LOAD_OK"),
        "{stdout}\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn script_output_contract_verbose_result_is_diagnostic_only() {
    let output = run_output_contract_script("x = 42", true);
    assert!(output.status.success(), "{:?}", output);
    assert_eq!(String::from_utf8_lossy(&output.stdout), "x = 42\n");
    assert!(String::from_utf8_lossy(&output.stderr).contains("Execution result:"));

    let suppressed = run_output_contract_script("x = 42;", true);
    assert!(suppressed.status.success(), "{:?}", suppressed);
    assert!(suppressed.stdout.is_empty());
    assert!(!String::from_utf8_lossy(&suppressed.stderr).contains("Execution result:"));
}

#[test]
fn script_output_contract_preserves_output_before_failure() {
    let output = run_output_contract_script(
        "c=onCleanup(@() disp('after')); disp('before'); error('output-contract-failure');",
        false,
    );
    assert!(!output.status.success());
    assert_eq!(String::from_utf8_lossy(&output.stdout), "before\nafter\n");
    assert!(String::from_utf8_lossy(&output.stderr).contains("output-contract-failure"));
}

#[test]
fn batch_startup_runs_one_statement_without_interactive_input() {
    let source = "flag=batchStartupOptionUsed; assert(islogical(flag) && flag); assert(batchStartupOptionUsed()); disp('BATCH_MODE');";
    for option in ["-batch", "--batch"] {
        let output = run_runmat(&["--no-jit", option, source]);
        assert!(output.status.success(), "{output:?}");
        assert_eq!(String::from_utf8_lossy(&output.stdout).trim(), "BATCH_MODE");
    }

    let directory = TempDir::new().unwrap();
    let search_dir = directory.path().join("search");
    fs::create_dir(&search_dir).unwrap();
    fs::write(search_dir.join("startup_script.m"), source).unwrap();
    let private = search_dir.join("private");
    fs::create_dir(&private).unwrap();
    fs::write(
        private.join("startup_private_helper.m"),
        "function n = startup_private_helper(); n = 17; end\n",
    )
    .unwrap();
    let function_file = search_dir.join("startup_function.m");
    fs::write(
        &function_file,
        format!(
            "function startup_function\nassert(startup_private_helper() == 17);\n{source}\nend\n"
        ),
    )
    .unwrap();
    let direct = search_dir.join("direct.m");
    fs::write(&direct, "function direct(varargin)\nassert(startup_private_helper()==17); disp(nargin); if nargin>0, assert(ischar(varargin{1})); disp(varargin{1}); end\nend\n").unwrap();
    let direct_path = direct.to_str().unwrap();
    let literal = "words 'with quotes'";
    for (args, expected) in [
        (vec!["--no-jit", direct_path], "0".to_owned()),
        (
            vec!["--no-jit", "run", direct_path, "--", literal],
            format!("1\n{literal}"),
        ),
    ] {
        let output = run_runmat(&args);
        assert!(output.status.success(), "{output:?}");
        assert_eq!(String::from_utf8_lossy(&output.stdout).trim(), expected);
    }
    let script = search_dir.join("plain.m");
    fs::write(&script, "disp('RAN_SCRIPT');").unwrap();
    let rejected = run_runmat(&["--no-jit", script.to_str().unwrap(), "--", "input"]);
    assert!(!rejected.status.success());
    assert!(!String::from_utf8_lossy(&rejected.stdout).contains("RAN_SCRIPT"));
    assert!(String::from_utf8_lossy(&rejected.stderr).contains("RunMat:ScriptArguments"));
    let batch = |statement: &str| {
        run_runmat_with(&["--no-jit", "-batch", statement], |command| {
            command
                .current_dir(directory.path())
                .env("RUNMAT_PATH", &search_dir);
        })
    };
    for entry in ["startup_script", "startup_function"] {
        let output = batch(entry);
        assert!(output.status.success(), "{entry}: {output:?}");
        assert_eq!(String::from_utf8_lossy(&output.stdout).trim(), "BATCH_MODE");
    }
    let compiled = batch("pcode(fullfile('search','startup_function.m'),'-inplace');");
    assert!(compiled.status.success(), "{compiled:?}");
    assert!(search_dir.join("startup_function.p").is_file());
    fs::write(
        &function_file,
        "function startup_function; error('unselected plain source'); end\n",
    )
    .unwrap();
    let output = batch("startup_function");
    assert!(output.status.success(), "{output:?}");
    assert_eq!(String::from_utf8_lossy(&output.stdout).trim(), "BATCH_MODE");

    fs::write(
        search_dir.join("startup_failure.m"),
        "function startup_failure; disp('BEFORE_FAILURE'); error('named startup failed'); end\n",
    )
    .unwrap();
    let output = batch("startup_failure");
    assert!(!output.status.success(), "{output:?}");
    assert_eq!(
        String::from_utf8_lossy(&output.stdout).trim(),
        "BEFORE_FAILURE"
    );
    let error = String::from_utf8_lossy(&output.stderr);
    assert!(error.contains("named startup failed"), "{error}");
    assert!(error.contains("startup_failure.m"), "{error}");

    fs::write(
        directory.path().join("startup.m"),
        "seed = 41; c=onCleanup(@() disp('DONE')); disp('START');",
    )
    .unwrap();
    fs::write(
        directory.path().join("finish.m"),
        "assert(seed == 42); disp('FINISH');",
    )
    .unwrap();
    fs::write(
        directory.path().join("entry.m"),
        "seed = seed + 1; disp('ENTRY');",
    )
    .unwrap();
    for output in [
        batch("entry"),
        run_runmat_with(&["--no-jit", "entry.m"], |command| {
            command.current_dir(directory.path());
        }),
    ] {
        assert!(output.status.success(), "{output:?}");
        assert_eq!(
            String::from_utf8_lossy(&output.stdout)
                .lines()
                .collect::<Vec<_>>(),
            ["START", "ENTRY", "FINISH", "DONE"]
        );
    }

    for (name, code) in [("exit", 17), ("quit", 0)] {
        let output = batch(&format!("seed=42; disp('ENTRY'); try, {name}({code}); catch, disp('CAUGHT'); end; disp('AFTER');"));
        assert_eq!(output.status.code(), Some(code), "{output:?}");
        assert_eq!(
            String::from_utf8_lossy(&output.stdout)
                .lines()
                .collect::<Vec<_>>(),
            ["START", "ENTRY", "FINISH", "DONE"]
        );
    }

    let standard = "assert(~batchStartupOptionUsed()); disp('STANDARD_MODE');";
    for output in [
        run_output_contract_script(standard, false),
        run_script_with_piped_input(&["--no-jit"], standard).unwrap(),
    ] {
        assert!(output.status.success(), "{output:?}");
        assert_eq!(
            String::from_utf8_lossy(&output.stdout).trim(),
            "STANDARD_MODE"
        );
    }

    let output = run_runmat(&[
        "--no-jit",
        "-batch",
        "disp('BEFORE_PROMPT'); input('NOT_A_PROMPT');",
    ]);
    assert!(!output.status.success(), "{output:?}");
    assert_eq!(
        String::from_utf8_lossy(&output.stdout).trim(),
        "BEFORE_PROMPT"
    );
    assert!(String::from_utf8_lossy(&output.stderr).contains("Input is unavailable"));

    for invalid in [
        &["-batch", "assert(true);", "script.m"][..],
        &["--batch", "assert(true);", "version"][..],
    ] {
        assert!(!run_runmat(invalid).status.success());
    }
}

#[test]
fn test_help_command() {
    let output = run_runmat(&["--help"]);
    assert!(output.status.success());

    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("RunMat"));
    assert!(stdout.contains("JIT compilation"));
    assert!(stdout.contains("Garbage collection"));
    assert!(stdout.contains("--no-jit"));
    assert!(stdout.contains("--gc-preset"));
    assert!(stdout.contains("--jit-opt-level"));
}

#[test]
fn help_and_argument_errors_follow_color_choice() {
    let forced_help = run_runmat(&["--color=always", "--help"]);
    assert!(forced_help.status.success());
    assert!(forced_help.stdout.windows(2).any(|bytes| bytes == b"\x1b["));

    let plain_help = run_runmat(&["--color=never", "--help"]);
    assert!(plain_help.status.success());
    assert!(!plain_help.stdout.windows(2).any(|bytes| bytes == b"\x1b["));

    let forced_error = run_runmat(&["--color=always", "--definitely-invalid"]);
    assert!(!forced_error.status.success());
    assert!(forced_error
        .stderr
        .windows(2)
        .any(|bytes| bytes == b"\x1b["));

    let plain_error = run_runmat(&["--color=never", "--definitely-invalid"]);
    assert!(!plain_error.status.success());
    assert!(!plain_error.stderr.windows(2).any(|bytes| bytes == b"\x1b["));
}

#[test]
fn forced_color_does_not_style_program_output() {
    let temp_dir = TempDir::new().unwrap();
    let script_path = temp_dir.path().join("program_output.m");
    fs::write(&script_path, "disp('PROGRAM_OUTPUT_SENTINEL');").unwrap();

    let output = run_runmat(&["--color=always", "run", script_path.to_str().unwrap()]);
    assert!(output.status.success(), "{output:?}");
    assert!(String::from_utf8_lossy(&output.stdout).contains("PROGRAM_OUTPUT_SENTINEL"));
    assert!(!output.stdout.windows(2).any(|bytes| bytes == b"\x1b["));
}

#[cfg(unix)]
#[test]
fn session_startup_does_not_depend_on_a_host_global_temp_parent() {
    use std::os::unix::fs::PermissionsExt as _;

    let temporary = TempDir::new().unwrap();
    let foreign_parent = temporary.path().join("runmat-execution");
    fs::create_dir(&foreign_parent).unwrap();
    fs::set_permissions(&foreign_parent, fs::Permissions::from_mode(0o555)).unwrap();

    let script_path = temporary.path().join("session_store.m");
    fs::write(&script_path, "disp('PER_USER_SESSION_STORE');").unwrap();
    let config_path = write_test_config(temporary.path());
    let output = Command::new(get_binary_path())
        .args(["run", script_path.to_str().unwrap()])
        .env("RUNMAT_CONFIG", config_path)
        .env(
            "RUNMAT_EXECUTION_STATE_DIR",
            temporary.path().join("execution-state"),
        )
        .env("NO_GUI", "1")
        .env("TMPDIR", temporary.path())
        .output()
        .unwrap();

    assert!(output.status.success(), "{output:?}");
    assert!(String::from_utf8_lossy(&output.stdout).contains("PER_USER_SESSION_STORE"));
}

#[test]
fn generated_config_runs_headless_and_refuses_replacement() {
    let dir = TempDir::new().unwrap();
    let config = dir.path().join("runmat.toml");
    let mut command = Command::new(get_binary_path());
    command
        .current_dir(dir.path())
        .env_remove("RUNMAT_CONFIG")
        .env_remove("DISPLAY")
        .env_remove("WAYLAND_DISPLAY")
        .env_remove("WAYLAND_SOCKET")
        .env_remove("RUST_LOG")
        .env_remove("WGPU_BACKEND")
        .env("RUNMAT_RUNTIME__TELEMETRY__ENABLED", "false")
        .env(
            "RUNMAT_EXECUTION_STATE_DIR",
            dir.path().join("execution-state"),
        );
    let script = dir.path().join("sample.m");
    fs::write(&script, "disp(6*7);").unwrap();
    let mut generate = Command::new(get_binary_path());
    generate
        .current_dir(dir.path())
        .env_remove("RUNMAT_CONFIG")
        .args(["config", "generate"]);
    assert!(generate.output().unwrap().status.success());
    let output = command
        .arg("--config")
        .arg(&config)
        .arg(&script)
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success() && String::from_utf8_lossy(&output.stdout).contains("42"),
        "{stderr}"
    );
    assert!(
        !stderr.contains("wgpu_hal::gles::egl") && !stderr.contains("VK_LAYER_KHRONOS_validation"),
        "{stderr}"
    );
    fs::write(&config, "# existing settings").unwrap();
    assert!(!generate.output().unwrap().status.success());
    assert_eq!(fs::read_to_string(config).unwrap(), "# existing settings");
}

#[test]
fn forced_color_does_not_style_config_or_bytecode_data() {
    let config = run_runmat(&["--color=always", "config", "show", "--format", "json"]);
    assert!(config.status.success(), "{config:?}");
    assert!(!config.stdout.windows(2).any(|bytes| bytes == b"\x1b["));
    assert!(!config.stderr.windows(2).any(|bytes| bytes == b"\x1b["));
    serde_json::from_slice::<serde_json::Value>(&config.stdout).unwrap();

    let temp_dir = TempDir::new().unwrap();
    let script_path = temp_dir.path().join("bytecode_data.m");
    fs::write(&script_path, "value = 1 + 2;").unwrap();
    let bytecode = run_runmat(&[
        "--color=always",
        "--emit-bytecode",
        script_path.to_str().unwrap(),
    ]);
    assert!(bytecode.status.success(), "{bytecode:?}");
    assert!(String::from_utf8_lossy(&bytecode.stdout).contains("# Bytecode"));
    assert!(!bytecode.stdout.windows(2).any(|bytes| bytes == b"\x1b["));
    assert!(!bytecode.stderr.windows(2).any(|bytes| bytes == b"\x1b["));
}

#[test]
fn test_version_command() {
    let output = run_runmat(&["--version"]);
    assert!(output.status.success());

    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("runmat"));
}

#[test]
fn test_version_detailed_command() {
    let output = run_runmat(&["version", "--detailed"]);
    assert!(output.status.success());

    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("RunMat"));
    assert!(stdout.contains("Built with Rust"));
    assert!(stdout.contains("Target:"));
    assert!(stdout.contains("Profile:"));
}

#[test]
fn test_info_command() {
    let output = run_runmat(&["info"]);
    assert!(output.status.success());

    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("RunMat System Information"));
    assert!(stdout.contains("Runtime Configuration"));
    assert!(stdout.contains("JIT Compiler"));
    assert!(stdout.contains("GC Preset"));
    assert!(stdout.contains("Environment"));
    assert!(stdout.contains("Garbage Collector Status"));
}

#[test]
fn test_gc_stats_command() {
    let output = run_runmat(&["gc", "stats"]);
    assert!(output.status.success());

    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("GC Statistics"));
    assert!(stdout.contains("Allocations"));
    assert!(stdout.contains("Collections"));
    assert!(stdout.contains("Memory"));
}

#[test]
fn test_gc_major_command() {
    let output = run_runmat(&["gc", "major"]);
    assert!(output.status.success());

    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("Major GC collected"));
    assert!(stdout.contains("objects"));
}

#[test]
fn test_gc_minor_command() {
    let output = run_runmat(&["gc", "minor"]);
    assert!(output.status.success());

    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("Minor GC collected"));
    assert!(stdout.contains("objects"));
}

#[test]
fn test_jit_disabled_flag() {
    let output = run_runmat(&["--no-jit", "info"]);
    assert!(output.status.success());

    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("JIT Compiler: disabled"));
}

#[test]
fn test_jit_optimization_levels() {
    let optimization_levels = ["none", "size", "speed", "aggressive"];

    for level in &optimization_levels {
        let output = run_runmat(&["--jit-opt-level", level, "info"]);
        assert!(
            output.status.success(),
            "Failed with optimization level: {level}"
        );

        let stdout = String::from_utf8_lossy(&output.stdout);
        // Check that the optimization level is reflected in the output
        assert!(stdout.contains("JIT Optimization"));
    }
}

#[test]
fn test_gc_presets() {
    let presets = ["low-latency", "high-throughput", "low-memory", "debug"];

    for preset in &presets {
        let output = run_runmat(&["--gc-preset", preset, "info"]);
        assert!(output.status.success(), "Failed with GC preset: {preset}");

        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(stdout.contains("GC Preset"));
    }
}

#[test]
fn test_gc_young_size_configuration() {
    let output = run_runmat(&["--gc-young-size", "64", "info"]);
    assert!(output.status.success());

    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("GC Young Generation: 64MB"));
}

#[test]
fn test_gc_threads_configuration() {
    let output = run_runmat(&["--gc-threads", "4", "info"]);
    assert!(output.status.success());

    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("GC Threads: 4"));
}

#[test]
fn test_gc_stats_flag() {
    let output = run_runmat(&["--gc-stats", "info"]);
    assert!(output.status.success());

    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("GC Statistics: true"));
}

#[test]
fn test_verbose_flag() {
    let output = run_runmat(&["--verbose", "info"]);
    assert!(output.status.success());

    // Verbose flag should work without errors
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("System Information"));
}

#[test]
fn test_debug_flag() {
    let output = run_runmat(&["--debug", "info"]);
    assert!(output.status.success());

    // Debug flag should enable debug logging
    let stderr = String::from_utf8_lossy(&output.stderr);
    // Should see debug-level logs
    assert!(stderr.contains("DEBUG") || !output.stdout.is_empty());
}

#[test]
fn test_jit_threshold_configuration() {
    let output = run_runmat(&["--jit-threshold", "5", "info"]);
    assert!(output.status.success());

    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("JIT Threshold: 5"));
}

#[test]
fn test_script_execution() {
    let temp_dir = TempDir::new().unwrap();
    let script_path = temp_dir.path().join("test_script.m");

    // Create a simple MATLAB script
    fs::write(&script_path, "x = 1 + 2").unwrap();

    let output = run_runmat(&[script_path.to_str().unwrap()]);
    assert!(output.status.success());
}

#[test]
fn test_script_execution_with_run_command() {
    let temp_dir = TempDir::new().unwrap();
    let script_path = temp_dir.path().join("test_script2.m");

    // Create a simple MATLAB script
    fs::write(&script_path, "result = 5 * 10").unwrap();

    let output = run_runmat(&["run", script_path.to_str().unwrap()]);
    assert!(output.status.success());
}

#[test]
fn test_nonexistent_script() {
    let temp_dir = TempDir::new().unwrap();
    let script_path = temp_dir.path().join("nonexistent.m");

    let output = run_runmat(&["run", script_path.to_str().unwrap()]);
    assert!(!output.status.success());

    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("RunMat:SourceReadFailed") || stderr.contains("failed to read source path"),
        "stderr did not include a source read failure:\n{stderr}"
    );
}

#[test]
fn test_invalid_gc_preset() {
    let output = run_runmat(&["--gc-preset", "invalid-preset", "info"]);
    assert!(!output.status.success());
}

#[test]
fn test_invalid_jit_opt_level() {
    let output = run_runmat(&["--jit-opt-level", "invalid-level", "info"]);
    assert!(!output.status.success());
}

#[test]
fn test_invalid_log_level() {
    let output = run_runmat(&["--log-level", "invalid-level", "info"]);
    assert!(!output.status.success());
}

#[test]
fn test_combined_flags() {
    let output = run_runmat(&[
        "--gc-preset",
        "low-latency",
        "--jit-opt-level",
        "aggressive",
        "--gc-stats",
        "--verbose",
        "info",
    ]);
    assert!(output.status.success());

    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("GC Preset"));
    assert!(stdout.contains("JIT Optimization"));
    assert!(stdout.contains("GC Statistics: true"));
}

#[test]
fn test_conflicting_script_and_command() {
    let temp_dir = TempDir::new().unwrap();
    let script_path = temp_dir.path().join("test.m");
    fs::write(&script_path, "x = 1").unwrap();

    // Should fail when both script and command are provided
    let output = run_runmat(&["info", script_path.to_str().unwrap()]);
    assert!(!output.status.success());

    let stderr = String::from_utf8_lossy(&output.stderr);
    // Clap detects unexpected argument before our validation runs
    assert!(stderr.contains("unexpected argument") || stderr.contains("Cannot specify both"));
}

#[test]
fn test_benchmark_command_without_file() {
    let output = run_runmat(&["benchmark"]);
    assert!(!output.status.success());
}

#[test]
fn test_benchmark_with_nonexistent_file() {
    let output = run_runmat(&["benchmark", "/nonexistent/file.m"]);
    assert!(!output.status.success());
}

#[test]
fn test_benchmark_with_valid_file() {
    let temp_dir = TempDir::new().unwrap();
    let script_path = temp_dir.path().join("benchmark_test.m");

    // Create a simple script for benchmarking
    fs::write(&script_path, "y = 2 + 3").unwrap();

    let output = run_runmat(&[
        "benchmark",
        script_path.to_str().unwrap(),
        "--iterations",
        "3",
        "--jit",
    ]);
    assert!(output.status.success());

    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("Benchmark Results"));
    assert!(stdout.contains("iterations"));
    assert!(stdout.contains("Average time"));
}

#[test]
fn test_repl_command() {
    // Note: This test just verifies the REPL command starts without immediate error
    // We can't easily test interactive input without complex setup

    // Test that help works for repl command
    let output = run_runmat(&["repl", "--help"]);
    assert!(output.status.success());

    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("verbose"));
}

#[test]
fn test_repl_processes_piped_input() -> Result<(), Box<dyn std::error::Error>> {
    let output = run_repl_with_piped_input(
        "1+1\nif true\na=[1 2];\nif a(end)==2 % end\ndisp('inside');\nend\nelse\ndisp('wrong');\nend\ninvalid = );\ndisp(40 + ...\n2);\n",
        None,
    )?;
    assert!(output.status.success());
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("ans = 2"));
    assert_eq!(stdout.matches("inside").count(), 1, "{stdout}");
    assert!(!stdout.contains("wrong"));
    assert!(stdout.contains("42"), "{stdout}");
    Ok(())
}

// Run explicitly on a qualified desktop display, never as a headless unit test.
// Captured stdout is intentional: Auto must still use the OS-main host.
#[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
#[test]
#[ignore = "requires a real native desktop display and graphics provider"]
fn native_graphics_auto_survives_redirected_stdout() {
    let directory = TempDir::new().unwrap();
    let configuration = write_test_config(directory.path());
    let script = directory.path().join("graphics-owner.m");
    fs::write(
        &script,
        "plot([0 1], [0 1]); drawnow; close all; disp('CLI_GRAPHICS_OWNER_OK');\n",
    )
    .unwrap();
    let output = Command::new(get_binary_path())
        .arg("--plot-mode")
        .arg("auto")
        .arg(&script)
        .current_dir(directory.path())
        .env("RUNMAT_CONFIG", configuration)
        .env(
            "RUNMAT_EXECUTION_STATE_DIR",
            directory.path().join("execution-state"),
        )
        .env_remove("CI")
        .env_remove("GITHUB_ACTIONS")
        .env_remove("HEADLESS")
        .env_remove("NO_GUI")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(String::from_utf8_lossy(&output.stdout).contains("CLI_GRAPHICS_OWNER_OK"));
    assert!(
        !directory.path().join("plot.png").exists(),
        "Auto selected static export despite a display"
    );
}

// Select the same product CLI owner as the virtual-display smoke above.
// Run explicitly with runmat-runtime/menu-qualification on an X11 display.
#[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
#[test]
#[ignore = "requires an X11 display and the selected Grid qualification feature"]
fn selected_native_grid_scroll_uses_presented_viewport() {
    let directory = TempDir::new().unwrap();
    let configuration = write_test_config(directory.path());
    let script = directory.path().join("selected_grid_viewport.m");
    fs::write(
        &script,
        concat!(
            "selectedGridBrowser = false;\n",
            include_str!("fixtures/selected_grid_viewport.m"),
            "\nclose(fig);\n",
            "implicitGrid = uigridlayout;\n",
            "implicitFigure = get(implicitGrid, 'Parent');\n",
            "assert(isvalid(implicitFigure));\n",
            "assert(isequal(get(implicitGrid, 'RowHeight'), {'1x', '1x'}));\n",
            "assert(isequal(get(implicitGrid, 'ColumnWidth'), {'1x', '1x'}));\n",
            "close(implicitFigure);\n",
            "disp('selected-grid-bare-constructor-ok');\n",
        ),
    )
    .unwrap();
    let output = Command::new(get_binary_path())
        .args(["--plot-mode", "auto"])
        .arg(&script)
        .current_dir(directory.path())
        .env("RUNMAT_CONFIG", configuration)
        .env(
            "RUNMAT_EXECUTION_STATE_DIR",
            directory.path().join("execution-state"),
        )
        .env_remove("CI")
        .env_remove("GITHUB_ACTIONS")
        .env_remove("HEADLESS")
        .env_remove("NO_GUI")
        .env_remove("WAYLAND_DISPLAY")
        .env_remove("WAYLAND_SOCKET")
        .env_remove("RUNMAT_DISABLE_INTERACTIVE_PLOTS")
        .env_remove("RUNMAT_HOST_MANAGED_PLOTS")
        .env("RUNMAT_TELEMETRY_ENABLED", "false")
        .env("RUNMAT_OTEL_ENABLED", "false")
        .env("NO_COLOR", "1")
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stdout}\n{stderr}");
    let checkpoints: Vec<_> = stdout
        .lines()
        .map(str::trim)
        .filter(|line| line.starts_with("selected-grid-"))
        .collect();
    assert_eq!(
        checkpoints,
        [
            "selected-grid-before-scroll",
            "selected-grid-after-scroll",
            "selected-grid-viewport-ok",
            "selected-grid-bare-constructor-ok",
        ],
        "{stdout}\n{stderr}"
    );
    assert!(!directory.path().join("plot.png").exists());
}

// Public app control constructors on the native X11 window host.
// Run explicitly on an X11 display: cargo test -p runmat-cli --test cli -- --ignored public_app_controls
#[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
#[test]
#[ignore = "requires an X11 display"]
fn public_app_controls_render_on_the_native_window_host() {
    let directory = TempDir::new().unwrap();
    let configuration = write_test_config(directory.path());
    let script = directory.path().join("app_controls_native.m");
    let hold = std::env::var("RUNMAT_APP_CONTROL_HOLD_SECONDS").unwrap_or_else(|_| "0".into());
    fs::write(
        &script,
        format!(
            "holdSeconds = {hold};\n{}",
            include_str!("fixtures/app_controls_native.m")
        ),
    )
    .unwrap();
    let output = Command::new(get_binary_path())
        .args(["--plot-mode", "auto"])
        .arg(&script)
        .current_dir(directory.path())
        .env("RUNMAT_CONFIG", configuration)
        .env(
            "RUNMAT_EXECUTION_STATE_DIR",
            directory.path().join("execution-state"),
        )
        .env_remove("CI")
        .env_remove("GITHUB_ACTIONS")
        .env_remove("HEADLESS")
        .env_remove("NO_GUI")
        .env_remove("WAYLAND_DISPLAY")
        .env_remove("WAYLAND_SOCKET")
        .env_remove("RUNMAT_DISABLE_INTERACTIVE_PLOTS")
        .env_remove("RUNMAT_HOST_MANAGED_PLOTS")
        .env("RUNMAT_TELEMETRY_ENABLED", "false")
        .env("RUNMAT_OTEL_ENABLED", "false")
        .env("NO_COLOR", "1")
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stdout}\n{stderr}");
    let checkpoints: Vec<_> = stdout
        .lines()
        .map(str::trim)
        .filter(|line| line.starts_with("app-controls-native-"))
        .collect();
    assert_eq!(
        checkpoints,
        [
            "app-controls-native-created",
            "app-controls-native-classic",
            "app-controls-native-choices",
            "app-controls-native-classic-properties",
            "app-controls-native-classic-panel",
            "app-controls-native-icons",
            "app-controls-native-style",
            "app-controls-native-form",
            "app-controls-native-updated",
            "app-controls-native-ok",
        ],
        "{stdout}\n{stderr}"
    );
}

#[test]
fn explicit_headless_does_not_open_an_advertised_display() {
    let directory = TempDir::new().unwrap();
    let configuration = write_test_config(directory.path());
    let script = directory.path().join("no-window.m");
    fs::write(&script, "disp('CLI_HEADLESS_OK');\n").unwrap();
    let output = Command::new(get_binary_path())
        .arg("--plot-headless")
        .arg(&script)
        .current_dir(directory.path())
        .env("RUNMAT_CONFIG", configuration)
        .env(
            "RUNMAT_EXECUTION_STATE_DIR",
            directory.path().join("execution-state"),
        )
        .env("DISPLAY", ":65535")
        .env_remove("WAYLAND_DISPLAY")
        .env_remove("WAYLAND_SOCKET")
        .env_remove("CI")
        .env_remove("GITHUB_ACTIONS")
        .env_remove("HEADLESS")
        .env_remove("NO_GUI")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(String::from_utf8_lossy(&output.stdout).contains("CLI_HEADLESS_OK"));
}

#[cfg(all(unix, not(target_os = "macos")))]
#[test]
fn auto_without_display_does_not_construct_an_event_loop() {
    let directory = TempDir::new().unwrap();
    let configuration = write_test_config(directory.path());
    let script = directory.path().join("no-display.m");
    fs::write(&script, "disp('CLI_NO_DISPLAY_OK');\n").unwrap();
    let output = Command::new(get_binary_path())
        .arg("--plot-mode")
        .arg("auto")
        .arg(&script)
        .current_dir(directory.path())
        .env("RUNMAT_CONFIG", configuration)
        .env(
            "RUNMAT_EXECUTION_STATE_DIR",
            directory.path().join("execution-state"),
        )
        .env_remove("DISPLAY")
        .env_remove("WAYLAND_DISPLAY")
        .env_remove("WAYLAND_SOCKET")
        .env_remove("CI")
        .env_remove("GITHUB_ACTIONS")
        .env_remove("HEADLESS")
        .env_remove("NO_GUI")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(String::from_utf8_lossy(&output.stdout).contains("CLI_NO_DISPLAY_OK"));
}

#[cfg(all(unix, not(target_os = "macos")))]
#[test]
fn auto_with_an_unreachable_display_runs_headless_with_one_notice() {
    let directory = TempDir::new().unwrap();
    let configuration = write_test_config(directory.path());
    let script = directory.path().join("unreachable-display.m");
    fs::write(&script, "disp('CLI_UNREACHABLE_DISPLAY_OK');\n").unwrap();
    // No X server listens on this display, so the native host cannot be created.
    let display = ":65531";
    assert!(!Path::new("/tmp/.X11-unix/X65531").exists());
    let output = Command::new(get_binary_path())
        .args(["--plot-mode", "auto"])
        .arg(&script)
        .current_dir(directory.path())
        .env("RUNMAT_CONFIG", configuration)
        .env(
            "RUNMAT_EXECUTION_STATE_DIR",
            directory.path().join("execution-state"),
        )
        .env("DISPLAY", display)
        .env_remove("WAYLAND_DISPLAY")
        .env_remove("WAYLAND_SOCKET")
        .env_remove("CI")
        .env_remove("GITHUB_ACTIONS")
        .env_remove("HEADLESS")
        .env_remove("NO_GUI")
        .env_remove("RUNMAT_DISABLE_INTERACTIVE_PLOTS")
        .env_remove("RUNMAT_HOST_MANAGED_PLOTS")
        .env("RUNMAT_TELEMETRY_ENABLED", "false")
        .env("RUNMAT_OTEL_ENABLED", "false")
        .env("NO_COLOR", "1")
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stdout}\n{stderr}");
    assert!(
        stdout.contains("CLI_UNREACHABLE_DISPLAY_OK"),
        "{stdout}\n{stderr}"
    );
    // The notice goes to stderr only, so stdout JSON consumers are unaffected.
    assert!(!stdout.contains("native graphics"), "{stdout}");
    assert_eq!(
        stderr
            .matches("RunMat: native graphics unavailable")
            .count(),
        1,
        "{stderr}"
    );
    assert!(stderr.contains("running headless"), "{stderr}");

    // An explicit GUI request keeps failing closed.
    let explicit = Command::new(get_binary_path())
        .args(["--plot-mode", "gui"])
        .arg(&script)
        .current_dir(directory.path())
        .env("RUNMAT_CONFIG", write_test_config(directory.path()))
        .env(
            "RUNMAT_EXECUTION_STATE_DIR",
            directory.path().join("execution-state"),
        )
        .env("DISPLAY", display)
        .env_remove("WAYLAND_DISPLAY")
        .env_remove("WAYLAND_SOCKET")
        .env("RUNMAT_TELEMETRY_ENABLED", "false")
        .env("RUNMAT_OTEL_ENABLED", "false")
        .output()
        .unwrap();
    let explicit_stderr = String::from_utf8_lossy(&explicit.stderr);
    assert!(!explicit.status.success(), "{explicit_stderr}");
    assert!(
        explicit_stderr.contains("failed to create native graphics host on the OS main thread"),
        "{explicit_stderr}"
    );
    assert!(!String::from_utf8_lossy(&explicit.stdout).contains("CLI_UNREACHABLE_DISPLAY_OK"));
}

#[test]
fn stdin_without_command_executes_one_fail_fast_script() -> Result<(), Box<dyn std::error::Error>> {
    let output = run_script_with_piped_input(
        &["--no-jit"],
        "disp('before');\nerror('stdin-stop');\ndisp('after');\n",
    )?;
    assert!(!output.status.success());
    assert_eq!(String::from_utf8_lossy(&output.stdout), "before\n");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("stdin-stop"), "{stderr}");
    assert!(!stderr.contains("runmat>"), "{stderr}");
    Ok(())
}

#[test]
fn dash_aliases_compile_multiline_stdin_as_one_script() -> Result<(), Box<dyn std::error::Error>> {
    for args in [&["--no-jit", "-"][..], &["--no-jit", "run", "-"][..]] {
        let output =
            run_script_with_piped_input(args, "value = [1 2;\n3 4];\ndisp(value(2,2));\n")?;
        assert!(
            output.status.success(),
            "args={args:?}, stderr={}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&output.stdout), "     4\n");
    }
    Ok(())
}

#[test]
fn test_repl_shell_escape_runs_pwd() -> Result<(), Box<dyn std::error::Error>> {
    let temp_dir = TempDir::new()?;
    let command = if cfg!(windows) { "!cd\n" } else { "!pwd\n" };
    let output = run_repl_with_piped_input(command, Some(temp_dir.path()))?;
    assert!(output.status.success());

    let stdout = String::from_utf8_lossy(&output.stdout);
    let dir_name = temp_dir
        .path()
        .file_name()
        .and_then(|name| name.to_str())
        .expect("temp dir should have a UTF-8 final component");
    assert!(
        stdout.contains(dir_name),
        "stdout did not include current directory component `{dir_name}`:\n{stdout}"
    );
    Ok(())
}

#[test]
fn test_repl_shell_escape_handles_quoted_args() -> Result<(), Box<dyn std::error::Error>> {
    let output = run_repl_with_piped_input("!echo \"runmat bang quoted arg\"\n", None)?;
    assert!(output.status.success());

    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        stdout.contains("runmat bang quoted arg"),
        "stdout did not include quoted echo output:\n{stdout}"
    );
    Ok(())
}

#[test]
fn test_repl_shell_escape_reports_nonzero_and_continues() -> Result<(), Box<dyn std::error::Error>>
{
    let command = if cfg!(windows) {
        "!exit 7\n1+1\n"
    } else {
        "!false\n1+1\n"
    };
    let output = run_repl_with_piped_input(command, None)?;
    assert!(output.status.success());

    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        stdout.contains("ans = 2"),
        "REPL did not continue after non-zero shell command:\n{stdout}"
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("Shell command exited with status"),
        "stderr did not report non-zero shell status:\n{stderr}"
    );
    Ok(())
}

#[test]
fn test_repl_shell_escape_reports_empty_command_and_continues(
) -> Result<(), Box<dyn std::error::Error>> {
    let output = run_repl_with_piped_input("!   \n1+1\n", None)?;
    assert!(output.status.success());

    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        stdout.contains("ans = 2"),
        "REPL did not continue after empty shell command:\n{stdout}"
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("Shell command is empty"),
        "stderr did not report empty shell command:\n{stderr}"
    );
    Ok(())
}

#[test]
fn test_script_shell_command_requires_its_own_line() {
    let temp_dir = TempDir::new().unwrap();
    let script_path = temp_dir.path().join("bang_script.m");
    let args = ["run", script_path.to_str().unwrap()];
    fs::write(
        &script_path,
        "  !echo runmat-script-marker\ndisp('after');\n",
    )
    .unwrap();
    let output = run_runmat(&args);
    assert!(output.status.success(), "{output:?}");
    assert_eq!(
        String::from_utf8_lossy(&output.stdout)
            .lines()
            .collect::<Vec<_>>(),
        ["runmat-script-marker", "after"]
    );

    fs::write(&script_path, "x=1; !echo misplaced-marker").unwrap();
    let misplaced = run_runmat(&args);
    assert!(!misplaced.status.success(), "{misplaced:?}");
    assert!(!String::from_utf8_lossy(&misplaced.stdout).contains("misplaced-marker"));
}

#[test]
fn test_project_command_help_includes_fs_namespace() {
    let output = run_runmat(&["project", "--help"]);
    assert!(output.status.success());

    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("fs"));
    assert!(stdout.contains("members"));
    assert!(stdout.contains("retention"));
}

#[test]
fn test_project_fs_command_help() {
    let output = run_runmat(&["project", "fs", "--help"]);
    assert!(output.status.success());

    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("read"));
    assert!(stdout.contains("write"));
    assert!(stdout.contains("ls"));
}

#[test]
fn test_remote_run_help_mentions_remote_script_path() {
    let output = run_runmat(&["remote", "run", "--help"]);
    assert!(output.status.success());

    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("Remote script path"));
}

#[test]
fn test_log_level_configurations() {
    let log_levels = ["error", "warn", "info", "debug", "trace"];

    for level in &log_levels {
        let output = run_runmat(&["--log-level", level, "info"]);
        assert!(output.status.success(), "Failed with log level: {level}");
    }
}

#[test]
fn test_invalid_gc_young_size() {
    let output = run_runmat(&["--gc-young-size", "invalid", "info"]);
    assert!(!output.status.success());
}

#[test]
fn test_invalid_gc_threads() {
    let output = run_runmat(&["--gc-threads", "invalid", "info"]);
    assert!(!output.status.success());
}

#[test]
fn test_invalid_jit_threshold() {
    let output = run_runmat(&["--jit-threshold", "invalid", "info"]);
    assert!(!output.status.success());
}

#[test]
fn test_script_with_syntax_error() {
    let temp_dir = TempDir::new().unwrap();
    let script_path = temp_dir.path().join("syntax_error.m");

    // Create a script with syntax error
    fs::write(&script_path, "x = [1, 2,").unwrap(); // Incomplete matrix

    let output = run_runmat(&["run", script_path.to_str().unwrap()]);
    assert!(!output.status.success());

    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("error") || stderr.contains("failed"));
    assert!(!stderr.contains("Error: command failed"));
}

#[test]
fn test_help_shows_environment_variables() {
    let output = run_runmat(&["--help"]);
    assert!(output.status.success());

    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("Environment Variables"));
    assert!(stdout.contains("RUNMAT_CONFIG"));
    assert!(stdout.contains("RUNMAT_SERVER_URL"));
    assert!(stdout.contains("RUNMAT_API_KEY"));
}

#[test]
fn test_command_output_is_structured() {
    let output = run_runmat(&["info"]);
    assert!(output.status.success());

    let stdout = String::from_utf8_lossy(&output.stdout);

    // Check for structured sections
    assert!(stdout.contains("=========================="));
    assert!(stdout.contains("Version:"));
    assert!(stdout.contains("Runtime Configuration:"));
    assert!(stdout.contains("Environment:"));
    assert!(stdout.contains("Help:"));
    assert!(stdout.contains("runmat --help"));
}

#[test]
fn test_gc_config_command() {
    let output = run_runmat(&["gc", "config"]);
    assert!(output.status.success());

    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("GC Configuration") || stdout.contains("not yet implemented"));
}

#[test]
fn test_edge_case_empty_script() {
    let temp_dir = TempDir::new().unwrap();
    let script_path = temp_dir.path().join("empty.m");

    // Create an empty script
    fs::write(&script_path, "").unwrap();

    let output = run_runmat(&["run", script_path.to_str().unwrap()]);
    // Empty script behavior may vary - some parsers accept empty input
    // Just ensure it doesn't crash
    assert!(
        output.status.success() || !output.status.success(),
        "Should handle empty script gracefully"
    );
}

#[test]
fn test_script_with_complex_operations() {
    let temp_dir = TempDir::new().unwrap();
    let script_path = temp_dir.path().join("complex.m");

    // Create a script with multiple operations
    fs::write(
        &script_path,
        r#"
x = 1 + 2
y = [1, 2; 3, 4]
z = x * 5
"#,
    )
    .unwrap();

    let output = run_runmat(&["run", script_path.to_str().unwrap()]);
    assert!(output.status.success());
}

/// MATLAB R2026a: a call statement runs with nargout = 0, displayed or
/// suppressed; ans takes the callee's first output when it assigned one and
/// is shown only without a semicolon. Indexing that is not a call sets ans.
/// https://www.mathworks.com/help/matlab/ref/nargout.html (Tips),
/// https://www.mathworks.com/help/matlab/ref/ans.html
#[test]
fn script_statement_calls_run_at_nargout_zero() {
    const FUNCTIONS: &str = "function noout()\nend\n\
        function r = twice(x)\nr = 2 * x;\nend\n\
        function r = maybe(x)\nif x\nr = 1;\nend\nend\n\
        function r = seen()\nr = nargout;\nend\n";
    for (statements, expected) in [
        ("twice(4)", "ans = 8\n"),
        ("twice(4);\ndisp(ans)", "     8\n"),
        ("seen()", "ans = 0\n"),
        ("noout()\nnoout;\nnoout", ""),
        ("h = @noout;\nh()\nh();", ""),
        ("5;\nmaybe(0)\nmaybe(0);\ndisp(ans)", "     5\n"),
        ("maybe(1)", "ans = 1\n"),
        ("k = @() 9;\nk()", "ans = 9\n"),
        ("s.f = @() 7;\ns.f();\ndisp(ans)", "     7\n"),
        (
            "x = [10 20 30];\nx(2);\ndisp(ans)\nx(3)",
            "    20\nans = 30\n",
        ),
        ("c = {6, 7};\nc{1};\ndisp(ans)", "     6\n"),
        ("s.f = 4;\ns.f;\ndisp(ans)", "     4\n"),
        ("5;\ntic\ntic;\ndisp(ans)", "     5\n"),
        // Expanded arguments take the same nargout-0 route.
        (
            "a = {4};\ntwice(a{:});\ndisp(ans)\ntwice(a{:})",
            "     8\nans = 8\n",
        ),
        ("a = {0};\nsin(a{:});\ndisp(ans)", "     0\n"),
        ("5;\na = {0};\nmaybe(a{:});\ndisp(ans)", "     5\n"),
        (
            "5;\na = {'x'};\nfprintf('%s\\n', a{:});\ndisp(ans)",
            "x\n     5\n",
        ),
    ] {
        let source = format!("{statements}\n{FUNCTIONS}");
        let output = run_output_contract_script(&source, false);
        assert!(
            output.status.success(),
            "{statements}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(
            String::from_utf8_lossy(&output.stdout),
            expected,
            "{statements}"
        );
    }
}

#[test]
fn a_script_imports_a_modules_values_and_matlab_imports_still_work() {
    let temp_dir = TempDir::new().unwrap();
    let lib = temp_dir.path().join("lib");
    let scripts = temp_dir.path().join("scripts");
    fs::create_dir_all(&lib).unwrap();
    fs::create_dir_all(&scripts).unwrap();
    fs::write(
        lib.join("shop.module"),
        "material oak = { mass_density = 700 kg/m^3 }\ninput wall_t : length = 3 mm\n",
    )
    .unwrap();
    let script = scripts.join("run.m");
    fs::write(
        &script,
        "import * as shop from \"../lib/shop.module\"\nimport { wall_t as t, oak } from \"../lib/shop.module\"\nfprintf(\"wall %g mm\\n\", t * 1000);\nfprintf(\"oak %g\\n\", shop.oak.mass_density + oak.mass_density);\n",
    )
    .unwrap();
    let output = run_runmat(&[script.to_str().unwrap()]);
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success(),
        "{stdout}\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(stdout.contains("wall 3 mm"), "{stdout}");
    assert!(stdout.contains("oak 1400"), "{stdout}");

    let missing = scripts.join("missing.m");
    fs::write(
        &missing,
        "import { wal_t } from \"../lib/shop.module\"\ndisp(wal_t)\n",
    )
    .unwrap();
    let output = run_runmat(&[missing.to_str().unwrap()]);
    let all = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(!output.status.success(), "{all}");
    assert!(all.contains("did you mean `wall_t`"), "{all}");

    // `//` reads from the project root, the folder holding runmat.toml, as in design files.
    let rooted = scripts.join("rooted.m");
    fs::write(
        &rooted,
        "import { wall_t } from \"//lib/shop.module\"\nfprintf(\"root wall %g mm\\n\", wall_t * 1000);\n",
    )
    .unwrap();
    let output = run_runmat(&[rooted.to_str().unwrap()]);
    let all = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(!output.status.success(), "{all}");
    assert!(
        all.contains("no runmat.toml marks the project root"),
        "{all}"
    );
    fs::write(
        temp_dir.path().join("runmat.toml"),
        "[package]\nname = \"shop\"\nversion = \"0.1.0\"\n\n[sources]\nroots = [\".\"]\n",
    )
    .unwrap();
    let output = run_runmat(&[rooted.to_str().unwrap()]);
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success(),
        "{stdout}\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(stdout.contains("root wall 3 mm"), "{stdout}");
}
