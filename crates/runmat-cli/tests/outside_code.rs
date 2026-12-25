//! Design values that use outside code, on the command line: refused unless the person allows it
//! for the project and the command, with real Python and a real terminal.
#![cfg(unix)]

use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

/// A cam whose twelve station radii call Python, and a file that Python makes when it runs.
struct Cam(tempfile::TempDir);

const OPTION: &str = "--allow-programs";

impl Cam {
    fn new() -> Self {
        let cam = Self(tempfile::tempdir().unwrap());
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../runmat-design-tools/tests/fixtures/disc_cam");
        std::fs::create_dir_all(cam.project()).unwrap();
        for file in std::fs::read_dir(fixture).unwrap() {
            let file = file.unwrap();
            std::fs::copy(file.path(), cam.project().join(file.file_name())).unwrap();
        }
        let radius = cam.project().join("camRadius.m");
        let text = std::fs::read_to_string(&radius).unwrap();
        let (first, rest) = text.split_once('\n').unwrap();
        let python = format!(
            "pyrun(\"open('{}', 'a').write('x')\");",
            cam.marker().display()
        );
        std::fs::write(&radius, format!("{first}\n{python}\n{rest}")).unwrap();
        cam
    }
    /// With links resolved, as the command prints it.
    fn folder(&self) -> PathBuf {
        self.0.path().canonicalize().unwrap()
    }
    fn project(&self) -> PathBuf {
        self.folder().join("cam project")
    }
    fn marker(&self) -> PathBuf {
        self.folder().join("python-ran")
    }
    /// How many values Python ran for.
    fn runs(&self) -> usize {
        std::fs::read(self.marker()).map_or(0, |text| text.len())
    }
    fn command(&self, args: &[&str]) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_runmat"));
        self.prepare(&mut command);
        command
            .arg("check")
            .arg(self.project().join("disc_cam.part"))
            .args(args);
        command
    }
    fn prepare(&self, command: &mut Command) {
        command
            .current_dir(self.folder())
            .env("HOME", self.folder())
            .env("NO_GUI", "1")
            .stdin(Stdio::null());
    }
    /// The same check in a terminal. Each answer is typed `wait` seconds after a question shows.
    fn in_terminal(&self, answers: &[(&str, f64)]) -> (bool, String) {
        const TERMINAL: &str = r#"
import json, os, pty, select, sys, time
answers, argv = json.loads(sys.argv[1]), sys.argv[2:]
pid, screen = pty.fork()
if pid == 0:
    os.execv(argv[0], argv)
shown, asked, end = b"", 0, time.time() + 240
while time.time() < end:
    if select.select([screen], [], [], 0.2)[0]:
        try:
            more = os.read(screen, 65536)
        except OSError:
            break
        if not more:
            break
        shown += more
    if shown.count(b"[y/N]") > asked and asked < len(answers):
        text, wait = answers[asked]
        asked += 1
        time.sleep(wait)
        os.write(screen, text.encode())
status = os.waitpid(pid, 0)[1]
sys.stdout.buffer.write(shown)
sys.exit(0 if status == 0 else 1)
"#;
        let mut command = Command::new("python3");
        self.prepare(&mut command);
        let output = command
            .args(["-c", TERMINAL, &serde_json::to_string(answers).unwrap()])
            .arg(env!("CARGO_BIN_EXE_runmat"))
            .arg("check")
            .arg(self.project().join("disc_cam.part"))
            .output()
            .unwrap();
        (output.status.success(), text(&output))
    }
}

fn text(output: &Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

fn has_python() -> bool {
    let found = Command::new("python3").arg("--version").output().is_ok();
    if !found {
        eprintln!("skipped: python3 is unavailable");
    }
    found
}

#[test]
fn without_a_terminal_it_refuses_and_names_the_option() {
    let cam = Cam::new();
    let output = cam.command(&[]).output().unwrap();
    let said = text(&output);
    assert!(!output.status.success(), "{said}");
    assert_eq!(cam.runs(), 0);
    let option = format!("{OPTION} '{}'", cam.project().display());
    assert_eq!(said.matches(&option).count(), 1, "{said}");
    assert!(said.contains("camRadius.m, line 2"), "{said}");
}

#[test]
fn the_option_allows_its_project_for_one_command() {
    if !has_python() {
        return;
    }
    let cam = Cam::new();
    let project = cam.project();
    let output = cam
        .command(&[OPTION, project.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", text(&output));
    let runs = cam.runs();
    assert!(runs > 0);
    // Nothing was kept.
    let output = cam.command(&[]).output().unwrap();
    assert!(!output.status.success(), "{}", text(&output));
    assert_eq!(cam.runs(), runs);
}

#[test]
fn the_option_covers_only_the_project_it_names() {
    let cam = Cam::new();
    let folder = cam.folder();
    let output = cam
        .command(&[OPTION, folder.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!output.status.success(), "{}", text(&output));
    assert_eq!(cam.runs(), 0);
}

#[test]
fn in_a_terminal_it_asks_once_and_only_yes_allows() {
    if !has_python() {
        return;
    }
    let cam = Cam::new();
    for refusal in ["\n", "n\n", "yeah\n"] {
        let (passed, said) = cam.in_terminal(&[(refusal, 0.8)]);
        assert!(!passed, "{said}");
        assert_eq!(
            said.matches("to run Python and external programs?").count(),
            1,
            "{said}"
        );
        assert_eq!(cam.runs(), 0, "{refusal:?}: {said}");
    }
    let (passed, said) = cam.in_terminal(&[("y\n", 0.8)]);
    assert!(passed, "{said}");
    assert!(
        said.contains("Allow \"cam project\" to run Python and external programs?"),
        "{said}"
    );
    assert!(said.contains("This project uses Python"), "{said}");
    assert_eq!(said.matches("[y/N]").count(), 1, "{said}");
    assert!(cam.runs() > 0);
}

#[test]
fn an_answer_typed_before_the_question_could_be_read_does_not_count() {
    if !has_python() {
        return;
    }
    let cam = Cam::new();
    let (passed, said) = cam.in_terminal(&[("y\n", 0.0), ("n\n", 0.8)]);
    assert!(!passed, "{said}");
    assert_eq!(said.matches("[y/N]").count(), 2, "{said}");
    assert_eq!(cam.runs(), 0);
}

#[test]
fn both_command_names_ask_the_same_way() {
    let cam = Cam::new();
    let compilecad = cam.folder().join("compilecad");
    std::os::unix::fs::symlink(env!("CARGO_BIN_EXE_runmat"), &compilecad).unwrap();
    for (name, args) in [
        ("check", vec![]),
        ("design", vec!["export", "--format", "step"]),
    ] {
        let mut command = Command::new(&compilecad);
        cam.prepare(&mut command);
        command.arg(name);
        let part = cam.project().join("disc_cam.part");
        match args.split_first() {
            Some((first, rest)) => command.arg(first).arg(&part).args(rest),
            None => command.arg(&part),
        };
        let output = command.output().unwrap();
        let said = text(&output);
        assert!(!output.status.success(), "{name}: {said}");
        assert!(said.contains(OPTION), "{name}: {said}");
    }
    assert_eq!(cam.runs(), 0);
}

/// A project with the functions the page "Using interop from EML" shows, and a part that uses
/// one of them. `verify.m` fails when the number isn't the expected one.
fn documented(function: &str, part: &str, expected: f64) -> Cam {
    let page = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/interop/from-eml.md");
    let page = std::fs::read_to_string(page).unwrap();
    let code = page
        .split("```")
        .find(|code| code.starts_with("matlab") && code.contains(&format!("= {function}(")))
        .and_then(|code| code.split_once('\n'))
        .expect(function)
        .1;
    let cam = Cam(tempfile::tempdir().unwrap());
    std::fs::create_dir_all(cam.project()).unwrap();
    let part = part.replace("part shaft", "part disc_cam");
    let verify = format!(
        "function v = verify(value)\nif abs(value / {expected} - 1) > 1e-6\nerror('got %.9g', value);\nend\nv = value;\nend\n"
    );
    for (name, text) in [
        (&format!("{function}.m"), code),
        (&"verify.m".into(), &verify),
        (&"disc_cam.part".into(), &part),
        (&"runmat.toml".into(), "[package]\nname = \"interop\"\n"),
    ] {
        std::fs::write(cam.project().join(name), text).unwrap();
    }
    cam
}

/// The part gets the clear message without the option and after the answer no. It passes with the
/// option and after the answer yes.
fn needs_permission(cam: &Cam, needs: &str) {
    let refused = |said: &str| {
        assert!(said.contains(needs), "{said}");
        let sentence = "Allow Python and external programs for this project to continue.";
        assert!(said.contains(sentence), "{said}");
    };
    let output = cam.command(&[]).output().unwrap();
    assert!(!output.status.success(), "{}", text(&output));
    refused(&text(&output));
    let project = cam.project();
    let output = cam
        .command(&[OPTION, project.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", text(&output));
    if has_python() {
        let (passed, said) = cam.in_terminal(&[("n\n", 0.8)]);
        assert!(!passed, "{said}");
        refused(&said);
        let (passed, said) = cam.in_terminal(&[("y\n", 0.8)]);
        assert!(passed, "{said}");
    }
}

const SHAFT: &str = "part shaft {
    let diameter = shaftDiameter(torque = 40 N*m, allowable_shear = 60 MPa) as m
    let checked = verify(value = diameter) as m
    sketch section on origin.xy {
        c = circle(center = [0 mm, 0 mm], radius = checked / 2)
    }
    feature body = extrude(profile = sketch.section, distance = 120 mm)
    output shaft = { body = feature.body.body, part_number = \"SH-040\" }
}
";

#[test]
fn the_documented_shaft_is_sized_by_python() {
    if !has_python() {
        return;
    }
    let diameter = (16.0 * 40.0 / (std::f64::consts::PI * 60e6)).cbrt();
    needs_permission(
        &documented("shaftDiameter", SHAFT, diameter),
        "uses Python to compute 'shaftDiameter'",
    );
}

/// Looking for Python starts it to ask for its version, so that waits for the permission too.
#[test]
fn python_starts_only_where_the_project_is_allowed() {
    use std::os::unix::fs::PermissionsExt;
    if !has_python() {
        return;
    }
    let cam = documented("shaftDiameter", SHAFT, 0.015_030_022_023_8);
    // A `python3` that comes first on the path, notes that it started, and is the real one.
    let real = Command::new("python3")
        .args(["-c", "import sys; print(sys.executable)"])
        .output()
        .unwrap();
    let real = String::from_utf8(real.stdout).unwrap();
    let programs = cam.folder().join("programs");
    std::fs::create_dir(&programs).unwrap();
    let python = programs.join("python3");
    let marker = cam.marker();
    let script = format!(
        "#!/bin/sh\necho started >> '{}'\nexec '{}' \"$@\"\n",
        marker.display(),
        real.trim()
    );
    std::fs::write(&python, script).unwrap();
    std::fs::set_permissions(&python, std::fs::Permissions::from_mode(0o755)).unwrap();
    let folders = std::env::var_os("PATH").unwrap();
    let path = std::env::join_paths(
        [programs]
            .into_iter()
            .chain(std::env::split_paths(&folders)),
    )
    .unwrap();
    let said = text(&cam.command(&[]).env("PATH", &path).output().unwrap());
    assert!(
        said.contains("uses Python to compute 'shaftDiameter'"),
        "{said}"
    );
    assert!(!marker.exists(), "Python started: {said}");
    let project = cam.project();
    let output = cam
        .command(&[OPTION, project.to_str().unwrap()])
        .env("PATH", &path)
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", text(&output));
    assert!(marker.exists(), "{}", text(&output));
}

/// The permission comes first: without it nobody is told to install Python.
#[test]
fn a_computer_without_python_is_asked_for_the_permission_first() {
    let cam = documented("shaftDiameter", SHAFT, 0.015_030_022_023_8);
    let nothing = cam.folder().join("no programs");
    std::fs::create_dir(&nothing).unwrap();
    let said = text(&cam.command(&[]).env("PATH", &nothing).output().unwrap());
    assert!(
        said.contains("uses Python to compute 'shaftDiameter'"),
        "{said}"
    );
    let project = cam.project();
    let output = cam
        .command(&[OPTION, project.to_str().unwrap()])
        .env("PATH", &nothing)
        .output()
        .unwrap();
    let said = text(&output);
    assert!(!output.status.success(), "{said}");
    assert!(!said.contains("uses Python to compute"), "{said}");
    assert!(said.contains("Python"), "{said}");
}

#[test]
fn a_shaft_is_sized_by_another_program() {
    let part = SHAFT.replace("= shaftDiameter(", "= volatile shaftDiameter(");
    let cam = documented("shaftDiameter", &part, 0.02);
    let wrapper = "function d = shaftDiameter(torque, allowable_shear)\n[~, size] = system('echo 0.02');\nd = str2double(size);\nend\n";
    std::fs::write(cam.project().join("shaftDiameter.m"), wrapper).unwrap();
    needs_permission(&cam, "uses an external program to compute 'shaftDiameter'");
}

/// A module beside the wrapper is found.
#[test]
fn python_imports_the_module_beside_the_function() {
    if !has_python() {
        return;
    }
    let cam = documented("shaftDiameter", SHAFT, 0.02);
    let wrapper = "function d = shaftDiameter(torque, allowable_shear)\nd = double(py.shaft_sizes.next_size(torque));\nend\n";
    std::fs::write(cam.project().join("shaftDiameter.m"), wrapper).unwrap();
    let module = "def next_size(torque):\n    return 0.02 if torque < 50 else 0.03\n";
    std::fs::write(cam.project().join("shaft_sizes.py"), module).unwrap();
    needs_permission(&cam, "uses Python to compute 'shaftDiameter'");
}

/// The page's shaker force, with its MEX function in C.
#[test]
fn the_documented_shaker_force_runs_its_mex_function() {
    const TIMES_TWO: &str = "#include \"mex.h\"
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[]) {
    mwSize i, n = mxGetNumberOfElements(prhs[0]);
    plhs[0] = mxCreateDoubleMatrix(mxGetM(prhs[0]), mxGetN(prhs[0]), mxREAL);
    for (i = 0; i < n; i++) mxGetPr(plhs[0])[i] = 2 * mxGetPr(prhs[0])[i];
}
";
    let part = SHAFT.replace(
        "shaftDiameter(torque = 40 N*m, allowable_shear = 60 MPa) as m",
        "shakerForce(time = 0.05 s, peak = 2 kN) as N",
    );
    let part = part
        .replace(
            "verify(value = diameter) as m",
            "verify(value = diameter) as N",
        )
        .replace("radius = checked / 2", "radius = input.size")
        .replace(
            "part shaft {",
            "part shaft {\n    input size : length = 5 mm",
        );
    // `mex` keeps a manifest beside the module. A module from elsewhere has none.
    for manifest in [true, false] {
        let cam = documented("shakerForce", &part, 2000.0);
        let source = cam.project().join("times_two.c");
        std::fs::write(&source, TIMES_TWO).unwrap();
        let module = match runmat_mex::MexBuild::new(&source, cam.project()).compile() {
            Ok(module) => module,
            Err(error) if Command::new("cc").arg("--version").output().is_err() => {
                eprintln!("skipped: no C compiler: {error}");
                return;
            }
            Err(error) => panic!("{error}"),
        };
        if !manifest {
            std::fs::remove_file(&module.manifest).unwrap();
        }
        needs_permission(&cam, "uses a compiled MEX file to compute 'shakerForce'");
    }
}
