//! `runmat check` on Engineering Model Language files that call MATLAB (`.m`) functions, run as a
//! user runs it: from the folder that holds the design and its functions.

use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};
use tempfile::TempDir;

#[path = "support/local_offline.rs"]
mod local_offline;

/// How long one check may take. The checks below finish in seconds; a check that calls a value
/// function used to spin at full CPU for good.
const LIMIT: Duration = Duration::from_secs(300);

/// Writes `files` into a fresh folder and runs `runmat check <entry>` there, killing it after
/// [`LIMIT`]: whether it passed, and its stdout and stderr.
fn check_in_folder(files: &[(&str, &str)], entry: &str) -> (bool, String) {
    let temp = TempDir::new().unwrap();
    for (path, text) in files {
        let path = temp.path().join(path);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    }
    run_check(temp.path(), entry)
}

fn run_check(folder: &Path, entry: &str) -> (bool, String) {
    let mut command = Command::new(env!("CARGO_BIN_EXE_runmat"));
    local_offline::configure(&mut command, folder);
    command
        .current_dir(folder)
        .args(["check", entry])
        .env_remove("RUNMAT_CONFIG")
        .env("RUNMAT_PACKAGE_CACHE_DIR", folder.join("package-cache"))
        .env("RUNMAT_EXECUTION_STATE_DIR", folder.join("execution-state"))
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = command.spawn().expect("run runmat check");
    let started = Instant::now();
    loop {
        if child.try_wait().unwrap().is_some() {
            break;
        }
        if started.elapsed() > LIMIT {
            let _ = child.kill();
            let _ = child.wait();
            panic!("`runmat check {entry}` took longer than {LIMIT:?}");
        }
        std::thread::sleep(Duration::from_millis(200));
    }
    let output = child.wait_with_output().unwrap();
    let text = format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    (output.status.success(), text)
}

/// The drive shaft of the Interop docs, its diameter from `shaftDiameter.m`.
const SHAFT_PART: &str = r#"part shaft {
    input allowable_shear : pressure = 60 MPa
    input length : length = 120 mm

    let diameter = shaftDiameter(allowable_shear = input.allowable_shear) as m

    sketch section on origin.xy {
        c = circle(center = [0 mm, 0 mm], radius = diameter / 2)
    }
    feature body = extrude(profile = sketch.section, distance = input.length)

    output shaft = { body = feature.body.body, part_number = "SH-040" }
}
"#;

const PROJECT: &str = "[package]\nname = \"eml-check\"\n";

#[test]
fn a_part_whose_value_calls_a_constant_function_checks_within_the_limit() {
    let (ok, out) = check_in_folder(
        &[
            ("shaft.part", SHAFT_PART),
            (
                "shaftDiameter.m",
                "function d = shaftDiameter(allowable_shear)\nd = 0.015;\nend\n",
            ),
            ("runmat.toml", PROJECT),
        ],
        "shaft.part",
    );
    assert!(ok, "{out}");
    assert!(out.contains("0 error"), "{out}");
}

/// The disc cam of "Calling MATLAB from EML": 14 values from its motion law in three `.m` files.
#[test]
fn the_documented_disc_cam_checks_within_the_limit() {
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../runmat-design-tools/tests/fixtures/disc_cam");
    let read = |name: &str| std::fs::read_to_string(fixtures.join(name)).expect(name);
    let files = [
        "disc_cam.part",
        "camBaseRadius.m",
        "camRadius.m",
        "cycloidal.m",
        "runmat.toml",
    ]
    .map(|name| (name, read(name)));
    let files = files
        .iter()
        .map(|(name, text)| (*name, text.as_str()))
        .collect::<Vec<_>>();
    let (ok, out) = check_in_folder(&files, "disc_cam.part");
    assert!(ok, "{out}");
    assert!(out.contains("0 error"), "{out}");
}

/// A folder that also holds a script beside the value function: the script stays out of the
/// call ("MIR end expression is not enclosed by a contextual index component" before).
#[test]
fn a_value_function_beside_a_script_checks() {
    let (ok, out) = check_in_folder(
        &[
            ("shaft.part", SHAFT_PART),
            (
                "shaftDiameter.m",
                "function d = shaftDiameter(allowable_shear)\nd = (16 * 40 / (pi * allowable_shear))^(1/3);\nend\n",
            ),
            ("try.m", "d = shaftDiameter(60e6)\n"),
            ("runmat.toml", PROJECT),
        ],
        "shaft.part",
    );
    assert!(ok, "{out}");
    assert!(out.contains("0 error"), "{out}");
}

/// A study with no `runmat.toml` imports a generator from its own folder, as MATLAB's current
/// folder rule finds it.
#[test]
fn a_study_outside_a_project_imports_a_generator_from_its_folder() {
    let (ok, out) = check_in_folder(
        &[
            (
                "shaker.fea",
                r#"import { shakerForce } from "./shakerForce.m"

model shaker_test {
    signal shaker : force over time {
        generated by shakerForce {
            arguments {
                peak = 2 kN
            }
            sample from 0 s to 1 s at 1 kHz
            interpolation = linear
            extrapolation = reject
            tolerance = 1e-3 N
        }
    }
}
"#,
            ),
            (
                "shakerForce.m",
                "function force = shakerForce(time, peak)\n  arguments\n      time (:,1) double\n      peak (1,1) double\n  end\n  force = peak .* sin(2 * pi * 5 .* time);\nend\n",
            ),
        ],
        "shaker.fea",
    );
    assert!(!out.contains("function_analysis_unavailable"), "{out}");
    assert!(ok, "{out}");
}
