//! A part whose profile comes from `.m` functions, run in a native RunMat session: the disc cam
//! (tests/fixtures/disc_cam) sizes its base circle and its station radii from its motion law.
#![cfg(feature = "m-values")]

use runmat_design_tools::inspect::m_values::call_with_m_values;
use runmat_design_tools::workspace::source_path;
use runmat_design_tools::Files;
use serde_json::json;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

fn files() -> Files {
    [
        (
            "disc_cam.part",
            include_str!("fixtures/disc_cam/disc_cam.part"),
        ),
        (
            "camBaseRadius.m",
            include_str!("fixtures/disc_cam/camBaseRadius.m"),
        ),
        ("camRadius.m", include_str!("fixtures/disc_cam/camRadius.m")),
        ("cycloidal.m", include_str!("fixtures/disc_cam/cycloidal.m")),
        ("runmat.toml", include_str!("fixtures/disc_cam/runmat.toml")),
    ]
    .into_iter()
    .map(|(p, t)| (format!("/cam/{p}"), t.to_string()))
    .collect()
}

/// The cam's motion law, written again here: the area inside its pitch curve,
/// ½∮r(θ)² dθ, integrated finely.
fn motion_law_area(lift: f64) -> f64 {
    let (rise, dwell, pa) = (150f64.to_radians(), 30f64.to_radians(), 30f64.to_radians());
    let base = (2.0 * lift / rise) / pa.tan() - lift / 2.0;
    let cyc = |u: f64| u - (2.0 * std::f64::consts::PI * u).sin() / (2.0 * std::f64::consts::PI);
    let r = |t: f64| {
        base + if t < rise {
            cyc(t / rise) * lift
        } else if t < rise + dwell {
            lift
        } else if t < 2.0 * rise + dwell {
            (1.0 - cyc((t - rise - dwell) / rise)) * lift
        } else {
            0.0
        }
    };
    let n = 20_000;
    let dt = 2.0 * std::f64::consts::PI / n as f64;
    (0..n).map(|i| 0.5 * r(i as f64 * dt).powi(2) * dt).sum()
}

#[test]
fn the_disc_cam_regenerates_from_its_motion_law() {
    let files = files();
    let mut volumes = Vec::new();
    for lift in [8.0, 10.0] {
        let out = call_with_m_values(
            "design.inspect",
            json!({ "path": "/cam/disc_cam.part", "sections": ["mass"], "set": { "lift": format!("{lift} mm") } }),
            &files,
        )
        .unwrap_or_else(|e| panic!("{e:?}"));
        let v = out["sections"]["mass"]["volume_mm3"]
            .as_f64()
            .unwrap_or_else(|| panic!("{out}"));
        // The spline through 12 stations follows the motion law's pitch curve to within 5% in area
        // (it is 3.2% over at 8 mm of lift); a wrong base radius or lift is off by far more.
        let law = motion_law_area(lift * 1e-3) * 1e6 * 10.0;
        assert!(
            (v - law).abs() < 0.05 * law,
            "lift {lift} mm: volume {v} mm³, motion-law prism {law} mm³"
        );
        volumes.push(v);
    }
    assert!(volumes[1] > volumes[0]);
}

/// The io circuit with one component's value from `rcResistor.m` (PCB-38).
fn circuit_files() -> Files {
    const CALL: &str = "rcResistor(fc = 160 Hz, c = 100 nF) as ohm";
    let projects = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../runmat-circuit/tests/projects/io"
    );
    let read = |name: &str| std::fs::read_to_string(format!("{projects}/{name}")).expect(name);
    let circuit = read("io.circuit").replacen(
        "component RS : \"R0402-10K\"",
        &format!("component RS : \"R0402-10K\" = {{ value = {CALL} }}"),
        1,
    );
    assert!(circuit.contains(CALL), "the fixture has component RS");
    [
        ("io.circuit", circuit),
        ("io.circuit.layout", read("io.circuit.layout")),
        ("io.circuit.lock", read("io.circuit.lock")),
        (
            "rcResistor.m",
            "function r = rcResistor(fc, c)\n    r = 1 / (2 * pi * fc * c);\nend\n".to_owned(),
        ),
    ]
    .into_iter()
    .map(|(p, t)| (format!("/p/{p}"), t))
    .collect()
}

#[test]
fn the_circuit_checks_run_a_components_m_value_natively() {
    use runmat_circuit::runtime::values::PENDING_VALUES;
    use runmat_design_tools::ci::check_circuit;
    use runmat_design_tools::circuit_values::circuit_options;
    use runmat_design_tools::inspect::m_values::with_m_values;
    use runmat_language::m_calls::TableResult;
    let files = circuit_files();
    let pending = |c: &runmat_design_tools::ci::CircuitCheck| {
        c.findings
            .iter()
            .any(|f| f.message.contains(PENDING_VALUES))
    };
    // Without a runtime the value waits for one.
    let bare = check_circuit("/p/io.circuit", &files, false).expect("check");
    assert!(pending(&bare), "{:?}", bare.findings);
    // With one, the call runs and the checks see the value.
    let ran =
        with_m_values(&files, || check_circuit("/p/io.circuit", &files, false)).expect("check");
    assert!(!pending(&ran), "{:?}", ran.findings);
    assert!(
        ran.findings
            .iter()
            .all(|f| f.check != "compile" || f.severity != "error"),
        "{:?}",
        ran.findings
    );
    let options = with_m_values(&files, || {
        circuit_options("/p/io.circuit", &files["/p/io.circuit"], &files)
    });
    let r = 1.0 / (2.0 * std::f64::consts::PI * 160.0 * 100e-9);
    let values: Vec<&TableResult> = options.values.values().collect();
    assert_eq!(values.len(), 1);
    match values[0] {
        TableResult::Values(v) => assert!((v[0] - r).abs() < 1e-6 * r, "{v:?}"),
        other => panic!("{other:?}"),
    }
}

/// `runmat check` on a circuit whose component value calls `.m` code: the call runs,
/// so the check goes on past the compile (ERC and design review run) with no value waiting.
#[test]
fn runmat_check_runs_a_circuits_m_values() {
    let dir = std::env::temp_dir().join(format!("runmat-design-circuit-m-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for (path, text) in circuit_files() {
        std::fs::write(dir.join(path.trim_start_matches("/p/")), text).unwrap();
    }
    let (_, out, _) = runmat_cli(&[
        "check".into(),
        "--json".into(),
        "--no-simulate".into(),
        dir.join("io.circuit").to_string_lossy().into_owned(),
    ]);
    let report = String::from_utf8_lossy(&out);
    assert!(
        !report.contains(runmat_circuit::runtime::values::PENDING_VALUES),
        "{report}"
    );
    let reports: serde_json::Value =
        serde_json::from_str(&report).unwrap_or_else(|e| panic!("{e}: {report}"));
    let ran = reports[0]["ran"].as_array().cloned().unwrap_or_default();
    assert!(
        ran.iter().any(|r| r == "erc"),
        "the checks past the compile ran: {ran:?}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// The RC filter fixture (tests/fixtures/rc_filter): R1's value comes from rcResistor.m, and
/// the simulated corner lands where the function sized it.
#[test]
fn the_rc_filter_corner_lands_where_its_m_function_sized_the_resistor() {
    let files: Files = [
        (
            "lowpass.circuit",
            include_str!("fixtures/rc_filter/lowpass.circuit"),
        ),
        (
            "rcResistor.m",
            include_str!("fixtures/rc_filter/rcResistor.m"),
        ),
        (
            "runmat.toml",
            include_str!("fixtures/rc_filter/runmat.toml"),
        ),
    ]
    .into_iter()
    .map(|(p, t)| (format!("/rc/{p}"), t.to_string()))
    .collect();
    let check = call_with_m_values(
        "design.check",
        json!({ "path": "/rc/lowpass.circuit" }),
        &files,
    )
    .expect("check");
    assert_eq!(check["errors"], json!(0), "{check}");
    let out = call_with_m_values(
        "design.simulate",
        json!({ "path": "/rc/lowpass.circuit", "simulation": "corner" }),
        &files,
    )
    .expect("simulate");
    let f3db = out["measures"]
        .as_array()
        .and_then(|m| m.iter().find(|m| m["name"] == "f3db"))
        .cloned()
        .unwrap_or_default();
    // 1/(2π·R·C) with R from rcResistor.m is the 160 Hz it was sized for; the part's own
    // 10 kΩ would put the corner at 159.15 Hz.
    let corner = f3db["value"].as_f64().unwrap_or_else(|| panic!("{out}"));
    assert!((corner - 160.0).abs() < 0.2, "corner {corner} Hz");
    assert_eq!(f3db["pass"], json!(true));
}

/// Runs `runmat check …` or `runmat design …` in-process: whether it succeeded, its stdout and
/// its stderr.
fn runmat_cli(args: &[String]) -> (bool, Vec<u8>, Vec<u8>) {
    use runmat_design_tools::cli::{check, design, Io};
    let (mut out, mut err) = (Vec::new(), Vec::new());
    let code = {
        let mut io = Io {
            out: &mut out,
            err: &mut err,
        };
        if args.first().map(String::as_str) == Some("check") {
            check(&args[1..], &mut io)
        } else {
            design(args, &mut io)
        }
    };
    (code == std::process::ExitCode::SUCCESS, out, err)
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

/// A value function in a folder that also holds a script (`try.m`) and functions written
/// without a closing `end`: only function files join the call, and each closes where it should
/// (the script used to add a stray `end`: "MIR end expression is not enclosed …").
#[test]
fn a_value_function_ignores_scripts_and_closes_unended_functions() {
    let files: Files = [
        ("shaft.part", SHAFT_PART),
        (
            "shaftDiameter.m",
            "function d = shaftDiameter(allowable_shear)\n% Solid shaft for 40 N*m (SI).\nd = cubeRoot(16 * 40 / (pi * allowable_shear));\n\nfunction y = cubeRoot(x)\nif x < 0\n    y = -((-x)^(1/3));\nelse\n    y = x^(1/3);\nend\n",
        ),
        ("try.m", "d = shaftDiameter(60e6)\n"),
        ("runmat.toml", "[package]\nname = \"shaft\"\n"),
    ]
    .into_iter()
    .map(|(p, t)| (format!("/shaft/{p}"), t.to_string()))
    .collect();
    let out = call_with_m_values(
        "design.inspect",
        json!({ "path": "/shaft/shaft.part", "sections": ["mass"] }),
        &files,
    )
    .unwrap_or_else(|e| panic!("{e:?}"));
    // A 15 mm by 120 mm cylinder: (16 * 40 / (pi * 60e6))^(1/3) = 15.03 mm.
    let d = (16.0 * 40.0 / (std::f64::consts::PI * 60e6)).cbrt() * 1e3;
    let expected = std::f64::consts::PI * d * d / 4.0 * 120.0;
    let v = out["sections"]["mass"]["volume_mm3"]
        .as_f64()
        .unwrap_or_else(|| panic!("{out}"));
    // The test kernel measures volume on a voxel grid: the cylinder reads 1.9% over. A wrong
    // diameter (a default or a unit slip in the call) is off by far more.
    assert!((v - expected).abs() < 0.03 * expected, "{v} vs {expected}");
}

/// The error of a part's value `size`, computed by a function with `body`, if there is one. The
/// project's files have the names the command line gives them.
fn size_error(how: &str, body: &str) -> Option<String> {
    let temp = std::env::temp_dir().canonicalize().unwrap();
    size_error_in(&temp, how, body)
}

/// [`size_error`] for a project in the folder `temp`, written as the caller writes it.
fn size_error_in(temp: &Path, how: &str, body: &str) -> Option<String> {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let root = temp.join(format!(
        "runmat-size-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&root).unwrap();
    let part = format!("part p {{\n    let size = {how}size() as mm\n}}\n");
    let function = format!("function v = size()\n{body}\nend\n");
    let files: Files = [
        ("runmat.toml", String::new()),
        ("wind.txt", "3\n".into()),
        ("p.part", part),
        ("size.m", function),
    ]
    .into_iter()
    .map(|(name, text)| {
        let path = root.join(name);
        std::fs::write(&path, &text).unwrap();
        (source_path(&path), text)
    })
    .collect();
    let path = source_path(&root.join("p.part"));
    let check = call_with_m_values("design.check", json!({ "path": path }), &files).unwrap();
    std::fs::remove_dir_all(&root).unwrap();
    let errors = check["diagnostics"].as_array().unwrap();
    errors.iter().find(|e| e["subject"] == "let.size").map(|e| {
        let message = e["message"].as_str().unwrap();
        // Windows starts a resolved path with `\\?\`. People don't read that.
        assert!(!message.contains("//?/"), "{message}");
        assert!(!message.contains(r"\\?\"), "{message}");
        let shown = runmat_filesystem::ordinary_host_path(&root);
        message.replace(&source_path(&shown), "")
    })
}

#[test]
fn what_a_value_can_never_use_is_refused_the_same_marked_volatile_or_not() {
    for (body, says) in [
        (
            "v = numel(getenv('HOME'));",
            "'getenv' depends on the computer",
        ),
        ("v = 3; save('out.mat', 'v');", "'save' can change files"),
        ("v = fwrite(1, 3);", "'fwrite' can change files"),
        (
            "v = webread('http://127.0.0.1:9/');",
            "'webread' uses the network",
        ),
        ("websave('a', 'http://127.0.0.1:9/'); v = 1;", "'websave'"),
        ("v = input('');", "'input' uses a window or asks a person"),
    ] {
        let plain = size_error("", body).expect(body);
        assert!(plain.contains(says), "{body} -> {plain}");
        assert!(plain.contains("size.m:2: "), "{body} -> {plain}");
        assert!(!plain.contains("volatile"), "{body} -> {plain}");
        assert_eq!(size_error("volatile ", body).as_ref(), Some(&plain));
    }
}

#[test]
fn what_a_value_can_use_only_when_marked_volatile_says_so() {
    for (body, builtin) in [
        (
            "f = fopen('wind.txt', 'r'); v = str2double(fgetl(f)); fclose(f);",
            "`fopen` (file access)",
        ),
        (
            "v = sum(readmatrix('wind.txt'));",
            "`readmatrix` (file access)",
        ),
        ("v = 1 + rand;", "`rand` (unseeded randomness)"),
    ] {
        let plain = size_error("", body).expect(body);
        assert!(plain.contains(builtin), "{body} -> {plain}");
        assert!(plain.contains("mark the use `volatile`"), "{plain}");
        assert_eq!(size_error("volatile ", body), None, "{body}");
    }
    // A person can allow programs for the project.
    let plain = size_error("", "v = system('true');").unwrap();
    assert!(plain.contains("mark the use `volatile`"), "{plain}");
}

/// On Windows the command line resolves a file to `\\?\C:\p`, and a study can name it `C:\p`. A
/// function beside the part is found under both, and so is a file it reads.
#[test]
fn a_function_beside_the_part_reads_a_file_however_the_folder_is_written() {
    let plain = std::env::temp_dir();
    let resolved = plain.canonicalize().unwrap();
    for temp in [plain, resolved] {
        let read = "v = sum(readmatrix('wind.txt'));";
        assert_eq!(size_error_in(&temp, "volatile ", read), None, "{temp:?}");
        let wrong = "assert(sum(readmatrix('wind.txt')) == 4); v = 3;";
        let error = size_error_in(&temp, "volatile ", wrong).expect("the file holds a 3");
        assert!(error.contains("size.m:2: "), "{temp:?}: {error}");
        let missing = "v = sum(readmatrix('calm.txt'));";
        let error = size_error_in(&temp, "volatile ", missing).expect("there is no such file");
        assert!(error.contains("RunMat looked for "), "{temp:?}: {error}");
    }
}

/// The list a compile without the runtime goes by, against the session that runs the values.
#[test]
fn the_effects_no_value_can_have_are_the_ones_the_session_refuses() {
    use runmat_language::m_calls::{EFFECTFUL, NEVER_IN_A_DESIGN_VALUE};
    use runmat_runtime::context::computation_only::{admits_builtin, outside_code_kind};
    let refused: Vec<&str> = EFFECTFUL
        .iter()
        .map(|(builtin, _)| *builtin)
        .filter(|builtin| !admits_builtin(builtin) && outside_code_kind(builtin).is_none())
        .collect();
    assert_eq!(refused, NEVER_IN_A_DESIGN_VALUE);
}
