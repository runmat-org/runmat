//! A study in a folder of its project uses the `.m` functions beside it: a signal, a shape and an
//! assessment. Functions with the same name in two folders stay apart.
use super::*;

const PROJECT: &str = "[package]\nname = \"folders\"\n[sources]\nroots = [\".\"]\n[runtime.fea]\nartifact_root = \"artifacts\"\nstudy_artifact_root = \"study-artifacts\"\n";
const START: &str = include_str!("../fixtures/typed_box_start_temperature.fea");
const MATERIALS: &str = include_str!("../fixtures/materials.module");

fn write(project: &TempDir, file: &str, bytes: impl AsRef<[u8]>) {
    let path = project.path().join(file);
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, bytes).unwrap();
}

fn run(project: &TempDir, file: &str, study: &str) -> Value {
    let output = runmat(
        project,
        &["--offline", "run", file, "--study", study, "--json"],
    );
    assert!(
        output.status.success(),
        "{file}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

/// All temperatures of a run, read from the project's saved results.
fn temperatures(project: &TempDir, run: &Value) -> Vec<f64> {
    let store = FilesystemAnalysisArtifactStore::new(project.path().join("artifacts"));
    let saved = store
        .load_run(run["step_run_ids"][0].as_str().unwrap())
        .unwrap()
        .unwrap();
    let snapshots = saved.thermal_results.unwrap().temperature_snapshots;
    snapshots
        .iter()
        .flat_map(|field| field.as_host_f64().unwrap().to_vec())
        .collect()
}

fn close(left: f64, right: f64) -> bool {
    (left - right).abs() < 1e-6
}

#[test]
fn a_study_in_a_folder_uses_the_functions_beside_it() {
    let project = TempDir::new().unwrap();
    write(&project, "runmat.toml", PROJECT);
    write(&project, "simulation/materials.module", MATERIALS);
    write(&project, "simulation/start.fea", START);
    write(
        &project,
        "simulation/startTemperature.m",
        "function y = startTemperature(t)\narguments\n    t (:,1) double\nend\ny = t * 0 + 412.5;\nend\n",
    );
    write(
        &project,
        "simulation/shape.fea",
        include_str!("../fixtures/typed_box_thermal.fea"),
    );
    write(
        &project,
        "simulation/makePart.m",
        "function part = makePart()\npart = geometry.finish(geometry.box(1, 1, 1));\nend\n",
    );
    write(
        &project,
        "simulation/check.fea",
        include_str!("../fixtures/typed_box_transient_assessments.fea"),
    );
    write(
        &project,
        "simulation/verify_peak.m",
        include_str!("../fixtures/verify_peak.m"),
    );
    write(
        &project,
        "simulation/geometry/box.brep",
        include_bytes!("../../../runmat-geometry/io/tests/fixtures/box.brep"),
    );

    let start = temperatures(&project, &run(&project, "simulation/start.fea", "heating"));
    assert!(!start.is_empty() && start.iter().all(|value| close(*value, 412.5)));
    let shape = temperatures(&project, &run(&project, "simulation/shape.fea", "response"));
    assert!(!shape.is_empty() && shape.iter().all(|value| close(*value, 300.0)));
    let check = run(&project, "simulation/check.fea", "structural_transient");
    let assessed = check["assessments"]
        .as_array()
        .unwrap()
        .iter()
        .find(|report| report["definition"]["assessment_id"] == "custom_deflection")
        .unwrap();
    assert_eq!(assessed["result"]["status"], "passed", "{assessed}");
}

/// `a/startTemperature.m` and `b/startTemperature.m` have the same text; each calls the helper in
/// its own folder. All runs save into one project.
#[test]
fn functions_with_one_name_in_two_folders_stay_apart() {
    let project = TempDir::new().unwrap();
    write(&project, "runmat.toml", PROJECT);
    write(&project, "materials.module", MATERIALS);
    for (folder, kelvin) in [("a", 350.0), ("b", 412.5)] {
        write(&project, &format!("{folder}/oven.fea"), START);
        write(&project, &format!("{folder}/materials.module"), MATERIALS);
        write(
            &project,
            &format!("{folder}/startTemperature.m"),
            "function y = startTemperature(t)\narguments\n    t (:,1) double\nend\ny = t * 0 + held();\nend\n",
        );
        write(
            &project,
            &format!("{folder}/private/held.m"),
            format!("function y = held()\ny = {kelvin};\nend\n"),
        );
    }
    // Two studies with both functions: one starts at the temperature from a/, the other at b/'s.
    let import = "import { startTemperature } from \"./startTemperature.m\"";
    let (from, to) = (
        START.find("    signal start").unwrap(),
        START.find("    load insulated").unwrap(),
    );
    let other = START[from..to]
        .replace("signal start", "signal other")
        .replace("by startTemperature", "by otherTemperature");
    let both = format!("{}{other}{}", &START[..to], &START[to..]).replace(
        import,
        "import { startTemperature } from \"./a/startTemperature.m\"\nimport { startTemperature as otherTemperature } from \"./b/startTemperature.m\"",
    );
    write(&project, "both.fea", &both);
    let starts_at_other = both.replace("signal = signal.start", "signal = signal.other");
    assert_ne!(starts_at_other, both);
    write(&project, "other.fea", starts_at_other);

    for (file, expected) in [
        ("a/oven.fea", 350.0),
        ("b/oven.fea", 412.5),
        ("a/oven.fea", 350.0),
        ("both.fea", 350.0),
        ("other.fea", 412.5),
    ] {
        let kelvin = temperatures(&project, &run(&project, file, "heating"));
        assert!(
            !kelvin.is_empty() && kelvin.iter().all(|value| close(*value, expected)),
            "{file}, {expected}: {kelvin:?}"
        );
    }
}
