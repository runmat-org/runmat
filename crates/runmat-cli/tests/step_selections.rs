//! What an analysis step applies: its load cases, its initial conditions and everything the step
//! doesn't mention. Each case runs the bar of `docs/simulation/examples` (1 m × 0.1 m × 0.1 m)
//! and compares the run with a hand calculation.

use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use tempfile::TempDir;

fn repository() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn runmat(temp: &TempDir, cwd: &Path, args: &[&str]) -> Output {
    let config = temp.path().join("runmat.toml");
    let artifact_root =
        toml::Value::String(temp.path().join("artifacts").to_string_lossy().into_owned());
    fs::write(
        &config,
        format!(
            "[runtime.accelerate]\nenabled = false\nprovider = \"inprocess\"\n\n[runtime.fea]\nartifact_store = \"filesystem\"\nartifact_root = {artifact_root}\nstudy_artifact_root = {artifact_root}\n"
        ),
    )
    .unwrap();
    Command::new(env!("CARGO_BIN_EXE_runmat"))
        .current_dir(cwd)
        .arg("--offline")
        .args(args)
        .env("RUNMAT_CONFIG", config)
        .env(
            "RUNMAT_PACKAGE_CACHE_DIR",
            temp.path().join("package-cache"),
        )
        .env(
            "RUNMAT_EXECUTION_STATE_DIR",
            temp.path().join("execution-state"),
        )
        .output()
        .expect("run runmat")
}

/// A constant conductivity, so the Joule heat of a bar is known by hand.
const ELECTRICAL: &str = "    electrical = {
        reference_temperature = 293.15 K
        conductivity = 6000000 A/V/m
        resistive_heating_coefficient = 0 K^-1
        relative_permittivity = 1
        relative_permeability = 1
    }
";

/// A bar study: `model` holds the constraints and loads, `study` the analysis and its outputs.
fn bar(model: &str, study: &str) -> String {
    format!(
        r#"import {{ steel }} from "./thermal-stress-static.materials.module"

geometry bar {{
    file = "./geometry/bar.step"
    units = mm
    region body : solid {{ select name "Bar"; expect exactly_one }}
    region end_a : face {{ select name "End A"; expect exactly_one }}
    region end_b : face {{ select name "End B"; expect exactly_one }}
}}
mesh bar on geometry.bar {{
    tetrahedra {{
        order = quadratic
        target_size = 0.1 m
        maximum_deviation = 0.001 m
    }}
}}
model bar {{
    thermal {{ reference_temperature = 293.15 K }}
    assign material.steel to geometry.bar.region.body
{model}
}}
study bar {{
    geometry = geometry.bar
    mesh = mesh.bar
    model = model.bar
{study}
}}
"#
    )
}

fn command(verb: &str, source: &str) -> (bool, String, String) {
    in_project(source, "", &[verb, "study.fea", "--json"])
}

/// Runs `args` where `source` is `study.fea` and `script` is `read.m`.
fn in_project(source: &str, script: &str, args: &[&str]) -> (bool, String, String) {
    let temp = TempDir::new().unwrap();
    let project = temp.path().join("project");
    fs::create_dir_all(project.join("geometry")).unwrap();
    let examples = repository().join("docs/simulation/examples");
    for file in [
        "geometry/bar.step",
        "geometry/stacked-blocks.step",
        "two-material-conduction.materials.module",
        "geometry/duct.step",
        "acoustic-duct-pulse.materials.module",
    ] {
        fs::copy(examples.join(file), project.join(file)).unwrap();
    }
    let materials = "thermal-stress-static.materials.module";
    let steel = fs::read_to_string(examples.join(materials)).unwrap();
    let conducting = steel.replacen(
        "    thermal = {",
        &format!("{ELECTRICAL}    thermal = {{"),
        1,
    );
    assert_ne!(conducting, steel);
    fs::write(project.join(materials), conducting).unwrap();
    fs::write(project.join("study.fea"), source).unwrap();
    fs::write(project.join("read.m"), script).unwrap();
    let output = runmat(&temp, &project, args);
    (
        output.status.success(),
        String::from_utf8_lossy(&output.stdout).into_owned(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
    )
}

/// Solves `source` and reads the displacement of every node at each of `times`, as x, y and z.
fn displacements(source: &str, times: &[f64]) -> Vec<Vec<[f64; 3]>> {
    let script = format!(
        "run = fea.run(\"study.fea\");
results = fea.results(run);
for t = {times:?}
    field = fea.field(results, fea.StructuralField.displacement(), fea.Time.seconds(t));
    first = 1;
    more = true;
    fprintf(\"time\\n\");
    while more
        page = fea.fieldPage(field, first, 3000);
        fprintf(\"%.15e\\n\", page.values);
        more = numel(page.values) == 3000;
        first = first + 3000;
    end
end
"
    );
    let (success, stdout, stderr) = in_project(source, &script, &["run", "read.m"]);
    assert!(success, "{source}\n{stdout}\n{stderr}");
    let read = stdout
        .split("time\n")
        .skip(1)
        .map(|text| {
            let values: Vec<f64> = text
                .lines()
                .filter(|line| !line.trim().is_empty())
                .map(|line| line.trim().parse().unwrap())
                .collect();
            assert_eq!(values.len() % 3, 0);
            values
                .chunks_exact(3)
                .map(|node| [node[0], node[1], node[2]])
                .collect()
        })
        .collect::<Vec<_>>();
    assert_eq!(read.len(), times.len());
    read
}

fn solved(source: &str) -> Value {
    let (success, stdout, stderr) = command("run", source);
    assert!(success, "{source}\n{stdout}\n{stderr}");
    serde_json::from_str(stdout.trim()).unwrap()
}

fn assert_close(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{actual} is not {expected} within {tolerance}"
    );
}

fn measured(payload: &Value) -> f64 {
    payload["assessments"][0]["result"]["measured"]["value_si"]
        .as_f64()
        .unwrap_or_else(|| panic!("{payload:#}"))
}

/// An electrothermal run reports its assessments per case.
fn case_measured(payload: &Value) -> f64 {
    measured(&payload["cases"][0]["result"])
}

const INSULATED: &str = "
    load insulated { thermal.heat_flux { target = geometry.bar.region.end_b; value = 0 W/m^2 } }
    load heating { heat_generation on geometry.bar.region.body = 1000000 W/m^3 }
    load_case heated { include load.heating }
    initial hot { thermal.temperature { target = geometry.bar.region.body; uniform = 400 K } }";

/// A 10 s warm-up with `inside` written in the procedure's braces and `beside` next to it.
fn warm_up(inside: &str, beside: &str) -> String {
    format!(
        "    analysis heat {{
        thermal transient {{
            start_time = 0 s
            end_time = 10 s
            time_step = 1 s
            {inside}
        }}
        {beside}
    }}
    output mean_temperature = mean(analysis.heat.field.node.temperature, over = geometry.bar.region.body)
    assessment level {{ value = output.mean_temperature; maximum = 1000 K; evidence = authored_samples }}"
    )
}

/// 400 K + 1 MW/m³ · 10 s / (7850 kg/m³ · 500 J/kg/K).
const WARMED_K: f64 = 400.0 + 1.0e7 / (7850.0 * 500.0);

#[test]
fn selecting_an_initial_condition_keeps_the_heat_load() {
    for inside in ["", "initial_conditions = [model.initial.hot]"] {
        let payload = solved(&bar(INSULATED, &warm_up(inside, "")));
        assert_close(measured(&payload), WARMED_K, 1.0e-6);
    }
}

#[test]
fn selecting_an_initial_condition_keeps_a_held_face() {
    // The declared 400 K start contradicts the 500 K face, so the run names the conflict whether
    // or not the step lists the condition.
    let model = format!(
        "{INSULATED}\n    constraint held {{ thermal.temperature {{ target = geometry.bar.region.end_a; value = 500 K }} }}"
    );
    for inside in ["", "initial_conditions = [model.initial.hot]"] {
        let (success, stdout, stderr) = command("run", &bar(&model, &warm_up(inside, "")));
        assert!(!success, "{stdout}");
        assert!(
            stderr.contains("conflicts with prescribed temperature 500 K"),
            "{stderr}"
        );
    }
}

const HOT: &str = "
    initial hot { thermal.temperature { target = geometry.bar.region.body; uniform = 400 K } }";
const SELECTED: &str = "initial_conditions = [model.initial.hot]";

/// 0.3 V along the 1 m bar: a Joule heat of 6 MS/m · (0.3 V/m)² = 540 kW/m³.
const VOLTAGE: &str = "
    electromagnetic { equation = steady_conduction }
    constraint ground { electrical.potential { target = geometry.bar.region.end_a; value = 0 V } }
    constraint supply { electrical.potential { target = geometry.bar.region.end_b; value = 0.3 V } }";
const JOULE_W_PER_M3: f64 = 540_000.0;

/// One end held at 400 K, 100 kW/m³ inside, and air at 373.15 K on the other end.
const HELD_AND_COOLED: &str = "
    constraint held { thermal.temperature { target = geometry.bar.region.end_a; value = 400 K } }
    load source { heat_generation on geometry.bar.region.body = 100000 W/m^3 }
    load_case heated { include load.source }
    load air { thermal.convection { target = geometry.bar.region.end_b; ambient_temperature = 373.15 K; coefficient = 1000 W/m^2/K } }";

/// Mean temperature of that bar with `heat` W/m³ inside: T = 400 + a·x − heat·x²/(2k), where the
/// heat leaving at x = 1 m is h·(T(1) − 373.15). The quadratic elements hold this profile exactly,
/// so only the linear solve separates a run from it.
fn held_and_cooled_mean_k(heat: f64) -> f64 {
    let (k, h) = (45.0, 1000.0);
    let curvature = heat / (2.0 * k);
    let slope = (heat + h * (curvature + 373.15 - 400.0)) / (k + h);
    400.0 + slope / 2.0 - curvature / 3.0
}

fn steady_step(procedure: &str, inside: &str) -> String {
    format!(
        "    analysis heat {{
        {procedure} {{
            {inside}
        }}
    }}
    output mean_temperature = mean(analysis.heat.field.node.temperature, over = geometry.bar.region.body)
    assessment level {{ value = output.mean_temperature; maximum = 10000 K; evidence = authored_samples }}"
    )
}

/// A relative residual of 1e-6 on a field below 5000 K.
const LINEAR_SOLVE_K: f64 = 5.0e-3;

#[test]
fn selecting_an_initial_condition_keeps_what_heats_a_steady_electrothermal_bar() {
    let expected = held_and_cooled_mean_k(100_000.0 + JOULE_W_PER_M3);
    assert_close(expected, 1725.45, 0.01);
    let model = format!("{HOT}{VOLTAGE}{HELD_AND_COOLED}");
    for inside in ["", SELECTED] {
        let payload = solved(&bar(&model, &steady_step("electrothermal steady", inside)));
        assert_close(case_measured(&payload), expected, LINEAR_SOLVE_K);
    }
}

#[test]
fn selecting_an_initial_condition_keeps_what_heats_a_steady_bar() {
    let expected = held_and_cooled_mean_k(100_000.0);
    assert_close(expected, 596.26, 0.01);
    let model = format!("{HOT}{HELD_AND_COOLED}");
    for inside in ["", SELECTED] {
        let payload = solved(&bar(&model, &steady_step("thermal steady", inside)));
        assert_close(measured(&payload), expected, LINEAR_SOLVE_K);
    }
}

#[test]
fn selecting_an_initial_condition_keeps_the_joule_heat_of_a_warm_up() {
    // Uniform heating of an insulated bar has no mesh or time-step error.
    let expected = 400.0 + (1.0e6 + JOULE_W_PER_M3) * 10.0 / (7850.0 * 500.0);
    let model = format!("{INSULATED}{VOLTAGE}");
    for inside in ["", SELECTED] {
        let study = warm_up(inside, "").replace("thermal transient", "electrothermal transient");
        let payload = solved(&bar(&model, &study));
        assert_close(case_measured(&payload), expected, 1.0e-6);
    }
}

#[test]
fn selecting_an_initial_condition_keeps_a_heat_flux_excitation() {
    // The mean temperature follows the stored heat, whatever the profile:
    // 100 kW/m² · 0.01 m² · 10 s / (39.25 kJ/K).
    let expected = 400.0 + 1.0e5 * 0.01 * 10.0 / (7850.0 * 500.0 * 0.01);
    for flux in [
        "
    load warm { heat_flux on geometry.bar.region.end_b = 100000 W/m^2 }
    load_case heated { include load.warm }",
        "
    signal warm : heat_flux over constant { value = 100000 W/m^2 }
    excitation warm { heat_flux { target = geometry.bar.region.end_b; signal = signal.warm } }
    load_case heated { include excitation.warm }",
    ] {
        let model = format!(
            "{HOT}{flux}
    load insulated {{ thermal.heat_flux {{ target = geometry.bar.region.end_a; value = 0 W/m^2 }} }}"
        );
        for inside in ["", SELECTED] {
            let payload = solved(&bar(&model, &warm_up(inside, "")));
            assert_close(measured(&payload), expected, 1.0e-6);
        }
    }
}

/// A suddenly applied end load on the bar, clamped at the other end.
const AT_REST: &str = "
    constraint clamp { structural.fixed { target = geometry.bar.region.end_a } }
    initial at_rest {
        structural.velocity { target = whole_model; uniform = [0 m/s, 0 m/s, 0 m/s]; frame = global }
    }
    load push { force on geometry.bar.region.end_b = [0, 1000, 0] N }
    load_case pushed { include load.push }";

fn push(inside: &str, beside: &str) -> String {
    format!(
        "    analysis response {{
        structural transient {{
            start_time = 0 s
            end_time = 2 ms
            time_step = 0.2 ms
            {inside}
        }}
        {beside}
    }}
    output displacement = analysis.response.field.node.displacement"
    )
}

#[test]
fn a_structural_transient_runs_from_a_selected_initial_state() {
    // The default start is at rest, so selecting that start changes nothing.
    let selection = "initial_conditions = [model.initial.at_rest]";
    let unselected = displacements(&bar(AT_REST, &push("", "")), &[2.0e-3]).remove(0);
    let largest = unselected
        .iter()
        .map(|node| node[1].abs())
        .fold(0.0, f64::max);
    assert!(largest > 0.0);
    let selected = displacements(&bar(AT_REST, &push(selection, "")), &[2.0e-3]).remove(0);
    assert_eq!(selected.len(), unselected.len());
    for (selected, unselected) in selected.iter().flatten().zip(unselected.iter().flatten()) {
        assert_close(*selected, *unselected, 1.0e-12 * largest);
    }
}
