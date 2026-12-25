//! Temperatures, heat fluxes and limits at single points of heat studies. Each case runs the bar
//! of `docs/simulation/examples` (1 m x 0.1 m x 0.1 m along x) and compares the values with the
//! solution for heat flowing along it.

use serde_json::Value;
use std::f64::consts::PI;
use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};
use tempfile::TempDir;

/// Of the example's steel, in W/m/K.
const CONDUCTIVITY: f64 = 45.0;
/// Conductivity over volumetric heat capacity.
const DIFFUSIVITY: f64 = CONDUCTIVITY / (7850.0 * 500.0);
const TEMPERATURE: &str = "analysis.heat.field.node.temperature";

struct Project {
    temp: TempDir,
}

impl Project {
    /// The bar between the constraints and loads in `model`, solved by the steps in `study`.
    fn new(order: &str, model: &str, study: &str) -> Self {
        let temp = TempDir::new().unwrap();
        let examples =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../docs/simulation/examples");
        let project = temp.path().join("project");
        fs::create_dir_all(project.join("geometry")).unwrap();
        fs::copy(
            examples.join("geometry/bar.step"),
            project.join("geometry/bar.step"),
        )
        .unwrap();
        let steel =
            fs::read_to_string(examples.join("thermal-stress-static.materials.module")).unwrap();
        let conducting = steel.replacen(
            "    thermal = {",
            "    electrical = {
        reference_temperature = 293.15 K
        conductivity = 6000000 A/V/m
        resistive_heating_coefficient = 0 K^-1
        relative_permittivity = 1
        relative_permeability = 1
    }
    thermal = {",
            1,
        );
        assert_ne!(conducting, steel);
        fs::write(project.join("steel.materials.module"), conducting).unwrap();
        fs::write(
            project.join("study.fea"),
            format!(
                r#"import {{ steel }} from "./steel.materials.module"
geometry bar {{
    file = "./geometry/bar.step"
    units = mm
    region body : solid {{ select name "Bar"; expect exactly_one }}
    region end_a : face {{ select name "End A"; expect exactly_one }}
    region end_b : face {{ select name "End B"; expect exactly_one }}
}}
mesh bar on geometry.bar {{
    tetrahedra {{ order = {order}; target_size = 0.1 m; maximum_deviation = 0.001 m }}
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
            ),
        )
        .unwrap();
        Self { temp }
    }

    fn runmat(&self, args: &[&str]) -> Output {
        let root = self.temp.path();
        let config = root.join("runmat.toml");
        let artifacts = toml::Value::String(root.join("artifacts").to_string_lossy().into_owned());
        fs::write(
            &config,
            format!(
                "[runtime.accelerate]\nenabled = false\nprovider = \"inprocess\"\n\n[runtime.fea]\nartifact_store = \"filesystem\"\nartifact_root = {artifacts}\nstudy_artifact_root = {artifacts}\n"
            ),
        )
        .unwrap();
        Command::new(env!("CARGO_BIN_EXE_runmat"))
            .current_dir(root.join("project"))
            .arg("--offline")
            .args(args)
            .env("RUNMAT_CONFIG", config)
            .env("RUNMAT_PACKAGE_CACHE_DIR", root.join("package-cache"))
            .env("RUNMAT_EXECUTION_STATE_DIR", root.join("execution-state"))
            .output()
            .expect("run runmat")
    }

    #[track_caller]
    fn solved(&self) -> Value {
        for verb in ["check", "run"] {
            let output = self.runmat(&[verb, "study.fea", "--json"]);
            let stdout = String::from_utf8_lossy(&output.stdout);
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(output.status.success(), "{verb}\n{stdout}\n{stderr}");
            if verb == "run" {
                return serde_json::from_str(stdout.trim()).unwrap();
            }
        }
        unreachable!()
    }

    /// The saved values of each output in `names`, read by a script.
    #[track_caller]
    fn saved(&self, names: &[&str]) -> Vec<Vec<f64>> {
        let mut script = "run = fea.run(\"study.fea\");\nresults = fea.results(run);\n".to_string();
        for name in names {
            script += &format!(
                "page = fea.fieldPage(fea.field(results, fea.OutputField.named(\"{name}\")), 1, 100);
fprintf(\"output\");
fprintf(\" %.15e\", page.values);
fprintf(\"\\n\");
"
            );
        }
        fs::write(self.temp.path().join("project/read.m"), script).unwrap();
        let output = self.runmat(&["run", "read.m"]);
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "{stdout}\n{stderr}");
        let values = stdout
            .lines()
            .filter_map(|line| line.strip_prefix("output "))
            .map(|line| {
                line.split_whitespace()
                    .map(|value| value.parse().unwrap())
                    .collect()
            })
            .collect::<Vec<_>>();
        assert_eq!(values.len(), names.len(), "{stdout}");
        values
    }
}

/// The verdict and the judged value of one assessment.
#[track_caller]
fn verdict(payload: &Value, id: &str) -> (String, f64) {
    let entry = payload["assessments"]
        .as_array()
        .into_iter()
        .flatten()
        .find(|entry| entry["result"]["assessment_id"] == id)
        .unwrap_or_else(|| panic!("no assessment {id} in {payload:#}"));
    (
        entry["result"]["status"]
            .as_str()
            .unwrap()
            .to_ascii_lowercase(),
        entry["result"]["measured"]["value_si"].as_f64().unwrap(),
    )
}

#[track_caller]
fn assert_close(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{actual} is not {expected} within {tolerance}"
    );
}

const ENDS: &str =
    "    constraint a { thermal.temperature { target = geometry.bar.region.end_a; value = 300 K } }
    constraint b { thermal.temperature { target = geometry.bar.region.end_b; value = 400 K } }";

/// The ends at 300 K and 400 K: the temperature is linear along the bar, so both element orders
/// hold it exactly, and the flux is k times 100 K/m everywhere.
#[test]
fn a_steady_study_gives_and_judges_values_at_points() {
    let study = format!(
        "    analysis heat {{ thermal steady {{}} }}
    output inside = interpolate({TEMPERATURE}, at = [0.37 m, 0.03 m, 0.06 m])
    output edge = interpolate({TEMPERATURE}, at = [500 mm, 0 mm, 0 mm])
    output line = interpolate({TEMPERATURE}, at = [[0.9 m, 0.05 m, 0.05 m], [0.1 m, 0.05 m, 0.05 m], [0.25 m, 0.05 m, 0.05 m]])
    output flux = interpolate(analysis.heat.field.element.heat_flux, at = [0.37 m, 0.03 m, 0.06 m])
    output gradient = interpolate(analysis.heat.field.element.temperature_gradient, at = [0.37 m, 0.03 m, 0.06 m])
    output along = interpolate(component(analysis.heat.field.element.heat_flux, component = x), at = [0.37 m, 0.03 m, 0.06 m])
    assessment between {{ value = output.inside; minimum = 330 K; maximum = 340 K; evidence = authored_samples }}
    assessment too_warm {{ value = output.inside; maximum = 330 K; evidence = authored_samples }}
    assessment too_cold {{ value = output.inside; minimum = 340 K; evidence = authored_samples }}
    assessment warm_enough {{ value = output.inside; minimum = 330 K; evidence = authored_samples }}
    assessment flow {{ value = output.along; minimum = -5000 W/m^2; evidence = authored_samples }}"
    );
    for order in ["linear", "quadratic"] {
        let project = Project::new(order, ENDS, &study);
        let payload = project.solved();
        for (id, status) in [
            ("between", "passed"),
            ("too_warm", "failed"),
            ("too_cold", "failed"),
            ("warm_enough", "passed"),
        ] {
            let (found, value) = verdict(&payload, id);
            assert_eq!(found, status, "{id}");
            assert_close(value, 337.0, 1.0e-3);
        }
        let (flow, value) = verdict(&payload, "flow");
        assert_eq!(flow, "passed");
        assert_close(value, -100.0 * CONDUCTIVITY, 0.1);

        let saved = project.saved(&["inside", "edge", "line", "flux", "gradient"]);
        for (values, expected) in saved.iter().zip([
            &[337.0][..],
            &[350.0],
            &[390.0, 310.0, 325.0],
            &[-100.0 * CONDUCTIVITY, 0.0, 0.0],
            &[100.0, 0.0, 0.0],
        ]) {
            assert_eq!(values.len(), expected.len(), "{saved:?}");
            for (value, expected) in values.iter().zip(expected) {
                assert_close(*value, *expected, 1.0e-5 * expected.abs().max(1.0e3));
            }
        }
    }
}

#[test]
fn a_point_outside_the_part_stops_the_run() {
    let study = format!(
        "    analysis heat {{ thermal steady {{}} }}
    output beside = interpolate({TEMPERATURE}, at = [0.5 m, 0.2 m, 0.05 m])"
    );
    let output = Project::new("linear", ENDS, &study).runmat(&["run", "study.fea"]);
    let message = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success(), "{message}");
    for part in ["beside", "point lies outside the admitted solid topology"] {
        assert!(message.contains(part), "{part:?} missing from {message}");
    }
}

/// The bar starts at its reference temperature, its end b goes to 400 K at once and the rest is
/// insulated. Without an error along the bar, implicit steps of `STEP_S` multiply the part of the
/// temperature with wave number m by 1 / (1 + a m^2 dt) each.
fn suddenly_heated_k(from_hot_end_m: f64, steps: i32) -> f64 {
    let cooler = (0..200)
        .map(|n| {
            let odd = f64::from(2 * n + 1);
            let wave = odd * PI / 2.0;
            let decay = (1.0 + DIFFUSIVITY * wave * wave * STEP_S).powi(-steps);
            4.0 / (odd * PI) * (wave * from_hot_end_m).sin() * decay
        })
        .sum::<f64>();
    400.0 - (400.0 - START_K) * cooler
}
const START_K: f64 = 293.15;
/// The elements are 0.1 m long; the run differs from the series by 0.004 K at most.
const TOLERANCE_K: f64 = 0.01;
const STEP_S: f64 = 200.0;

#[test]
fn a_study_over_time_gives_and_judges_values_at_points() {
    let model = "    constraint b { thermal.temperature { target = geometry.bar.region.end_b; value = 400 K } }";
    let point = format!("interpolate({TEMPERATURE}, at = [0.6 m, 0.05 m, 0.05 m])");
    let study = format!(
        "    analysis heat {{ thermal transient {{ start_time = 0 s; end_time = 20000 s; time_step = {STEP_S} s }} }}
    output end_value = {point}
    output two_points = interpolate({TEMPERATURE}, at = [[0.6 m, 0.05 m, 0.05 m], [0.2 m, 0.03 m, 0.06 m]])
    output history = sample({point}, over = time, at = [8000 s, 20000 s])
    output largest = max(output.history, over = time)
    output smallest = min(output.history, over = time)
    assessment peak {{ value = output.largest; maximum = 400 K; evidence = authored_samples }}
    assessment peak_too_warm {{ value = output.largest; maximum = 310 K; evidence = authored_samples }}
    assessment floor {{ value = output.smallest; minimum = 300 K; evidence = authored_samples }}"
    );
    let project = Project::new("quadratic", model, &study);
    let payload = project.solved();
    let [early, late] = [40, 100].map(|steps| suddenly_heated_k(0.4, steps));
    assert!(late - early > 10.0);
    for (id, status, expected) in [
        ("peak", "passed", late),
        ("peak_too_warm", "failed", late),
        ("floor", "passed", early),
    ] {
        let (found, value) = verdict(&payload, id);
        assert_eq!(found, status, "{id}");
        assert_close(value, expected, TOLERANCE_K);
    }
    let saved = project.saved(&["end_value", "two_points"]);
    assert_close(saved[0][0], late, TOLERANCE_K);
    assert_eq!(saved[1].len(), 2);
    assert_eq!(saved[1][0], saved[0][0]);
    assert_close(saved[1][1], suddenly_heated_k(0.8, 100), TOLERANCE_K);
}

/// The current heats the bar with 6 MA/V/m x (0.03 V/m)^2 = 5400 W/m^3 between ends at 300 K and
/// 400 K: a parabola on top of the line, which quadratic elements hold exactly.
#[test]
fn an_electrothermal_study_judges_the_temperature_at_a_point() {
    let model = format!(
        "{ENDS}
    electromagnetic {{ equation = steady_conduction }}
    constraint ground {{ electrical.potential {{ target = geometry.bar.region.end_a; value = 0 V }} }}
    constraint supply {{ electrical.potential {{ target = geometry.bar.region.end_b; value = 0.03 V }} }}"
    );
    let study = format!(
        "    analysis heat {{ electrothermal steady {{}} }}
    output inside = interpolate({TEMPERATURE}, at = [0.37 m, 0.03 m, 0.06 m])
    assessment warm {{ value = output.inside; maximum = 360 K; evidence = authored_samples }}"
    );
    let payload = Project::new("quadratic", &model, &study).solved();
    let (status, value) = verdict(&payload["cases"][0]["result"], "warm");
    assert_eq!(status, "passed");
    let expected = 337.0 + 5400.0 * 0.37 * 0.63 / (2.0 * CONDUCTIVITY);
    assert_close(value, expected, 1.0e-3);
}
