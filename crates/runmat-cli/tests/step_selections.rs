//! What an analysis step applies: its load cases, its initial conditions and everything the step
//! doesn't mention. Each case runs the bar of `docs/simulation/examples` (1 m × 0.1 m × 0.1 m)
//! and compares the run with a hand calculation.

use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use tempfile::TempDir;

#[path = "support/load_times.rs"]
mod load_times;
#[path = "support/table_changes.rs"]
mod table_changes;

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
    let (temp, project) = project(source, script);
    let output = runmat(&temp, &project, args);
    (
        output.status.success(),
        String::from_utf8_lossy(&output.stdout).into_owned(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
    )
}

/// A project folder in which `source` is `study.fea` and `script` is `read.m`.
fn project(source: &str, script: &str) -> (TempDir, PathBuf) {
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
    (temp, project)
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

/// Temperature of the insulated end of the 1 m bar and the heat leaving through its other end after
/// `steps` steps of `step` seconds: the bar starts at `start`, that other end is held at `held` and
/// `heat` W/m³ acts inside. Each term of the series decays by 1/(1 + λ²·α·Δt) per step, as in the
/// implicit Euler steps of the solver, so only the mesh separates a run from it.
fn far_end_and_held_heat(start: f64, held: f64, heat: f64, step: f64, steps: i32) -> (f64, f64) {
    let (k, area) = (45.0, 0.01);
    let mut kelvin = held + heat / (2.0 * k);
    let mut slope = heat / k;
    for n in 0..50 {
        let rate = (f64::from(n) + 0.5) * std::f64::consts::PI;
        let sign = if n % 2 == 0 { 1.0 } else { -1.0 };
        let decay = (1.0 + rate * rate * k * step / (7850.0 * 500.0)).powi(-steps);
        let share = (start - held) * 2.0 / rate - 2.0 * heat / (k * rate.powi(3));
        kelvin += share * sign * decay;
        slope += share * rate * decay;
    }
    (kelvin, k * area * slope)
}

#[test]
fn a_bar_with_a_suddenly_hotter_end_follows_the_series_solution() {
    // The bar starts at 400 K, one end is held at 500 K and 1 kW/m³ acts inside.
    let model = format!(
        "{HOT}
    load source {{ heat_generation on geometry.bar.region.body = 1000 W/m^3 }}
    load_case heated {{ include load.source }}
    load insulated {{ thermal.heat_flux {{ target = geometry.bar.region.end_b; value = 0 W/m^2 }} }}
    constraint held {{ thermal.temperature {{ target = geometry.bar.region.end_a; value = 500 K }} }}"
    );
    for (inside, beside) in [("", ""), (SELECTED, ""), ("", SELECTED)] {
        let (step, _) = warm_up(inside, beside)
            .replace("end_time = 10 s", "end_time = 40000 s")
            .replace("time_step = 1 s", "time_step = 4000 s")
            .split_once("    output")
            .map(|(step, rest)| (step.to_string(), rest.to_string()))
            .unwrap();
        let study = format!(
            "{step}    output far = mean(analysis.heat.field.node.temperature, over = geometry.bar.region.end_b)
    output early = sample(output.far, over = time, at = [20000 s])
    output late = sample(output.far, over = time, at = [40000 s])
    output early_far = max(output.early, over = time)
    output late_far = max(output.late, over = time)
    assessment early {{ value = output.early_far; maximum = 1000 K; evidence = authored_samples }}
    assessment late {{ value = output.late_far; maximum = 1000 K; evidence = authored_samples }}"
        );
        let payload = solved(&bar(&model, &study));
        for (index, steps) in [5, 10].into_iter().enumerate() {
            let kelvin = payload["assessments"][index]["result"]["measured"]["value_si"]
                .as_f64()
                .unwrap_or_else(|| panic!("{payload:#}"));
            let (expected, _) = far_end_and_held_heat(400.0, 500.0, 1000.0, 4000.0, steps);
            assert_close(kelvin, expected, 0.3);
        }
        let balance = |name: &str| {
            payload["thermal_energy_balance"][name]
                .as_f64()
                .unwrap_or_else(|| panic!("{payload:#}"))
        };
        // 1 kW/m³ in 0.01 m³, and the held end still gives the colder bar more than twice that.
        let (_, leaving) = far_end_and_held_heat(400.0, 500.0, 1000.0, 4000.0, 10);
        assert_close(balance("applied_power_w"), 10.0, 1.0e-6);
        assert_close(balance("prescribed_boundary_power_w"), leaving, 0.3);
        assert_close(balance("storage_rate_w"), 10.0 - leaving, 0.3);
    }
}

#[test]
fn a_steady_step_does_not_depend_on_the_start_of_a_held_face() {
    // The 350 K start only gives the solver its first guess, so the 400 K face wins.
    let start = HOT.replace("400 K", "350 K");
    for (procedure, voltage, heat) in [
        ("thermal steady", "", 100_000.0),
        ("electrothermal steady", VOLTAGE, 100_000.0 + JOULE_W_PER_M3),
    ] {
        let model = format!("{start}{voltage}{HELD_AND_COOLED}");
        let payload = solved(&bar(&model, &steady_step(procedure, SELECTED)));
        let mean = if voltage.is_empty() {
            measured(&payload)
        } else {
            case_measured(&payload)
        };
        assert_close(mean, held_and_cooled_mean_k(heat), LINEAR_SOLVE_K);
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

/// The bar's Joule heat of [`JOULE_W_PER_M3`] from a terminal current: 1.8 MA/m² over 0.01 m².
fn current(samples: &str) -> String {
    current_signal(&sampled(samples, ""))
}

/// A supply current whose signal has `body`.
fn current_signal(body: &str) -> String {
    format!(
        "
    electromagnetic {{ equation = steady_conduction }}
    constraint ground {{ electrical.potential {{ target = geometry.bar.region.end_a; value = 0 V }} }}
    signal supply : electric_current over time {{ {body} }}
    excitation supply {{
        electric_current {{ target = geometry.bar.region.end_b; signal = signal.supply }}
    }}
    load insulated {{ thermal.heat_flux {{ target = geometry.bar.region.end_b; value = 0 W/m^2 }} }}
    load_case heated {{ include excitation.supply }}"
    )
}

/// Linear samples, with `jumps` where a value switches.
fn sampled(samples: &str, jumps: &str) -> String {
    format!(
        "
        samples = [{samples}]
        jumps = [{jumps}]
        interpolation = linear
        extrapolation = reject
    "
    )
}

#[test]
fn a_current_over_time_heats_a_bar() {
    let warmed = |joule_j_per_m3: f64| 400.0 + joule_j_per_m3 / (7850.0 * 500.0);
    // Each 1 s step takes the loss at its end, and the loss follows the current squared.
    let ramp = (1..=10)
        .map(|step| (step as f64 / 10.0).powi(2))
        .sum::<f64>();
    for (samples, expected) in [
        (
            "{ at = 0 s, value = 18000 A }, { at = 10 s, value = 18000 A }",
            warmed(JOULE_W_PER_M3 * 10.0),
        ),
        (
            "{ at = 0 s, value = 0 A }, { at = 10 s, value = 18000 A }",
            warmed(JOULE_W_PER_M3 * ramp),
        ),
    ] {
        let model = format!("{HOT}{}", current(samples));
        let study = warm_up(SELECTED, "").replace("thermal transient", "electrothermal transient");
        let payload = solved(&bar(&model, &study));
        assert_close(case_measured(&payload), expected, 1.0e-6);
    }
}

/// `before` until `at` seconds, then `after`, both in `unit`.
fn switched(at: f64, before: f64, after: f64, unit: &str, continuity: &str) -> String {
    sampled(
        &format!(
            "{{ at = 0 s, value = {before} {unit} }}, {{ at = 20 s, value = {after} {unit} }}"
        ),
        &format!(
            "{{ at = {at} s, left = {before} {unit}, right = {after} {unit}, continuity = {continuity} }}"
        ),
    )
}

/// The bar between two terminals whose voltages have the signals `supply` and `ground`.
fn voltages(supply: &str, ground: &str) -> String {
    format!(
        "
    electromagnetic {{ equation = steady_conduction }}
    signal ground : electric_potential over time {{ {ground} }}
    signal supply : electric_potential over time {{ {supply} }}
    constraint ground {{ electrical.potential {{ target = geometry.bar.region.end_a; value = signal.ground }} }}
    constraint supply {{ electrical.potential {{ target = geometry.bar.region.end_b; value = signal.supply }} }}
    load insulated {{ thermal.heat_flux {{ target = geometry.bar.region.end_b; value = 0 W/m^2 }} }}"
    )
}

/// The mean temperature of the bar after each of the ten 1 s steps, and the mean voltage the
/// conduction case publishes. Each second has to be a time point of the run.
fn seconds(procedure: &str, model: &str) -> (Vec<f64>, Option<f64>) {
    let mut study = warm_up("", "").replace("thermal transient", procedure);
    for second in 1..=10 {
        study += &format!(
            "
    output history_{second} = sample(output.mean_temperature, over = time, at = [{second} s])
    output after_{second} = max(output.history_{second}, over = time)
    assessment after_{second} {{ value = output.after_{second}; maximum = 1000 K; evidence = authored_samples }}"
        );
    }
    let electrical = procedure.starts_with("electrothermal");
    if electrical {
        study += "
    output voltage = mean(analysis.heat.field.node.electric_potential, over = geometry.bar.region.body)
    assessment voltage { value = output.voltage; maximum = 1000 V; evidence = authored_samples }";
    }
    let payload = solved(&bar(&format!("{HOT}{model}"), &study));
    let read = |result: &Value, id: &str| {
        let assessments = result["assessments"].as_array();
        let found = assessments
            .into_iter()
            .flatten()
            .find(|entry| entry.to_string().contains(&format!("\"{id}\"")))
            .unwrap_or_else(|| panic!("{id}: {payload:#}"));
        found["result"]["measured"]["value_si"].as_f64().unwrap()
    };
    let heat = if electrical {
        &payload["cases"][0]["result"]
    } else {
        &payload
    };
    let temperatures = (1..=10)
        .map(|second| read(heat, &format!("after_{second}")))
        .collect();
    let voltage = electrical.then(|| read(&payload["cases"][1]["result"], "voltage"));
    (temperatures, voltage)
}

/// Compares every second with 400 K plus the heat stored until then, `joule_j_per_m3(second)`.
fn assert_stored(temperatures: &[f64], joule_j_per_m3: impl Fn(f64) -> f64) {
    assert_eq!(temperatures.len(), 10);
    for (index, temperature) in temperatures.iter().enumerate() {
        let second = index as f64 + 1.0;
        let expected = 400.0 + joule_j_per_m3(second) / (7850.0 * 500.0);
        assert!(
            (temperature - expected).abs() <= 1.0e-6,
            "{temperature} K is not {expected} K after {second} s: {temperatures:?}"
        );
    }
}

const ELECTROTHERMAL: &str = "electrothermal transient";

fn off_at(at: f64) -> impl Fn(f64) -> f64 {
    move |second| JOULE_W_PER_M3 * second.min(at)
}

fn on_at(at: f64) -> impl Fn(f64) -> f64 {
    move |second| JOULE_W_PER_M3 * (second - at).max(0.0)
}

#[test]
fn a_current_that_switches_off_heats_until_then() {
    for (at, continuity) in [(5.0, "right"), (5.0, "left"), (4.5, "right")] {
        let model = current_signal(&switched(at, 18000.0, 0.0, "A", continuity));
        assert_stored(&seconds(ELECTROTHERMAL, &model).0, off_at(at));
    }
}

#[test]
fn a_current_that_switches_on_heats_from_then() {
    for at in [5.0, 4.5] {
        let model = current_signal(&switched(at, 0.0, 18000.0, "A", "right"));
        assert_stored(&seconds(ELECTROTHERMAL, &model).0, on_at(at));
    }
}

#[test]
fn a_current_that_reverses_heats_all_the_time() {
    let model = current_signal(&switched(5.0, 18000.0, -18000.0, "A", "right"));
    assert_stored(&seconds(ELECTROTHERMAL, &model).0, off_at(10.0));
}

#[test]
fn a_current_pulse_heats_while_it_lasts() {
    let model = current_signal(
        "waveform = rectangular_pulse; amplitude = 18000 A; start = 1.5 s; duration = 5 s; duty_cycle = 0.5",
    );
    // On from 1.5 s for half of 5 s.
    assert_stored(&seconds(ELECTROTHERMAL, &model).0, |second| {
        JOULE_W_PER_M3 * (second - 1.5).clamp(0.0, 2.5)
    });
}

#[test]
fn a_current_that_switches_off_at_the_end_heats_the_last_step() {
    // The conduction case shows the end time itself, when the current is already off.
    let model = current_signal(&switched(10.0, 18000.0, 0.0, "A", "right"));
    let (temperatures, voltage) = seconds(ELECTROTHERMAL, &model);
    assert_stored(&temperatures, off_at(10.0));
    assert_close(voltage.unwrap(), 0.0, 1.0e-9);
}

#[test]
fn a_voltage_that_switches_heats_while_it_is_on() {
    let ground = sampled("{ at = 0 s, value = 0 V }, { at = 20 s, value = 0 V }", "");
    for at in [5.0, 4.5] {
        let off = voltages(&switched(at, 0.3, 0.0, "V", "right"), &ground);
        assert_stored(&seconds(ELECTROTHERMAL, &off).0, off_at(at));
        let on = voltages(&switched(at, 0.0, 0.3, "V", "right"), &ground);
        let (temperatures, voltage) = seconds(ELECTROTHERMAL, &on);
        assert_stored(&temperatures, on_at(at));
        // Half of the supply voltage in the middle of the bar.
        assert_close(voltage.unwrap(), 0.15, 1.0e-6);
    }
}

#[test]
fn a_voltage_switches_beside_another_one_that_ramps() {
    // The ground terminal rises by 10 mV a second and has no sample where the supply switches
    // off. A step takes the heat at its end: 6 MS/m · (voltage over 1 m)².
    let ground = sampled(
        "{ at = 0 s, value = 0 V }, { at = 20 s, value = 0.2 V }",
        "",
    );
    let model = voltages(&switched(5.0, 0.3, 0.0, "V", "right"), &ground);
    assert_stored(&seconds(ELECTROTHERMAL, &model).0, |second| {
        (1..=second as u32)
            .map(|step| {
                let time = f64::from(step);
                let supply = if step <= 5 { 0.3 } else { 0.0 };
                6.0e6 * (supply - 0.01 * time).powi(2)
            })
            .sum()
    });
}

/// 0 to 200 kW/m² in 20 s through one end of the bar, with no sample in between.
const RISING_FLUX: &str = "
    signal rising : heat_flux over time {
        samples = [{ at = 0 s, value = 0 W/m^2 }, { at = 20 s, value = 200000 W/m^2 }]
        interpolation = linear
        extrapolation = reject
    }
    excitation rising { heat_flux { target = geometry.bar.region.end_a; signal = signal.rising } }";

/// Heat per volume of the bar that [`RISING_FLUX`] stores in steps which end at every second and
/// at 4.5 s: each takes the flux at its end.
fn risen(second: f64) -> f64 {
    let mut previous = 0.0;
    let mut stored = 0.0;
    for time in [1.0, 2.0, 3.0, 4.0, 4.5, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0] {
        if time <= second {
            stored += (time - previous) * 1.0e4 * time;
            previous = time;
        }
    }
    stored
}

#[test]
fn a_current_switches_beside_a_heat_flux_that_rises() {
    let model = current_signal(&switched(4.5, 18000.0, 0.0, "A", "right")).replace(
        "include excitation.supply",
        "include excitation.supply; include excitation.rising",
    ) + RISING_FLUX;
    assert_stored(&seconds(ELECTROTHERMAL, &model).0, |second| {
        off_at(4.5)(second) + risen(second)
    });
}

#[test]
fn a_heat_source_switches_beside_a_heat_flux_that_rises() {
    let source = switched(4.5, JOULE_W_PER_M3, 0.0, "W/m^3", "right");
    let model = format!(
        "
    signal source : heat_generation_density over time {{ {source} }}
    excitation source {{ heat_generation {{ target = geometry.bar.region.body; signal = signal.source }} }}
    load insulated {{ thermal.heat_flux {{ target = geometry.bar.region.end_b; value = 0 W/m^2 }} }}
    load_case heated {{ include excitation.source; include excitation.rising }}{RISING_FLUX}"
    );
    assert_stored(&seconds("thermal transient", &model).0, |second| {
        off_at(4.5)(second) + risen(second)
    });
}

#[test]
fn a_force_switches_beside_another_one_that_lasts() {
    // Forces spread over the volume push the bar sideways along its symmetry plane without
    // bending it: 78.5 kN/m³ on 7850 kg/m³ is 10 m/s². One acts until 0.45 ms; the other, without a
    // sample there, acts all the time.
    let model = "
    constraint slide { structural.symmetry { target = geometry.bar.region.end_a } }
    signal brief : body_force_density over time {
        samples = [{ at = 0 s, value = [0, 78500, 0] N/m^3 }, { at = 2 ms, value = [0, 0, 0] N/m^3 }]
        jumps = [{ at = 0.45 ms, left = [0, 78500, 0] N/m^3, right = [0, 0, 0] N/m^3, continuity = right }]
        interpolation = linear
        extrapolation = reject
        frame = global
    }
    signal lasting : body_force_density over time {
        samples = [{ at = 0 s, value = [0, 78500, 0] N/m^3 }, { at = 2 ms, value = [0, 78500, 0] N/m^3 }]
        interpolation = linear
        extrapolation = reject
        frame = global
    }
    excitation brief { body_force { target = geometry.bar.region.body; signal = signal.brief } }
    excitation lasting { body_force { target = geometry.bar.region.body; signal = signal.lasting } }
    load_case pushed { include excitation.brief; include excitation.lasting }
    initial at_rest {
        structural.velocity { target = whole_model; uniform = [0 m/s, 0 m/s, 0 m/s]; frame = global }
    }";
    let study = push("", "")
        .replace("end_time = 2 ms", "end_time = 1 ms")
        .replace("time_step = 0.2 ms", "time_step = 0.1 ms");
    let (on, end) = (4.5e-4, 1.0e-3);
    let expected = 10.0 * (on * on / 2.0 + on * (end - on)) + 10.0 * end * end / 2.0;
    for node in displacements(&bar(model, &study), &[end]).remove(0) {
        assert_close(node[1], expected, 1.0e-6 * expected);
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

/// The bar held at one end, with an axial pull and its own weight: 77 kN/m³ · 0.01 m³ = 770 N.
const PULL_AND_WEIGHT: &str = "
    constraint clamp { structural.fixed { target = geometry.bar.region.end_a } }
    load pull { force on geometry.bar.region.end_b = [1000, 0, 0] N }
    load weight { body_force on geometry.bar.region.body = [0, -77, 0] kN/m^3 }
    load_case pulled { include load.pull }
    load_case weighed { include load.weight }";

fn static_step(inside: &str, beside: &str) -> String {
    format!(
        "    analysis response {{
        structural static {{
            {inside}
        }}
        {beside}
    }}
    output displacement = analysis.response.field.node.displacement"
    )
}

fn assert_applied(study: &str, expected: [f64; 3]) {
    let payload = solved(&bar(PULL_AND_WEIGHT, study));
    let applied = &payload["load_balance"][0]["applied_force_n"];
    for (axis, expected) in expected.into_iter().enumerate() {
        assert_close(applied[axis].as_f64().unwrap(), expected, 1.0e-6);
    }
}

#[test]
fn a_step_applies_the_load_cases_it_lists_beside_or_inside_its_procedure() {
    let weight = "load_cases = [load_case.weighed]";
    assert_applied(&static_step("", ""), [1000.0, -770.0, 0.0]);
    assert_applied(&static_step(weight, ""), [0.0, -770.0, 0.0]);
    assert_applied(&static_step("", weight), [0.0, -770.0, 0.0]);
}

#[test]
fn an_empty_load_case_list_applies_no_load_beside_or_inside_the_procedure() {
    // A static step without any load stops with its own message; the pull and the weight are gone.
    for (inside, beside) in [("load_cases = []", ""), ("", "load_cases = []")] {
        let (success, stdout, stderr) =
            command("run", &bar(PULL_AND_WEIGHT, &static_step(inside, beside)));
        assert!(!success, "{stdout}");
        assert!(stderr.contains("applies no load"), "{stderr}");
        assert!(
            stderr.contains("`load_cases = []`") && stderr.contains("remove the line"),
            "{stderr}"
        );
    }
}

#[test]
fn a_selected_initial_condition_starts_the_step_from_beside_the_procedure() {
    let payload = solved(&bar(
        INSULATED,
        &warm_up("", "initial_conditions = [model.initial.hot]"),
    ));
    assert_close(measured(&payload), WARMED_K, 1.0e-6);
}

#[test]
fn a_condition_selected_beside_a_steady_step_keeps_what_heats_the_bar() {
    let model = format!("{HOT}{VOLTAGE}{HELD_AND_COOLED}");
    let study = steady_step("electrothermal steady", "").replacen(
        "    }\n    output",
        &format!("        {SELECTED}\n    }}\n    output"),
        1,
    );
    assert!(study.contains(SELECTED));
    assert_close(
        case_measured(&solved(&bar(&model, &study))),
        held_and_cooled_mean_k(100_000.0 + JOULE_W_PER_M3),
        LINEAR_SOLVE_K,
    );
}

#[test]
fn a_structural_transient_starts_from_the_condition_it_selects() {
    // A bar pushed sideways, free to slide on its symmetry plane. The motion is linear in the
    // start, so an initial 1 m/s along the slide adds v·t to every node, whatever the bar does
    // under the push. The model also declares a temperature, which this step doesn't select.
    let model = "
    constraint slide { structural.symmetry { target = geometry.bar.region.end_a } }
    load push { force on geometry.bar.region.end_b = [0, 100000, 0] N }
    load_case pushed { include load.push }
    initial at_rest {
        structural.velocity { target = whole_model; uniform = [0 m/s, 0 m/s, 0 m/s]; frame = global }
    }
    initial moving {
        structural.velocity { target = whole_model; uniform = [0 m/s, 1 m/s, 0 m/s]; frame = global }
    }
    initial room_temperature {
        thermal.temperature { target = geometry.bar.region.body; uniform = 293.15 K }
    }";
    let end = 1.0e-3;
    let from = |inside: &str, beside: &str| {
        let study = push(inside, beside).replace("end_time = 2 ms", "end_time = 1 ms");
        displacements(&bar(model, &study), &[end]).remove(0)
    };
    let resting = from("", "initial_conditions = [model.initial.at_rest]");
    let moving = "initial_conditions = [model.initial.moving]";
    for (inside, beside) in [(moving, ""), ("", moving)] {
        let moved = from(inside, beside);
        assert_eq!(moved.len(), resting.len());
        for (moved, resting) in moved.iter().zip(&resting) {
            assert_close(moved[0] - resting[0], 0.0, 1.0e-6 * end);
            assert_close(moved[1] - resting[1], end, 1.0e-6 * end);
            assert_close(moved[2] - resting[2], 0.0, 1.0e-6 * end);
        }
    }
}

#[test]
fn a_sudden_pull_on_a_resting_bar_peaks_at_twice_the_static_stretch() {
    // Without damping the free end swings between 0 and 2·F·L/(E·A) with the period 4·L/c,
    // c = sqrt(E/ρ), so it peaks at 2·L/c = 0.396 ms. The swing is a triangle in time: rounding
    // its tip over one element, a tenth of the bar, takes 2.5 % off the peak, and the nearest
    // 0.02 ms step another 2.5 %. Together they move the peak by up to 0.04 ms.
    let model = "
    constraint clamp { structural.fixed { target = geometry.bar.region.end_a } }
    load pull { force on geometry.bar.region.end_b = [1000, 0, 0] N }
    load_case pulled { include load.pull }
    initial at_rest {
        structural.velocity { target = whole_model; uniform = [0 m/s, 0 m/s, 0 m/s]; frame = global }
    }";
    let study = push("", "initial_conditions = [model.initial.at_rest]")
        .replace("end_time = 2 ms", "end_time = 0.8 ms")
        .replace("time_step = 0.2 ms", "time_step = 0.02 ms");
    let times: Vec<f64> = (1..=40).map(|step| f64::from(step) * 2.0e-5).collect();
    let (time, stretch) = times
        .iter()
        .zip(displacements(&bar(model, &study), &times))
        .map(|(time, nodes)| (*time, nodes.iter().map(|node| node[0]).fold(0.0, f64::max)))
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap();
    let peak = 2.0 * 1000.0 / (200.0e9 * 0.01);
    assert_close(stretch, peak, 0.05 * peak);
    assert_close(time, 2.0 / (200.0e9_f64 / 7850.0).sqrt(), 4.0e-5);
}

#[test]
fn a_bar_declared_at_rest_with_an_end_moved_from_the_start_runs_as_one_without_a_start() {
    // The moved end sends its displacement through the bar at c = sqrt(E/ρ), so until the wave
    // reaches the clamp the mean displacement is c·t/L of what the end moved.
    let moved_end = 1.0e-3;
    let model = "
    constraint clamp { structural.fixed { target = geometry.bar.region.end_a } }
    constraint pull { structural.prescribed { target = geometry.bar.region.end_b; frame = global; ux = 1 mm } }";
    let rest = "
    initial rest { structural.displacement { target = whole_model; uniform = [0 mm, 0 mm, 0 mm]; frame = global } }";
    let time = 1.0e-4;
    let run = |model: &str, inside: &str, beside: &str| {
        let study = push(inside, beside)
            .replace("end_time = 2 ms", "end_time = 0.1 ms")
            .replace("time_step = 0.2 ms", "time_step = 0.01 ms");
        displacements(&bar(model, &study), &[0.0, time])
    };
    let undeclared = run(model, "", "");
    let largest = |nodes: &[[f64; 3]]| nodes.iter().map(|node| node[0]).fold(0.0, f64::max);
    assert_close(largest(&undeclared[0]), moved_end, 1.0e-12);
    let mean = undeclared[1].iter().map(|node| node[0]).sum::<f64>() / undeclared[1].len() as f64;
    let travelled = (200.0e9_f64 / 7850.0).sqrt() * time;
    assert_close(mean, travelled * moved_end, 0.05 * moved_end);

    let declared = format!("{model}{rest}");
    let select = "initial_conditions = [model.initial.rest]";
    for (inside, beside) in [("", ""), (select, ""), ("", select)] {
        assert_eq!(run(&declared, inside, beside), undeclared);
    }
}

/// Copper on steel, heated by nothing: `initial` declares the starts and `select` picks from them.
fn stacked(initial: &str, select: &str) -> Vec<f64> {
    let example = repository().join("docs/simulation/examples/two-material-conduction.fea");
    let example = fs::read_to_string(example).unwrap();
    let (setup, _) = example.split_once("    constraint hot {").unwrap();
    let mean = |region: &str| {
        format!(
            "
    output {region} = mean(analysis.settle.field.node.temperature, over = geometry.stack.region.{region})
    assessment {region}_level {{ value = output.{region}; maximum = 1000 K; evidence = authored_samples }}"
        )
    };
    let payload = solved(&format!(
        "{setup}    load insulated {{
        thermal.heat_flux {{ target = geometry.stack.region.hot_face; value = 0 W/m^2 }}
    }}
    {initial}
}}
study settle {{
    geometry = geometry.stack
    mesh = mesh.stack
    model = model.stacked_conduction
    analysis settle {{
        thermal transient {{ start_time = 0 s; end_time = 1 ms; time_step = 0.5 ms }}
        {select}
    }}{}{}
}}
",
        mean("copper"),
        mean("steel")
    ));
    payload["assessments"]
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| entry["result"]["measured"]["value_si"].as_f64().unwrap())
        .collect()
}

#[test]
fn a_condition_that_no_step_selects_leaves_no_trace_on_another_body() {
    let start = |name: &str, region: &str, kelvin: u32| {
        format!(
            "
    initial {name} {{
        thermal.temperature {{ target = geometry.stack.region.{region}; uniform = {kelvin} K }}
    }}"
        )
    };
    let warm = start("warm", "copper", 400);
    let alone = stacked(&warm, "");
    let selected = stacked(
        &format!("{warm}{}", start("tepid", "steel", 350)),
        "initial_conditions = [model.initial.warm]",
    );
    assert_eq!(selected, alone);
    // The steel starts at its 300 K reference temperature, not at the 350 K of the other condition.
    assert!(selected[1] < 350.0, "{selected:?}");
}

#[test]
fn choosing_load_cases_keeps_the_initial_condition_and_the_held_face() {
    // Without the heat load the bar stays at its 400 K start, held at 400 K at one end.
    let model = format!(
        "{INSULATED}\n    constraint held {{ thermal.temperature {{ target = geometry.bar.region.end_a; value = 400 K }} }}"
    );
    let payload = solved(&bar(&model, &warm_up("", "load_cases = []")));
    assert_close(measured(&payload), 400.0, 1.0e-6);
}

#[test]
fn the_step_decides_between_two_initial_conditions_on_one_body() {
    let model = format!(
        "{INSULATED}\n    initial cold {{ thermal.temperature {{ target = geometry.bar.region.body; uniform = 300 K }} }}"
    );
    for (inside, beside) in [
        ("initial_conditions = [model.initial.cold]", ""),
        ("", "initial_conditions = [model.initial.cold]"),
    ] {
        let payload = solved(&bar(&model, &warm_up(inside, beside)));
        assert_close(measured(&payload), WARMED_K - 100.0, 1.0e-6);
    }
    for verb in ["check", "run"] {
        let (success, stdout, _) = command(verb, &bar(&model, &warm_up("", "")));
        assert!(!success, "{stdout}");
        assert!(
            stdout.contains("fea.admission.initial_condition_conflict"),
            "{stdout}"
        );
    }
}

/// The text between the backticks of `message`, in order.
fn quoted(message: &str) -> Vec<&str> {
    message.split('`').skip(1).step_by(2).collect()
}

/// The reason a refused run gives, from the step it names to the end of the line.
fn stop_message(source: &str) -> String {
    let (success, stdout, stderr) = command("run", source);
    assert!(!success, "{stdout}");
    let text = format!("{stdout}\n{stderr}");
    let start = text
        .find("The step `heat` can't use the load `pull`.")
        .unwrap_or_else(|| panic!("{text}"));
    text[start..].lines().next().unwrap().to_string()
}

/// Each refusal of a load that a heat step can't use ends in lines to copy. Written into the
/// refused study, they let it run to the hand value.
#[test]
fn the_message_about_a_load_a_heat_step_cannot_use_gives_lines_that_work() {
    let held = "
    constraint held { thermal.temperature { target = geometry.bar.region.end_a; value = 400 K } }
    load film { thermal.convection { target = geometry.bar.region.end_b; ambient_temperature = 373.15 K; coefficient = 1000 W/m^2/K } }";
    let gen = "
    load gen { heat_generation on geometry.bar.region.body = 1e5 W/m^3 }";
    let pull = "
    load pull { force on geometry.bar.region.end_b = [1000, 0, 0] N }";
    let step = |line: &str| {
        steady_step("thermal steady", "").replacen(
            "    analysis heat {\n",
            &format!("    analysis heat {{\n        {line}\n"),
            1,
        )
    };
    let runs = |model: &str, line: &str, heat: f64| {
        let payload = solved(&bar(model, &step(line)));
        assert_close(
            measured(&payload),
            held_and_cooled_mean_k(heat),
            LINEAR_SOLVE_K,
        );
    };

    // Another load case holds loads the step can use.
    let model = format!(
        "{held}{gen}{pull}
    load_case heater {{ include load.gen }}
    load_case mech {{ include load.pull }}"
    );
    let message = stop_message(&bar(&model, &step("")));
    let line = quoted(&message)[2];
    assert_eq!(line, "load_cases = [load_case.heater]", "{message}");
    runs(&model, line, 1.0e5);

    // No load case does.
    let model = format!(
        "{held}{pull}
    load_case mech {{ include load.pull }}"
    );
    let message = stop_message(&bar(&model, &step("")));
    let line = quoted(&message)[2];
    assert_eq!(line, "load_cases = []", "{message}");
    runs(&model, line, 0.0);

    // One load case mixes both kinds, one of them written as an `excitation`.
    let pull = "
    signal pulling : force over constant { value = 1000 N }
    excitation pull {
        force {
            target = geometry.bar.region.end_b
            signal = signal.pulling
            direction = global([1, 0, 0])
        }
    }";
    let mixed = "
    load_case all { include load.gen; include excitation.pull }";
    let model = format!("{held}{gen}{pull}{mixed}");
    let message = stop_message(&bar(&model, &step("")));
    let [_, _, "all", heat, other, line] = quoted(&message)[..] else {
        panic!("{message}")
    };
    let split = format!("{held}{gen}{pull}\n    {heat}\n    {other}");
    runs(&split, line, 1.0e5);

    // The model has no load case.
    let pull = "
    load pull { force on geometry.bar.region.end_b = [1000, 0, 0] N }";
    let model = format!("{held}{gen}{pull}");
    let message = stop_message(&bar(&model, &step("")));
    let [_, _, heat, other, line] = quoted(&message)[..] else {
        panic!("{message}")
    };
    runs(&format!("{model}\n    {heat}\n    {other}"), line, 1.0e5);
}

#[test]
fn a_static_step_solves_the_same_with_a_start_it_does_not_have() {
    let model = "
    constraint clamp { structural.fixed { target = geometry.bar.region.end_a } }
    initial bent {
        structural.displacement { target = whole_model; uniform = [0 mm, 5 mm, 0 mm]; frame = global }
    }
    load pull { force on geometry.bar.region.end_b = [1000, 0, 0] N }
    load_case pulled { include load.pull }";
    let largest = |beside: &str| {
        let study = format!(
            "{}
    output largest = max(magnitude(output.displacement), over = geometry.bar.region.body)
    assessment level {{ value = output.largest; maximum = 1 m; evidence = authored_samples }}",
            static_step("", beside)
        );
        measured(&solved(&bar(model, &study)))
    };
    // F·L/(E·A) = 1000 N · 1 m / (200 GPa · 0.01 m²); the clamp holds back a little of it.
    let plain = largest("");
    assert_close(plain, 5.0e-7, 1.0e-8);
    assert_close(
        largest("initial_conditions = [model.initial.bent]"),
        plain,
        1.0e-12 * plain,
    );
}

#[test]
fn an_acoustic_transient_says_that_it_starts_from_rest() {
    let example = repository().join("docs/simulation/examples/acoustic-duct-pulse.fea");
    let source = fs::read_to_string(example).unwrap();
    let selected = source
        .replacen(
            "    constraint drive {",
            "    initial start { acoustic.pressure { target = whole_model; uniform = 1 Pa } }
    constraint drive {",
            1,
        )
        .replacen(
            "time_step = 10 us } }",
            "time_step = 10 us }
        initial_conditions = [model.initial.start] }",
            1,
        );
    assert!(selected.contains("initial start") && selected.contains("[model.initial.start]"));
    let (success, stdout, stderr) = command("check", &selected);
    let text = format!("{stdout}\n{stderr}");
    assert!(!success, "{text}");
    assert!(
        text.contains("acoustic transients start from rest"),
        "{text}"
    );
}

#[test]
fn an_electric_output_over_time_names_the_outputs_a_warm_up_gives() {
    let model = format!("{INSULATED}{VOLTAGE}");
    let study = |joule: &str| {
        let step = warm_up("", "").replace("thermal transient", "electrothermal transient");
        let (step, _) = step.split_once("    assessment").unwrap();
        bar(
            &model,
            &format!(
                "{step}    output joule = max(analysis.heat.field.element.joule_power_density, over = geometry.bar.region.body)
    output warming = sample(output.mean_temperature, over = time, at = [0 s, 5 s, 10 s])
    {joule}"
            ),
        )
    };
    let sampled = study("output heating = sample(output.joule, over = time, at = [5 s, 10 s])");
    let (success, stdout, stderr) = command("check", &sampled);
    let text = format!("{stdout}\n{stderr}");
    assert!(!success, "{text}");
    assert!(
        text.contains("heating")
            && text.contains("at its end time only")
            && text.contains("without `sample`"),
        "{text}"
    );
    // What the message offers instead runs: the value at the end and the temperature over time.
    let payload = solved(&study(
        "assessment heat { value = output.joule; maximum = 1 MW/m^3; evidence = authored_samples }",
    ));
    let conduction = payload["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|case| case["case_id"] == "heat/conduction")
        .unwrap_or_else(|| panic!("{payload:#}"));
    assert_close(
        measured(&conduction["result"]),
        JOULE_W_PER_M3,
        1.0e-6 * JOULE_W_PER_M3,
    );
}
