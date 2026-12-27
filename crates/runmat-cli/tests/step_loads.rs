//! Which loads an analysis takes. A clamped steel bar (1 m x 0.1 m x 0.1 m, E = 200 GPa,
//! alpha = 12e-6 /K, k = 45 W/m/K) with both ends at 373.15 K and a heater of q = 10000 W/m^3
//! inside has the parabolic temperature 373.15 K + q x (L - x) / (2 k): on average
//! 80 K + q L^2 / (12 k) = 98.52 K above its stress-free temperature.

use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use tempfile::TempDir;

const UNUSABLE: &str = "fea.admission.unusable_load";
const SECOND_TEMPERATURE: &str = "fea.admission.second_temperature";
const UNUSED_CASE: &str = "fea.admission.unused_load_case";
const MEAN_RISE_K: f64 = 80.0 + 10_000.0 / (12.0 * 45.0);

const CLAMPED: &str = "
    constraint clamp_a { structural.fixed { target = geometry.bar.region.end_a } }
    constraint clamp_b { structural.fixed { target = geometry.bar.region.end_b } }";
const HOT_WALLS: &str = "
    constraint hot_a { thermal.temperature { target = geometry.bar.region.end_a; value = 373.15 K } }
    constraint hot_b { thermal.temperature { target = geometry.bar.region.end_b; value = 373.15 K } }";
const HEATER: &str = "
    load heater { heat_generation on geometry.bar.region.body = 10000 W/m^3 }";
const WEIGHT: &str = "
    load weight { body_force on geometry.bar.region.body = [0, -77, 0] kN/m^3 }";

fn heat_then_stress(heat: &str, stress: &str) -> String {
    format!(
        "analysis heat {{ thermal steady {{ {heat} }} retain warmed }}
    analysis stress after analysis.heat {{ thermomechanical preload {{
        temperature = analysis.heat.state.warmed
        {stress}
    }} }}"
    )
}

fn study(model: &str, analyses: &str) -> String {
    format!(
        r#"import {{ steel }} from "./materials.module"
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
    thermomechanical {{ reference_temperature = 293.15 K }}
    assign material.steel to geometry.bar.region.body{model}
}}
study bar {{
    geometry = geometry.bar
    mesh = mesh.bar
    model = model.bar
    {analyses}
    output displacement = analysis.stress.field.node.displacement
    output longest = max(magnitude(output.displacement), over = geometry.bar.region.body)
}}
"#
    )
}

const MATERIAL: &str = "material steel = {
    mass_density = 7850 kg/m^3
    elastic = { youngs_modulus = 200 GPa, poisson_ratio = 0.3 }
    thermal = {
        reference_temperature = 293.15 K
        modulus_temperature_coefficient = 0 K^-1
        conductivity = 45 W/m/K
        specific_heat = 500 J/kg/K
        expansion_coefficient = 0.000012 K^-1
    }
}
";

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

/// Runs `args` in a project that holds the study and `script`.
fn in_project(source: &str, script: &str, args: &[&str]) -> Output {
    let temp = TempDir::new().unwrap();
    let project = temp.path().join("project");
    fs::create_dir_all(project.join("geometry")).unwrap();
    fs::copy(
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../docs/simulation/examples/geometry/bar.step"),
        project.join("geometry/bar.step"),
    )
    .unwrap();
    fs::write(project.join("materials.module"), MATERIAL).unwrap();
    fs::write(project.join("study.fea"), source).unwrap();
    fs::write(project.join("read.m"), script).unwrap();
    runmat(&temp, &project, args)
}

/// Whether `verb` accepts the study, and its JSON report.
fn command(verb: &str, source: &str) -> (bool, Value) {
    let output = in_project(source, "", &[verb, "study.fea", "--json"]);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let payload = serde_json::from_str(stdout.trim()).unwrap_or_else(|error| {
        panic!(
            "{verb} gave no JSON ({error}):\n{source}\n{stdout}\n{}",
            String::from_utf8_lossy(&output.stderr)
        )
    });
    (output.status.success(), payload)
}

/// The largest axial displacement of a node, as printed with 16 digits.
fn longest_axial_displacement_m(source: &str) -> f64 {
    let script = "run = fea.run(\"study.fea\");
field = fea.field(fea.results(run.step(\"stress\")), fea.StructuralField.displacement());
first = 1;
longest = 0;
more = true;
while more
    page = fea.fieldPage(field, first, 3000);
    values = page.values(:);
    longest = max(longest, max(abs(values(1:3:end))));
    more = numel(values) == 3000;
    first = first + 3000;
end
fprintf(\"%.15e\\n\", longest);
";
    let output = in_project(source, script, &["run", "read.m"]);
    let stdout = String::from_utf8_lossy(&output.stdout);
    stdout.trim().parse().unwrap_or_else(|error| {
        panic!(
            "{error}: {stdout}\n{}",
            String::from_utf8_lossy(&output.stderr)
        )
    })
}

fn messages(payload: &Value, code: &str) -> Vec<String> {
    payload["diagnostics"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|diagnostic| diagnostic["code"] == code)
        .map(|diagnostic| diagnostic["message"].as_str().unwrap().to_string())
        .collect()
}

/// The support forces of a study that `check` accepts with exactly `warnings` and `run` solves.
#[track_caller]
fn support_forces_n(source: &str, warnings: &[&str]) -> Vec<[f64; 3]> {
    let (accepted, checked) = command("check", source);
    assert!(accepted, "{source}\n{checked:#}");
    assert_eq!(messages(&checked, UNUSED_CASE), warnings, "{source}");
    let (solved, payload) = command("run", source);
    assert!(solved, "{source}\n{payload:#}");
    payload["load_balance"][0]["supports"]
        .as_array()
        .unwrap_or_else(|| panic!("{payload:#}"))
        .iter()
        .map(|support| [0, 1, 2].map(|axis| support["reaction_force_n"][axis].as_f64().unwrap()))
        .collect()
}

/// The refusals with this code, which `check` and `run` both give.
#[track_caller]
fn refused(source: &str, code: &str) -> Vec<String> {
    let [checked, run] = ["check", "run"].map(|verb| {
        let (success, payload) = command(verb, source);
        assert!(!success, "{verb} accepts\n{source}");
        messages(&payload, code)
    });
    assert_eq!(checked, run, "{source}");
    checked
}

#[track_caller]
fn assert_wall_force(force: &[f64; 3]) {
    // E alpha A times the mean rise; the fixed ends can't widen, which adds up to 5 %.
    let hand = 200.0e9 * 12.0e-6 * 0.01 * MEAN_RISE_K;
    let wall = force[0].abs();
    assert!(
        (hand..hand * 1.05).contains(&wall),
        "{wall} N, by hand {hand} N"
    );
}

#[test]
fn a_heater_heats_the_part_and_the_stress_step_leaves_it_out() {
    let model = format!("{CLAMPED}{HOT_WALLS}{HEATER}");
    let written_out = support_forces_n(
        &study(&model, &heat_then_stress("", "load_cases = []")),
        &[],
    );
    assert_wall_force(&written_out[0]);
    assert_eq!(
        support_forces_n(&study(&model, &heat_then_stress("", "")), &[]),
        written_out
    );
}

#[test]
fn each_step_takes_its_loads_from_a_shared_case() {
    let loads = format!("{CLAMPED}{HOT_WALLS}{HEATER}{WEIGHT}");
    let split = format!(
        "{loads}
    load_case heated {{ include load.heater }}
    load_case weighed {{ include load.weight }}"
    );
    let written_out = support_forces_n(
        &study(
            &split,
            &heat_then_stress(
                "load_cases = [load_case.heated]",
                "load_cases = [load_case.weighed]",
            ),
        ),
        &[],
    );
    assert_wall_force(&written_out[0]);
    // 77 kN/m^3 in 0.01 m^3 is 770 N, carried by both walls.
    let weight: f64 = written_out.iter().map(|force| force[1]).sum();
    assert!((weight - 770.0).abs() < 1.0, "{weight} N");

    // No declared case, one case for both, and that case listed in both steps.
    let shared = format!(
        "{loads}
    load_case both {{ include load.heater; include load.weight }}"
    );
    let both = "load_cases = [load_case.both]";
    for source in [
        study(&loads, &heat_then_stress("", "")),
        study(&shared, &heat_then_stress("", "")),
        study(&shared, &heat_then_stress(both, both)),
        study(&split, &heat_then_stress("", "")),
    ] {
        assert_eq!(support_forces_n(&source, &[]), written_out, "{source}");
    }
}

#[test]
fn a_listed_case_a_step_cannot_use_is_named_and_changes_nothing() {
    let model = format!(
        "{CLAMPED}{HOT_WALLS}{HEATER}{WEIGHT}
    load_case heated {{ include load.heater }}
    load_case weighed {{ include load.weight }}"
    );
    let heated = "load_cases = [load_case.heated]";
    let without = support_forces_n(
        &study(
            &model,
            &heat_then_stress(heated, "load_cases = [load_case.weighed]"),
        ),
        &[],
    );
    let with = support_forces_n(
        &study(
            &model,
            &heat_then_stress(
                heated,
                "load_cases = [load_case.heated, load_case.weighed]",
            ),
        ),
        &["study `bar`: `stress` lists `load_case.heated` but can't use any of its loads, so the case has no effect in `stress`. The loads are used in `heat`"],
    );
    assert_eq!(with, without);
}

#[test]
fn a_load_no_step_can_use_is_refused_with_its_name() {
    let supply = "
    load supply { electric_current on geometry.bar.region.end_b = 1 A }";
    let model = format!("{CLAMPED}{HOT_WALLS}{HEATER}{supply}");
    let [message]: [String; 1] = refused(&study(&model, &heat_then_stress("", "")), UNUSABLE)
        .try_into()
        .unwrap();
    assert!(
        message
            .contains("`load.supply` (electric_current), which is applied in `heat` and `stress`"),
        "{message}"
    );

    // A stress study that never calculates a temperature.
    let model = format!(
        "{CLAMPED}{HEATER}{WEIGHT}
    load_case both {{ include load.heater; include load.weight }}
    load_case weighed {{ include load.weight }}"
    );
    for selection in ["", "load_cases = [load_case.both]"] {
        let analyses = format!("analysis stress {{ structural static {{ {selection} }} }}");
        let [message]: [String; 1] = refused(&study(&model, &analyses), UNUSABLE)
            .try_into()
            .unwrap();
        assert!(
            message.contains("`load.heater` (heat_generation), which is applied in `stress`"),
            "{message}"
        );
    }
    // A load that no step applies is no fault of the study.
    support_forces_n(
        &study(
            &model,
            "analysis stress { structural static { load_cases = [load_case.weighed] } }",
        ),
        &[],
    );
}

#[test]
fn a_heater_in_a_bar_that_can_grow_lengthens_it() {
    let model = format!(
        "
    constraint hold {{ structural.fixed {{ target = geometry.bar.region.end_a }} }}{HOT_WALLS}{HEATER}"
    );
    let longest =
        |stress| longest_axial_displacement_m(&study(&model, &heat_then_stress("", stress)));
    let grown = longest("");
    assert_eq!(grown, longest("load_cases = []"));
    // The far end moves by alpha L times the mean rise. The end that can't widen changes that
    // by less than 2 %.
    let hand = 12.0e-6 * MEAN_RISE_K;
    assert!(
        (hand * 0.98..hand * 1.02).contains(&grown),
        "{grown} m, by hand {hand} m"
    );
}

#[test]
fn a_prescribed_temperature_beside_a_solved_one_is_refused_with_both_ways_out() {
    let model = format!(
        "{CLAMPED}{HOT_WALLS}
    load warm {{ temperature_field on geometry.bar.region.body = 350 K }}"
    );
    let [message]: [String; 1] = refused(
        &study(&model, &heat_then_stress("", "")),
        SECOND_TEMPERATURE,
    )
    .try_into()
    .unwrap();
    for part in ["`load.warm`", "`load_cases`", "`thermomechanical steady`"] {
        assert!(message.contains(part), "{message}");
    }
}
