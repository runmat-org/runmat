//! Heat over time through two parts with a thermal resistance between them, from the source file
//! to the judged values. The parts are the 10 mm copper and steel blocks of
//! `docs/simulation/examples/two-material-conduction.fea`, heated evenly on top, so the solution
//! depends on the height only and the test solves that line itself with the same time steps.
//! A second study holds a side of each block, where the heat through the joint is known.

use serde_json::Value;
use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};
use tempfile::TempDir;

const PAIR: &str = "primary = geometry.stack.region.under; secondary = geometry.stack.region.top";
const BLOCK_M: f64 = 0.01;
/// Conductivity in W/m/K and heat capacity in J/m^3/K of the example's materials.
const STEEL: (f64, f64) = (45.0, 7850.0 * 500.0);
const COPPER: (f64, f64) = (400.0, 8960.0 * 385.0);
const CONDUCTANCE: f64 = 5000.0;
const FLUX: f64 = 50_000.0;
const AIR_K: f64 = 350.0;
const AIR_COEFFICIENT: f64 = 400.0;
const COLD_K: f64 = 300.0;
const STEP_S: f64 = 50.0;
const EARLY_S: f64 = 50.0;
const END_S: f64 = 400.0;
/// Between the blocks' quadratic elements and the fine line, at any time read here.
const TOLERANCE_K: f64 = 0.02;

/// What heats the top of the copper block: a flux, and air with a film coefficient.
#[derive(Clone, Copy)]
struct Heating {
    flux: f64,
    air_coefficient: f64,
}

/// Temperatures of the heated face, the copper's underside and the steel's top.
type Heights = [f64; 3];

/// The heated line at `EARLY_S` and `END_S`: finite volumes and backward Euler steps.
fn line(heating: Heating) -> [Heights; 2] {
    const PER_BLOCK: usize = 100;
    const CELLS: usize = 2 * PER_BLOCK;
    let width = BLOCK_M / PER_BLOCK as f64;
    let of = |cell: usize| if cell < PER_BLOCK { STEEL } else { COPPER };
    let half = |cell: usize| width / 2.0 / of(cell).0;
    let between = |cell: usize| {
        let joint = f64::from(u8::from(cell + 1 == PER_BLOCK)) / CONDUCTANCE;
        1.0 / (half(cell) + joint + half(cell + 1))
    };
    // Heat into the top cell: its share of the flux, and the air through film and half cell.
    let share = 1.0 / (1.0 + heating.air_coefficient * half(CELLS - 1));
    let film = heating.air_coefficient * share;
    let mut temperature = vec![COLD_K; CELLS];
    let mut read = Vec::new();
    for step in 1..=(END_S / STEP_S) as usize {
        let mut diagonal = vec![0.0; CELLS];
        let mut right = vec![0.0; CELLS];
        for cell in 0..CELLS {
            let stored = of(cell).1 * width / STEP_S;
            diagonal[cell] += stored;
            right[cell] += stored * temperature[cell];
            if cell + 1 < CELLS {
                diagonal[cell] += between(cell);
                diagonal[cell + 1] += between(cell);
            }
        }
        diagonal[0] += 1.0 / half(0);
        right[0] += COLD_K / half(0);
        diagonal[CELLS - 1] += film;
        right[CELLS - 1] += film * AIR_K + share * heating.flux;
        for cell in 1..CELLS {
            let factor = between(cell - 1) / diagonal[cell - 1];
            diagonal[cell] -= factor * between(cell - 1);
            right[cell] += factor * right[cell - 1];
        }
        temperature[CELLS - 1] = right[CELLS - 1] / diagonal[CELLS - 1];
        for cell in (0..CELLS - 1).rev() {
            temperature[cell] =
                (right[cell] + between(cell) * temperature[cell + 1]) / diagonal[cell];
        }
        let time = step as f64 * STEP_S;
        if time == EARLY_S || time == END_S {
            let top = temperature[CELLS - 1];
            let into_top = share * heating.flux + film * (AIR_K - top);
            let across =
                between(PER_BLOCK - 1) * (temperature[PER_BLOCK] - temperature[PER_BLOCK - 1]);
            read.push([
                top + into_top * half(CELLS - 1),
                temperature[PER_BLOCK] - across * half(PER_BLOCK),
                temperature[PER_BLOCK - 1] + across * half(PER_BLOCK - 1),
            ]);
        }
    }
    read.try_into().unwrap()
}

/// The example's blocks with the given parts of the model and of the study.
fn project(model: &str, study: &str) -> TempDir {
    let temp = TempDir::new().unwrap();
    let examples = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../docs/simulation/examples");
    let project = temp.path().join("project");
    fs::create_dir_all(project.join("geometry")).unwrap();
    let read = |file: &str| fs::read_to_string(examples.join(file)).unwrap();
    // The two faces that meet and the sides at x = 0 have no name in the example's file.
    let mut step = read("geometry/stacked-blocks.step");
    for (from, to) in [
        ("#353 = ADVANCED_FACE(''", "#353 = ADVANCED_FACE('Under'"),
        ("#709 = ADVANCED_FACE(''", "#709 = ADVANCED_FACE('Top'"),
        (
            "#39 = ADVANCED_FACE(''",
            "#39 = ADVANCED_FACE('Copper side'",
        ),
        (
            "#388 = ADVANCED_FACE(''",
            "#388 = ADVANCED_FACE('Steel side'",
        ),
    ] {
        assert_eq!(step.matches(from).count(), 1, "{from}");
        step = step.replace(from, to);
    }
    fs::write(project.join("geometry/stacked-blocks.step"), step).unwrap();
    let materials = "two-material-conduction.materials.module";
    fs::write(project.join(materials), read(materials)).unwrap();
    fs::write(
        project.join("study.fea"),
        format!(
            r#"import {{ copper, steel }} from "./{materials}"
geometry stack {{
    file = "./geometry/stacked-blocks.step"
    units = mm
    interfaces = shared
    region copper : solid {{ select name "Copper"; expect exactly_one }}
    region steel : solid {{ select name "Steel"; expect exactly_one }}
    region hot_face : face {{ select name "Hot face"; expect exactly_one }}
    region cold_face : face {{ select name "Cold face"; expect exactly_one }}
    region under : face {{ select name "Under"; expect exactly_one }}
    region top : face {{ select name "Top"; expect exactly_one }}
    region copper_side : face {{ select name "Copper side"; expect exactly_one }}
    region steel_side : face {{ select name "Steel side"; expect exactly_one }}
}}
mesh stack on geometry.stack {{
    tetrahedra {{ order = quadratic; target_size = 5 mm; maximum_deviation = 0.1 mm }}
}}
model stack {{
    thermal {{ reference_temperature = {COLD_K} K }}
    assign material.copper to geometry.stack.region.copper
    assign material.steel to geometry.stack.region.steel
{model}
}}
study heat {{
    geometry = geometry.stack
    mesh = mesh.stack
    model = model.stack
{study}
}}
"#
        ),
    )
    .unwrap();
    temp
}

/// The heating over time, with the temperatures of the three heights judged at both times.
fn warm_up() -> String {
    let temperature = "analysis.heat.field.node.temperature";
    let mut study = format!(
        "    analysis heat {{ thermal transient {{ start_time = 0 s; end_time = {END_S} s; time_step = {STEP_S} s }} }}
    output temperature = {temperature}
"
    );
    for (name, value) in [
        (
            "heated",
            format!("mean({temperature}, over = geometry.stack.region.hot_face)"),
        ),
        (
            "under",
            format!("min({temperature}, over = geometry.stack.region.copper)"),
        ),
        (
            "top",
            format!("max({temperature}, over = geometry.stack.region.steel)"),
        ),
    ] {
        study += &format!(
            "    output {name} = {value}
    output {name}_sampled = sample(output.{name}, over = time, at = [{EARLY_S} s])
    output {name}_early = max(output.{name}_sampled, over = time)
    assessment {name}_end {{ value = output.{name}; maximum = 1000 K; evidence = authored_samples }}
    assessment {name}_early {{ value = output.{name}_early; maximum = 1000 K; evidence = authored_samples }}
"
        );
    }
    study
}

fn runmat(temp: &TempDir, args: &[&str]) -> Output {
    let root = temp.path();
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
        // A software graphics driver can take hours to optimize one shader of the results view.
        .env("GALLIVM_PERF", "nopt")
        .output()
        .expect("run runmat")
}

#[track_caller]
fn succeeded(output: Output) -> String {
    let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stdout}\n{stderr}");
    stdout
}

/// The verdict and the judged value of one assessment.
#[track_caller]
fn judged(payload: &Value, id: &str) -> (String, f64) {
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

#[test]
fn a_heated_stack_warms_up_through_a_joint_with_a_temperature_jump() {
    let flux = format!(
        "    load heater {{ thermal.heat_flux {{ target = geometry.stack.region.hot_face; value = {FLUX} W/m^2 }} }}"
    );
    let air = format!(
        "    load air {{ thermal.convection {{ target = geometry.stack.region.hot_face; ambient_temperature = {AIR_K} K; coefficient = {AIR_COEFFICIENT} W/m^2/K }} }}"
    );
    for (joint, loads, air_coefficient) in [
        (
            format!("conjugate_heat_transfer.conductance {{ {PAIR}; coefficient = {CONDUCTANCE} W/m^2/K }}"),
            flux.clone(),
            0.0,
        ),
        (
            format!("conjugate_heat_transfer.resistance {{ {PAIR}; resistance = {} m^2*K/W }}", 1.0 / CONDUCTANCE),
            format!("{flux}\n{air}"),
            AIR_COEFFICIENT,
        ),
    ] {
        let cold = format!(
            "    constraint cold {{ thermal.temperature {{ target = geometry.stack.region.cold_face; value = {COLD_K} K }} }}"
        );
        let model = format!("    interface joint {{ {joint} }}\n{cold}\n{loads}");
        let project = project(&model, &warm_up());
        let solved = succeeded(runmat(&project, &["run", "study.fea", "--json"]));
        let payload: Value = serde_json::from_str(solved.trim()).unwrap();
        let heating = Heating {
            flux: FLUX,
            air_coefficient,
        };
        for (time, heights) in ["early", "end"].into_iter().zip(line(heating)) {
            for (place, expected) in ["heated", "under", "top"].into_iter().zip(heights) {
                let (verdict, actual) = judged(&payload, &format!("{place}_{time}"));
                assert_eq!(verdict, "passed", "{joint}: {place} {time}");
                assert!(
                    (actual - expected).abs() <= TOLERANCE_K,
                    "{joint}: {place} {time} is {actual} K, not {expected} K"
                );
            }
        }
        // At the end all the heat crosses the joint, so the jump there is q / h.
        let end = |place: &str| judged(&payload, &format!("{place}_end")).1;
        let crossing = FLUX + air_coefficient * (AIR_K - end("heated"));
        let jump = end("under") - end("top");
        assert!(
            (jump - crossing / CONDUCTANCE).abs() <= TOLERANCE_K,
            "{joint}: a jump of {jump} K"
        );

        // The saved result judges a changed limit.
        let source = project.path().join("project/study.fea");
        let study = fs::read_to_string(&source).unwrap();
        let revised = study.replace(
            "value = output.top; maximum = 1000 K",
            &format!("value = output.top; maximum = {COLD_K} K"),
        );
        assert_ne!(revised, study);
        fs::write(&source, revised).unwrap();
        let saved = |key: &str| payload[key].as_str().unwrap();
        let reassessed = succeeded(runmat(
            &project,
            &[
                "reassess",
                "study.fea",
                "--original-definition",
                saved("study_definition_digest"),
                "--result-manifest",
                saved("result_manifest_artifact_path"),
                "--json",
            ],
        ));
        let reassessed: Value = serde_json::from_str(reassessed.trim()).unwrap();
        assert_eq!(
            judged(&reassessed, "top_end"),
            ("failed".to_string(), end("top"))
        );
        assert_eq!(
            judged(&reassessed, "under_end"),
            ("passed".to_string(), end("under"))
        );

        // The results view spans the cold and the heated face. Drawing solves again, so once.
        if air_coefficient > 0.0 {
            continue;
        }
        fs::write(&source, study).unwrap();
        succeeded(runmat(
            &project,
            &[
                "snapshot",
                "study.fea",
                "--out",
                "out/snapshot.json",
                "--poster-size",
                "240x150",
                "--theme",
                "light",
            ],
        ));
        let snapshot: Value = serde_json::from_slice(
            &fs::read(project.path().join("project/out/snapshot.json")).unwrap(),
        )
        .unwrap();
        let view = snapshot["views"]
            .as_array()
            .unwrap()
            .iter()
            .find(|view| view["id"] == "temperature")
            .unwrap_or_else(|| panic!("no temperature view in {snapshot:#}"));
        for (bound, expected) in [("minimum", COLD_K), ("maximum", end("heated"))] {
            let drawn = view[bound].as_f64().unwrap();
            assert!(
                (drawn - expected).abs() <= 1.0e-3,
                "{joint}: {bound} {drawn} K, not {expected} K"
            );
        }
    }
}

/// Both held sides end at the joint, so part of the heat goes from one held edge straight to the
/// other. The sides give and take all the heat that crosses the joint.
#[test]
fn held_sides_that_end_at_a_joint_give_and_take_all_the_heat_through_it() {
    const HOT_K: f64 = 353.15;
    const COOL_K: f64 = 313.15;
    const COEFFICIENT: f64 = 100.0;
    const SIDE_M: f64 = 0.02;
    let held = |part: &str, value: f64| {
        format!("    constraint {part} {{ thermal.temperature {{ target = geometry.stack.region.{part}_side; value = {value} K }} }}\n")
    };
    let project = project(
        &format!(
            "    interface joint {{ conjugate_heat_transfer.conductance {{ {PAIR}; coefficient = {COEFFICIENT} W/m^2/K }} }}\n{}{}",
            held("copper", HOT_K),
            held("steel", COOL_K)
        ),
        "    analysis heat { thermal steady { } }\n    output temperature = analysis.heat.field.node.temperature",
    );
    let solved = succeeded(runmat(&project, &["run", "study.fea", "--json"]));
    let payload: Value = serde_json::from_str(solved.trim()).unwrap();
    // Two fins that exchange heat along their length. Heat enters or leaves a block over a third
    // of its thickness on average.
    let across = 1.0 / (1.0 / COEFFICIENT + BLOCK_M / 3.0 * (1.0 / STEEL.0 + 1.0 / COPPER.0));
    let decay = (across / BLOCK_M * (1.0 / STEEL.0 + 1.0 / COPPER.0)).sqrt();
    let expected = across * SIDE_M * (HOT_K - COOL_K) * (decay * SIDE_M).tanh() / decay;
    for way in ["prescribed_heat_entering_w", "prescribed_heat_leaving_w"] {
        let actual = payload["thermal_energy_balance"][way].as_f64().unwrap();
        assert!(
            (actual - expected).abs() <= 0.01 * expected,
            "{way} is {actual} W, not {expected} W"
        );
    }
}
