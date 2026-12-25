//! What a thermal stress study reads. A clamped bar (1 m x 0.1 m x 0.1 m, E = 200 GPa,
//! alpha = 12e-6 /K) that is `d` K warmer than its stress-free temperature pushes on each wall
//! with E alpha d A = 24 kN per K, a little more where the fixed faces stop it from widening.
//! Thermal inputs without a temperature the step reads are refused by `check` and `run` alike,
//! with the lines to write instead. A step that has a temperature runs, and the result names
//! what the solve did not use.

use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use tempfile::TempDir;

const NEWTONS_PER_KELVIN: f64 = 24_000.0;
const UNREAD: &str = "fea.admission.unread_thermal_input";
const REFERENCE: &str = "fea.admission.reference_temperature";

const WITHOUT_HEAT: &str = "To leave the heat out, use `";

const HOT_WALLS: &str = "
    constraint hot_a { thermal.temperature { target = geometry.bar.region.end_a; value = 373.15 K } }
    constraint hot_b { thermal.temperature { target = geometry.bar.region.end_b; value = 373.15 K } }";
const HOT_AIR: &str = "
    load film { thermal.convection { target = geometry.bar.region.end_b; ambient_temperature = 373.15 K; coefficient = 1000 W/m^2/K } }";
const FLUX: &str = "
    load flux { thermal.heat_flux { target = geometry.bar.region.end_b; value = 1000 W/m^2 } }";
const SKY: &str = "
    load sky { thermal.radiation { target = geometry.bar.region.end_b; ambient_temperature = 400 K; emissivity = 0.8 } }";
const FIELD: &str = "
    load warm { temperature_field on geometry.bar.region.body = 373.15 K }
    load_case operating { include load.warm }";
const WEIGHT: &str = "
    load weight { body_force on geometry.bar.region.body = [0, -77, 0] kN/m^3 }
    load_case weighed { include load.weight }";
const STRESS: &str = "analysis stress { thermomechanical steady {} }";
const HEAT_THEN_STRESS: &str = "analysis heat { thermal steady {} retain warmed }
    analysis stress after analysis.heat { thermomechanical preload { temperature = analysis.heat.state.warmed } }";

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

fn material(name: &str, reference: &str, expansion: f64) -> String {
    format!(
        "material {name} = {{
    mass_density = 7850 kg/m^3
    elastic = {{ youngs_modulus = 200 GPa, poisson_ratio = 0.3 }}
    thermal = {{
        reference_temperature = {reference}
        modulus_temperature_coefficient = 0 K^-1
        conductivity = 45 W/m/K
        specific_heat = 500 J/kg/K
        expansion_coefficient = {expansion} K^-1
    }}
}}
"
    )
}

/// One study file and the materials it imports.
struct Study {
    source: String,
    materials: String,
}

impl Study {
    /// The clamped bar with one `reference` in both model blocks and another in its material.
    fn bar(reference: &str, material_reference: &str, model: &str, analyses: &str) -> Self {
        Self {
            source: format!(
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
    thermal {{ reference_temperature = {reference} }}
    thermomechanical {{ reference_temperature = {reference} }}
    assign material.steel to geometry.bar.region.body
    constraint clamp_a {{ structural.fixed {{ target = geometry.bar.region.end_a }} }}
    constraint clamp_b {{ structural.fixed {{ target = geometry.bar.region.end_b }} }}{model}
}}
study bar {{
    geometry = geometry.bar
    mesh = mesh.bar
    model = model.bar
    {analyses}
    output displacement = analysis.stress.field.node.displacement
}}
"#
            ),
            materials: material("steel", material_reference, 12.0e-6),
        }
    }

    /// Two joined blocks, both at 373.15 K, between two clamps.
    fn blocks(reference: &str, copper: String, steel: String) -> Self {
        Self {
            source: format!(
                r#"import {{ copper, steel }} from "./materials.module"
geometry stack {{
    file = "./geometry/stacked-blocks.step"
    units = mm
    interfaces = shared
    region copper : solid {{ select name "Copper"; expect exactly_one }}
    region steel : solid {{ select name "Steel"; expect exactly_one }}
    region top : face {{ select name "Hot face"; expect exactly_one }}
    region bottom : face {{ select name "Cold face"; expect exactly_one }}
}}
mesh stack on geometry.stack {{
    tetrahedra {{
        order = linear
        target_size = 5 mm
        maximum_deviation = 0.1 mm
    }}
}}
model stack {{
    thermomechanical {{ reference_temperature = {reference} }}
    assign material.copper to geometry.stack.region.copper
    assign material.steel to geometry.stack.region.steel
    constraint top {{ structural.fixed {{ target = geometry.stack.region.top }} }}
    constraint bottom {{ structural.fixed {{ target = geometry.stack.region.bottom }} }}
    load warm_copper {{ temperature_field on geometry.stack.region.copper = 373.15 K }}
    load warm_steel {{ temperature_field on geometry.stack.region.steel = 373.15 K }}
    load_case operating {{
        include load.warm_copper
        include load.warm_steel
    }}
}}
study stack {{
    geometry = geometry.stack
    mesh = mesh.stack
    model = model.stack
    analysis stress {{ thermomechanical steady {{}} }}
    output displacement = analysis.stress.field.node.displacement
}}
"#
            ),
            materials: format!("{copper}{steel}"),
        }
    }

    fn command(&self, verb: &str) -> (bool, Value) {
        let temp = TempDir::new().unwrap();
        let project = temp.path().join("project");
        fs::create_dir_all(project.join("geometry")).unwrap();
        for file in ["geometry/bar.step", "geometry/stacked-blocks.step"] {
            fs::copy(
                repository().join("docs/simulation/examples").join(file),
                project.join(file),
            )
            .unwrap();
        }
        fs::write(project.join("materials.module"), &self.materials).unwrap();
        fs::write(project.join("study.fea"), &self.source).unwrap();
        let output = runmat(&temp, &project, &[verb, "study.fea", "--json"]);
        let stdout = String::from_utf8_lossy(&output.stdout);
        let payload = serde_json::from_str(stdout.trim()).unwrap_or_else(|error| {
            panic!(
                "{verb} gave no JSON ({error}):\n{}\n{stdout}\n{}",
                self.source,
                String::from_utf8_lossy(&output.stderr)
            )
        });
        (output.status.success(), payload)
    }

    /// The message of the `code` refusal, which `check` and `run` both give.
    #[track_caller]
    fn refused(&self, code: &str) -> String {
        let [checked, run] = ["check", "run"].map(|verb| {
            let (success, payload) = self.command(verb);
            assert!(!success, "{verb} accepts\n{}", self.source);
            let messages = payload["diagnostics"]
                .as_array()
                .into_iter()
                .flatten()
                .filter(|diagnostic| diagnostic["code"] == code)
                .map(|diagnostic| diagnostic["message"].as_str().unwrap().to_string())
                .collect::<Vec<_>>();
            assert_eq!(messages.len(), 1, "{verb}: {payload:#}");
            messages.into_iter().next().unwrap()
        });
        assert_eq!(checked, run);
        checked
    }

    #[track_caller]
    fn checks(&self) {
        let (success, payload) = self.command("check");
        assert!(success, "{}\n{payload:#}", self.source);
    }

    /// The force of the first support after `check` and `run` accept the study, and the
    /// warnings of the result.
    #[track_caller]
    fn solved(&self) -> ([f64; 3], Vec<String>) {
        self.checks();
        let (success, payload) = self.command("run");
        assert!(success, "{}\n{payload:#}", self.source);
        let force = &payload["load_balance"][0]["supports"][0]["reaction_force_n"];
        let force = [0, 1, 2].map(|axis| {
            force[axis]
                .as_f64()
                .unwrap_or_else(|| panic!("{payload:#}"))
        });
        let warnings = payload["diagnostics"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|diagnostic| diagnostic["message"].as_str().unwrap().to_string())
            .collect();
        (force, warnings)
    }

    /// The force of the first support of a study whose inputs are all used.
    #[track_caller]
    fn first_support_force_n(&self) -> [f64; 3] {
        let (force, warnings) = self.solved();
        assert_eq!(warnings, [""; 0], "{}", self.source);
        force
    }

    /// The bar solves without a warning, and pushes on its walls as `rise_k` above the
    /// stress-free temperature does.
    #[track_caller]
    fn pushes_like(&self, rise_k: f64) {
        self.pushes_like_and_warns(rise_k, &[]);
    }

    /// The bar solves without a warning, and only its weight of 770 N pushes on its two walls.
    #[track_caller]
    fn carries_its_weight(&self) {
        let [along, down, _] = self.first_support_force_n();
        assert!(along.abs() < 1.0, "{along}");
        assert!((down.abs() - 385.0).abs() < 1.0, "{down}");
    }

    #[track_caller]
    fn pushes_like_and_warns(&self, rise_k: f64, expected: &[&str]) {
        let (force, warnings) = self.solved();
        assert_eq!(warnings, expected, "{}", self.source);
        let wall = force[0].abs();
        let hand = NEWTONS_PER_KELVIN * rise_k;
        assert!(
            (hand..hand * 1.05).contains(&wall),
            "{wall} N, by hand {hand} N\n{}",
            self.source
        );
    }
}

/// The `analysis` lines a message tells the reader to write.
fn analyses_in(message: &str) -> String {
    message
        .split('`')
        .skip(1)
        .step_by(2)
        .filter(|quoted| quoted.starts_with("analysis ") && quoted.ends_with('}'))
        .collect::<Vec<_>>()
        .join("\n    ")
}

/// The `analysis` line with the procedure a message names for the mechanical loads alone.
#[track_caller]
fn step_without_heat(message: &str) -> String {
    let (_, procedure) = message.split_once(WITHOUT_HEAT).expect(message);
    let (procedure, end) = procedure.split_once('`').unwrap();
    assert_eq!(end, "", "{message}");
    format!("analysis stress {{ {procedure} }}")
}

#[test]
fn a_stress_step_refuses_thermal_inputs_it_does_not_read() {
    for (input, name) in [
        (HOT_WALLS, "hot_a"),
        (HOT_AIR, "film"),
        (FLUX, "flux"),
        (SKY, "sky"),
    ] {
        // Alone, and beside a weight that makes the step solvable.
        for others in ["", WEIGHT] {
            let model = format!("{input}{others}");
            let message = Study::bar("293.15 K", "293.15 K", &model, STRESS).refused(UNREAD);
            assert!(message.contains(&format!("{name}`")), "{message}");
        }
    }
}

#[test]
fn the_lines_of_the_refusal_give_the_thermal_stress() {
    for model in [
        HOT_WALLS.to_string(),
        format!("{HOT_WALLS}{WEIGHT}"),
        format!("{HOT_AIR}{WEIGHT}"),
    ] {
        let message = Study::bar("293.15 K", "293.15 K", &model, STRESS).refused(UNREAD);
        let analyses = analyses_in(&message);
        assert_eq!(analyses.matches("analysis stress").count(), 1, "{message}");
        Study::bar("293.15 K", "293.15 K", &model, &analyses).pushes_like(80.0);
    }
}

/// The last sentence is for a study that wants its mechanical loads only.
#[test]
fn the_refusal_names_the_step_for_the_mechanical_loads_alone() {
    for input in [HOT_WALLS, HOT_AIR, FLUX, SKY] {
        let model = format!("{input}{WEIGHT}");
        let message = Study::bar("293.15 K", "293.15 K", &model, STRESS).refused(UNREAD);
        Study::bar("293.15 K", "293.15 K", &model, &step_without_heat(&message))
            .carries_its_weight();
    }
    // A load without a load case is in the case `default`, which both routes can select.
    let model = format!(
        "{HOT_WALLS}{}",
        WEIGHT.split("\n    load_case").next().unwrap()
    );
    let message = Study::bar("293.15 K", "293.15 K", &model, STRESS).refused(UNREAD);
    Study::bar("293.15 K", "293.15 K", &model, &step_without_heat(&message)).carries_its_weight();
    Study::bar("293.15 K", "293.15 K", &model, &analyses_in(&message)).pushes_like(80.0);
    // Without a mechanical load a structural step has nothing to solve.
    let message = Study::bar("293.15 K", "293.15 K", HOT_WALLS, STRESS).refused(UNREAD);
    assert!(!message.contains(WITHOUT_HEAT), "{message}");
}

/// The refusal keeps every load: the heat loads go to the heat step, the others to the preload.
#[test]
fn the_lines_of_the_refusal_share_the_load_cases_between_the_steps() {
    let heating = "
    load heating { heat_generation on geometry.bar.region.body = 10000 W/m^3 }
    load_case heated { include load.heating }";
    let model = format!("{HOT_WALLS}{WEIGHT}{heating}");
    let message = Study::bar("293.15 K", "293.15 K", &model, STRESS).refused(UNREAD);
    let analyses = analyses_in(&message);
    assert!(
        analyses.contains("thermal steady { load_cases = [load_case.heated] }"),
        "{message}"
    );
    assert!(
        analyses.contains("warmed; load_cases = [load_case.weighed]"),
        "{message}"
    );
    // The heat raises the mean by q L^2 / 12 k = 18.52 K above the walls' 80 K.
    Study::bar("293.15 K", "293.15 K", &model, &analyses).pushes_like(98.52);

    // The step for the mechanical loads alone leaves the heating out of its load cases.
    Study::bar("293.15 K", "293.15 K", &model, &step_without_heat(&message)).carries_its_weight();

    let together = format!(
        "{HOT_WALLS}{}{}
    load_case both {{
        include load.weight
        include load.heating
    }}",
        WEIGHT.split("\n    load_case").next().unwrap(),
        heating.split("\n    load_case").next().unwrap()
    );
    let message = Study::bar("293.15 K", "293.15 K", &together, STRESS).refused(UNREAD);
    assert!(
        message.contains("Split `load_case.both` first") && !message.contains(WITHOUT_HEAT),
        "{message}"
    );
}

/// Inputs that leave every body at the temperature the step gives it: no heat flows, so the
/// stress is right without them.
#[test]
fn thermal_inputs_that_change_no_temperature_stay_accepted() {
    let inputs = |kelvin: f64| {
        format!(
            "
    constraint held {{ thermal.temperature {{ target = geometry.bar.region.end_a; value = {kelvin} K }} }}
    load film {{ thermal.convection {{ target = geometry.bar.region.end_b; ambient_temperature = {kelvin} K; coefficient = 1000 W/m^2/K }} }}
    load sky {{ thermal.radiation {{ target = geometry.bar.region.end_b; ambient_temperature = {kelvin} K; emissivity = 0.8 }} }}
    load insulated {{ thermal.heat_flux {{ target = geometry.bar.region.end_a; value = 0 W/m^2 }} }}"
        )
    };
    let bar = |model: &str| Study::bar("293.15 K", "293.15 K", model, STRESS);
    // Without a field the bar stays at the reference temperature and carries its weight only.
    let [along, down, _] = bar(&format!("{}{WEIGHT}", inputs(293.15))).first_support_force_n();
    assert!(along.abs() < 1.0, "{along}");
    assert!((down.abs() - 385.0).abs() < 1.0, "{down}");
    bar(&format!("{}{FIELD}", inputs(373.15))).pushes_like(80.0);
    // The same inputs at another temperature do change it.
    let message = bar(&format!("{}{WEIGHT}", inputs(373.15))).refused(UNREAD);
    assert!(
        message.contains("held`") && !message.contains("insulated`"),
        "{message}"
    );
    bar(&format!("{}{FIELD}", inputs(293.15))).pushes_like_and_warns(
        80.0,
        &["Analysis `stress` takes its temperature from `load.warm` and doesn't use thermal constraint `held`, thermal boundary `film` and thermal boundary `sky`. To use them, solve the temperature in a thermal step first."],
    );
    // Without expansion no temperature causes a stress.
    let mut rigid = bar(&format!("{HOT_WALLS}{WEIGHT}"));
    rigid.materials = material("steel", "293.15 K", 0.0);
    let [along, down, _] = rigid.first_support_force_n();
    assert!(along.abs() < 1.0, "{along}");
    assert!((down.abs() - 385.0).abs() < 1.0, "{down}");
}

/// One model for a heat study and a stress study: the field decides, and the result says so.
#[test]
fn a_field_decides_the_temperature_and_the_result_names_the_unused_inputs() {
    for (input, name) in [
        (
            HOT_WALLS,
            "thermal constraint `hot_a` and thermal constraint `hot_b`",
        ),
        (HOT_AIR, "thermal boundary `film`"),
        (FLUX, "thermal boundary `flux`"),
        (SKY, "thermal boundary `sky`"),
    ] {
        // A field at 353.15 K, so that no input is at the temperature of the bar.
        let model = format!("{input}{}", FIELD.replace("373.15", "353.15"));
        let them = if input == HOT_WALLS { "them" } else { "it" };
        let warning = format!("Analysis `stress` takes its temperature from `load.warm` and doesn't use {name}. To use {them}, solve the temperature in a thermal step first.");
        Study::bar("293.15 K", "293.15 K", &model, STRESS).pushes_like_and_warns(60.0, &[&warning]);
    }
}

/// Studies that have a thermal stress keep it, also where one step has no field: the refusal is
/// for studies that would report none.
#[test]
fn a_step_without_a_field_runs_when_the_study_has_a_thermal_stress() {
    // The weight and the field in two steps of one model.
    let two_steps = "analysis dead { thermomechanical steady { load_cases = [load_case.weighed] } }
    analysis stress { thermomechanical steady { load_cases = [load_case.operating] } }";
    let study = Study::bar(
        "293.15 K",
        "293.15 K",
        &format!("{HOT_AIR}{WEIGHT}{}", FIELD.replace("373.15", "353.15")),
        two_steps,
    );
    study.checks();
    let (success, payload) = study.command("run");
    assert!(success, "{payload:#}");
    let force = |step: usize| {
        payload["load_balance"][step]["supports"][0]["reaction_force_n"][0]
            .as_f64()
            .unwrap()
            .abs()
    };
    assert!(force(0) < 1.0, "{payload:#}");
    let hand = NEWTONS_PER_KELVIN * 60.0;
    assert!((hand..hand * 1.05).contains(&force(1)), "{payload:#}");
    let warnings = payload["diagnostics"]
        .as_array()
        .unwrap()
        .iter()
        .map(|diagnostic| diagnostic["message"].as_str().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(
        warnings,
        [
            "Analysis `dead` has no `temperature_field`, so its bodies are at the model's 293.15 K. It doesn't use thermal boundary `film`. To use it, solve the temperature in a thermal step first.",
            "Analysis `stress` takes its temperature from `load.warm` and doesn't use thermal boundary `film`. To use it, solve the temperature in a thermal step first.",
        ]
    );

    // The bar's temperature given by the model's reference temperature.
    Study::bar("353.15 K", "293.15 K", &format!("{HOT_AIR}{WEIGHT}"), STRESS).pushes_like_and_warns(
        60.0,
        &[
            "Analysis `stress` has no `temperature_field`, so its bodies are at the model's 353.15 K. It doesn't use thermal boundary `film`. To use it, solve the temperature in a thermal step first.",
            "Thermal strain in `steel` starts from the material's `reference_temperature = 293.15 K`. The model's 353.15 K is the temperature of bodies without a `temperature_field`.",
        ],
    );
}

/// Which body a face belongs to is not compared, so an input that changes nothing is named too
/// when the bodies have different temperatures.
#[test]
fn bodies_at_different_temperatures_name_every_unused_input() {
    let blocks = || {
        let material = |name| material(name, "293.15 K", 12.0e-6);
        Study::blocks("293.15 K", material("copper"), material("steel"))
    };
    let film = "    load film { thermal.convection { target = geometry.stack.region.bottom; ambient_temperature = 333.15 K; coefficient = 1000 W/m^2/K } }\n";
    let force = |study: &Study| {
        let (force, warnings) = study.solved();
        (force[2].abs(), warnings)
    };
    let (both, none) = force(&blocks());
    assert_eq!(none, [""; 0]);

    // 80 K in copper and 40 K in steel.
    let mut own = blocks();
    own.source = own.source.replace(
        "steel = 373.15 K }\n",
        &format!("steel = 333.15 K }}\n{film}"),
    );
    assert!(own.source.contains("film"));
    let (wall, warnings) = force(&own);
    assert!((wall / both - 60.0 / 80.0).abs() < 0.01, "{wall} {both}");
    assert_eq!(
        warnings,
        ["Analysis `stress` takes its temperature from `load.warm_copper` and `load.warm_steel` and doesn't use thermal boundary `film`. To use it, solve the temperature in a thermal step first."]
    );

    // A field on copper alone leaves steel at the reference temperature.
    let mut partly = blocks();
    partly.source = partly
        .source
        .replace("        include load.warm_steel\n", "")
        .replace(
            "    load warm_steel { temperature_field on geometry.stack.region.steel = 373.15 K }\n",
            film,
        );
    assert!(partly.source.contains("film"));
    let (wall, warnings) = force(&partly);
    assert!((wall / both - 40.0 / 80.0).abs() < 0.01, "{wall} {both}");
    assert_eq!(
        warnings,
        ["Analysis `stress` takes its temperature from `load.warm_copper` and the model's `reference_temperature` and doesn't use thermal boundary `film`. To use it, solve the temperature in a thermal step first."]
    );
}

/// A heat step whose temperature nothing takes: only the link is missing.
#[test]
fn an_unlinked_heat_step_is_named_in_the_line_to_write() {
    let analyses = format!("analysis warm_up {{ thermal steady {{}} retain hot }}\n    {STRESS}");
    let message = Study::bar("293.15 K", "293.15 K", HOT_WALLS, &analyses).refused(UNREAD);
    assert!(
        message.contains("`analysis stress after analysis.warm_up { thermomechanical preload { temperature = analysis.warm_up.state.hot } }`"),
        "{message}"
    );
    // A structural step does not run beside the heat step.
    assert!(!message.contains(WITHOUT_HEAT), "{message}");
}

/// Inputs that a heat step of the study reads stay accepted, and so do steps that need none.
#[test]
fn thermal_inputs_of_the_heat_step_and_of_structural_steps_stay_accepted() {
    for input in [HOT_WALLS, HOT_AIR] {
        Study::bar("293.15 K", "293.15 K", input, HEAT_THEN_STRESS).pushes_like(80.0);
    }
    let [_, vertical, _] = Study::bar(
        "353.15 K",
        "293.15 K",
        &format!("{HOT_WALLS}{WEIGHT}"),
        "analysis stress { structural static {} }",
    )
    .first_support_force_n();
    assert!((vertical.abs() - 385.0).abs() < 1.0, "{vertical}");
}

/// Thermal strain starts from the material's value on both routes.
#[test]
fn a_model_reference_temperature_the_strain_does_not_start_from_is_named() {
    for (model, analyses) in [(FIELD, STRESS), (HOT_WALLS, HEAT_THEN_STRESS)] {
        let study = |reference, material| Study::bar(reference, material, model, analyses);
        study("353.15 K", "293.15 K").pushes_like_and_warns(
            80.0,
            &["Thermal strain in `steel` starts from the material's `reference_temperature = 293.15 K`. The model's 353.15 K isn't used."],
        );
        study("353.15 K", "353.15 K").pushes_like(20.0);
    }
    // Without a field the bar has the model's temperature.
    Study::bar("353.15 K", "293.15 K", WEIGHT, STRESS).pushes_like_and_warns(
        60.0,
        &["Thermal strain in `steel` starts from the material's `reference_temperature = 293.15 K`. The model's 353.15 K is the temperature of bodies without a `temperature_field`."],
    );
}

#[test]
fn equal_reference_temperatures_in_different_units_stay_accepted() {
    Study::bar("20 degC", "293.15 K", FIELD, STRESS).pushes_like(80.0);
    // 26.85 + 273.15 is not exactly 300 in binary arithmetic.
    Study::bar("26.85 degC", "300 K", FIELD, STRESS).checks();
    Study::bar("300 K", "26.85 degC", FIELD, STRESS).checks();
}

/// Each material keeps its own stress-free temperature. The result names those that differ from
/// the model's.
#[test]
fn materials_keep_their_own_reference_temperatures() {
    let copper = || material("copper", "293.15 K", 12.0e-6);
    let steel = |reference| material("steel", reference, 12.0e-6);
    let own = |material, kelvin| {
        format!("Thermal strain in `{material}` starts from the material's `reference_temperature = {kelvin} K`.")
    };
    let same = Study::blocks("293.15 K", copper(), steel("293.15 K")).first_support_force_n()[2];
    // 80 K in both blocks against 80 K and 20 K: the blocks are equal, so 50 K on average.
    for (model, expected) in [
        (
            "293.15 K",
            format!("{} The model's 293.15 K isn't used.", own("steel", 353.15)),
        ),
        (
            "313.15 K",
            format!(
                "{} {} The model's 313.15 K isn't used.",
                own("copper", 293.15),
                own("steel", 353.15)
            ),
        ),
    ] {
        let (force, warnings) = Study::blocks(model, copper(), steel("353.15 K")).solved();
        assert!(
            (force[2] / same - 50.0 / 80.0).abs() < 0.01,
            "{force:?} {same}"
        );
        assert_eq!(warnings, [expected]);
    }
    // A material that doesn't expand has no thermal strain to start anywhere.
    let rigid = material("steel", "353.15 K", 0.0);
    Study::blocks("293.15 K", copper(), rigid).first_support_force_n();
}

/// A preload needs one reference in both model blocks; a prescribed field reads one block only.
#[test]
fn different_model_blocks_are_refused_only_when_the_step_reads_a_solved_temperature() {
    let differing = |model, analyses| {
        let mut study = Study::bar("293.15 K", "293.15 K", model, analyses);
        study.source = study.source.replace(
            "thermal { reference_temperature = 293.15 K }",
            "thermal { reference_temperature = 353.15 K }",
        );
        study
    };
    let message = differing(HOT_WALLS, HEAT_THEN_STRESS).refused(REFERENCE);
    assert!(
        message.contains("`thermal { reference_temperature = 353.15 K }`"),
        "{message}"
    );
    differing(FIELD, STRESS).pushes_like(80.0);
}
