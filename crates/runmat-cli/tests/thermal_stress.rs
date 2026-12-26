//! What a thermal stress study reads. A clamped bar (1 m x 0.1 m x 0.1 m, E = 200 GPa,
//! alpha = 12e-6 /K) that is `d` K warmer than its stress-free temperature pushes on each wall
//! with E alpha d A = 24 kN per K, a little more where the fixed faces stop it from widening.
//! Thermal inputs without a temperature the step reads are refused by `check` and `run` alike,
//! with the lines to write instead. A step that has a temperature runs, and the result names
//! what the solve did not use. A purely structural step runs without the heat, and `check` and
//! the result say so.

use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use tempfile::TempDir;

const NEWTONS_PER_KELVIN: f64 = 24_000.0;
const UNREAD: &str = "fea.admission.unread_thermal_input";
const REFERENCE: &str = "fea.admission.reference_temperature";
const UNUSED: &str = "fea.admission.unused_input";

const INCLUDE_HEAT: &str = "\nTo include the heat: ";
const KNOWN_TEMPERATURE: &str = "\nIf you know the temperature: ";
const WITHOUT_HEAT: &str = "\nTo leave the heat out: ";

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

    fn output(&self, verb: &str, options: &[&str]) -> Output {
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
        runmat(&temp, &project, &[&[verb, "study.fea"], options].concat())
    }

    fn command(&self, verb: &str) -> (bool, Value) {
        let output = self.output(verb, &["--json"]);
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

    /// The bar solves, and only its weight of 770 N pushes on its two walls. `check` and the
    /// result say the same about the inputs that a purely structural step doesn't use.
    #[track_caller]
    fn carries_its_weight(&self) -> Vec<String> {
        let (success, payload) = self.command("check");
        assert!(success, "{}\n{payload:#}", self.source);
        let mut checked = payload["diagnostics"]
            .as_array()
            .unwrap()
            .iter()
            .map(|warning| {
                assert_eq!(warning["severity"], "Warning", "{payload:#}");
                let message = warning["message"].as_str().unwrap();
                message.strip_prefix("study `bar`: ").unwrap().to_string()
            })
            .collect::<Vec<_>>();
        let ([along, down, _], mut warnings) = self.solved();
        checked.sort();
        warnings.sort();
        assert_eq!(warnings, checked, "{}", self.source);
        assert!(along.abs() < 1.0, "{along}");
        assert!((down.abs() - 385.0).abs() < 1.0, "{down}");
        warnings
    }

    /// The bar carries its weight, and the one warning says that `unused` has no part in it.
    #[track_caller]
    fn carries_its_weight_without(&self, unused: &str) {
        self.unused_input();
        assert_eq!(self.carries_its_weight(), [without_heat(unused)]);
    }

    /// The one diagnostic of an accepted study: the warning about its unused inputs.
    #[track_caller]
    fn unused_input(&self) -> Value {
        let (success, payload) = self.command("check");
        assert!(success, "{}\n{payload:#}", self.source);
        let [warning] = payload["diagnostics"].as_array().unwrap().as_slice() else {
            panic!("{payload:#}")
        };
        assert_eq!(warning["code"], UNUSED, "{payload:#}");
        assert_eq!(warning["severity"], "Warning", "{payload:#}");
        warning.clone()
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

/// The line of a message that starts with `intent`.
#[track_caller]
fn advice<'a>(message: &'a str, intent: &str) -> &'a str {
    let (_, advice) = message
        .split_once(intent)
        .unwrap_or_else(|| panic!("no {intent:?} in {message}"));
    advice.lines().next().unwrap()
}

impl Study {
    /// This study with the code that the advice for `intent` quotes, word for word. Only the
    /// placeholders `<region>` and `<temperature>` are filled in.
    #[track_caller]
    fn following(&self, message: &str, intent: &str, temperature: &str) -> Self {
        let mut source = self.source.clone();
        let add_to_model = |source: &mut String, line: &str| {
            *source = source.replacen("\n}\nstudy bar", &format!("\n    {line}\n}}\nstudy bar"), 1);
        };
        let split = message
            .split_once("First split the loads")
            .map_or("", |(_, split)| split.split_once(INCLUDE_HEAT).unwrap().0);
        let quoted = |text: &str| {
            text.split('`')
                .skip(1)
                .step_by(2)
                .map(|line| {
                    line.replace("<region>", "geometry.bar.region.body")
                        .replace("<temperature>", temperature)
                })
                .collect::<Vec<_>>()
        };
        let mut include = None;
        for line in quoted(split).iter().chain(&quoted(advice(message, intent))) {
            if let Some(case) = include.take() {
                // "`include load.warm` to `load_case.weighed`"
                let case: String = case;
                let open = format!("{} {{", line.replacen("load_case.", "load_case ", 1));
                assert_eq!(source.matches(&open).count(), 1, "{message}");
                source = source.replace(&open, &format!("{open}\n        {case}\n       "));
            } else if line.starts_with("analysis heat {") {
                source = source.replacen(
                    "    analysis stress",
                    &format!("    {line}\n    analysis stress"),
                    1,
                );
            } else if line.starts_with("analysis stress ") {
                let old = source
                    .lines()
                    .find(|line| line.trim_start().starts_with("analysis stress "))
                    .unwrap()
                    .to_string();
                source = source.replace(&old, &format!("    {line}"));
            } else if line.starts_with("include ") {
                include = Some(line.clone());
            } else if line.starts_with("load_case.") {
                // The case that the split replaces.
                let start = source
                    .find(&line.replacen("load_case.", "load_case ", 1))
                    .unwrap();
                let end = start + source[start..].find('}').unwrap() + 1;
                source.replace_range(start..end, "");
            } else if line.starts_with("load_cases = ") {
                assert_eq!(source.matches("thermal steady {}").count(), 1, "{message}");
                source =
                    source.replace("thermal steady {}", &format!("thermal steady {{ {line} }}"));
            } else if line.ends_with('}') {
                add_to_model(&mut source, line);
            }
        }
        Self {
            source,
            materials: self.materials.clone(),
        }
    }
}

/// A study that is refused although `check` accepted it before says why its stresses would be
/// wrong, and each piece of advice runs as written, with the stress calculated by hand.
#[test]
fn every_refusal_says_why_and_its_advice_gives_the_stress_by_hand() {
    let bar = |model: &str, analyses: &str| Study::bar("293.15 K", "293.15 K", model, analyses);
    let weight = WEIGHT.split("\n    load_case").next().unwrap();
    let heating = "
    load heating { heat_generation on geometry.bar.region.body = 10000 W/m^3 }";
    let walls = "calculates no temperature and ignores thermal constraints `hot_a` and `hot_b`, so every body would stay at 293.15 K and would have no thermal stress.";
    let nonlinear =
        "analysis stress { thermomechanical nonlinear { start_load_factor = 0; end_load_factor = 1 } }";
    let heat_and_stress =
        format!("analysis heat {{ thermal steady {{}} retain warmed }}\n    {STRESS}");
    let unlinked = "doesn't read the temperature that analysis `heat` solves, so every body would stay at 293.15 K and would have no thermal stress.";
    for (model, analyses, why, warmer_k) in [
        (HOT_WALLS.to_string(), STRESS, walls, 80.0),
        (format!("{HOT_WALLS}{WEIGHT}"), STRESS, walls, 80.0),
        // In the load case `default`.
        (format!("{HOT_WALLS}{weight}"), STRESS, walls, 80.0),
        (HOT_AIR.to_string(), STRESS, "ignores thermal boundary `film`, so", 80.0),
        (format!("{HOT_AIR}{WEIGHT}"), STRESS, "ignores thermal boundary `film`, so", 80.0),
        // All heat leaves through the film: 1000 W/m^2 over 1000 W/m^2/K is 1 K.
        (format!("{HOT_AIR}{FLUX}{WEIGHT}"), STRESS, "thermal boundaries `film` and `flux`, so", 81.0),
        // The heat raises the mean by q L^2 / 12 k = 18.52 K above the walls' 80 K.
        (
            format!("{HOT_WALLS}{WEIGHT}{heating}\n    load_case heated {{ include load.heating }}"),
            STRESS,
            walls,
            98.52,
        ),
        // One load case for both steps, declared and not.
        (
            format!("{HOT_WALLS}{weight}{heating}\n    load_case both {{\n include load.weight\n include load.heating\n }}"),
            STRESS,
            walls,
            98.52,
        ),
        (format!("{HOT_WALLS}{weight}{heating}"), STRESS, walls, 98.52),
        (HOT_WALLS.to_string(), nonlinear, walls, 80.0),
        (HOT_WALLS.to_string(), &heat_and_stress, unlinked, 80.0),
        // The heat step has the weight in its load cases.
        (format!("{HOT_WALLS}{WEIGHT}"), &heat_and_stress, unlinked, 80.0),
    ] {
        let study = bar(&model, analyses);
        let message = study.refused(UNREAD);
        assert!(message.contains("analysis `stress` would give wrong stresses: it "), "{message}");
        assert!(message.contains(why), "{message}");
        study.following(&message, INCLUDE_HEAT, "").pushes_like(warmer_k);
        if warmer_k == 80.0 && analyses == STRESS {
            study
                .following(&message, KNOWN_TEMPERATURE, "373.15 K")
                .pushes_like(80.0);
        } else if model.contains("heating") || analyses != STRESS {
            // A prescribed temperature doesn't run beside heat loads or a heat step.
            assert!(!message.contains(KNOWN_TEMPERATURE), "{message}");
        }
        if model.contains("weight") && analyses == STRESS {
            let warnings = study.following(&message, WITHOUT_HEAT, "").carries_its_weight();
            let unused = "Analysis `stress` is purely structural, so it doesn't use ";
            assert!(
                warnings.iter().any(|warning| warning.starts_with(unused)),
                "{warnings:?}"
            );
        } else {
            // A structural step needs a load and doesn't run beside a heat step.
            assert!(!message.contains(WITHOUT_HEAT), "{message}");
        }
    }
}

/// Radiation to surroundings at one temperature: no heat flows in the end, so there is nothing
/// for a heat solve to calculate and the message gives the temperature.
#[test]
fn radiation_at_one_temperature_is_answered_with_that_temperature() {
    for model in [SKY.to_string(), format!("{SKY}{WEIGHT}")] {
        let study = Study::bar("293.15 K", "293.15 K", &model, STRESS);
        let message = study.refused(UNREAD);
        assert!(
            message.contains("temperature_field on <region> = 400 K"),
            "{message}"
        );
        study
            .following(&message, INCLUDE_HEAT, "")
            .pushes_like(106.85);
        assert_eq!(message.contains(WITHOUT_HEAT), model.contains("weight"));
    }
}

#[test]
fn check_and_run_print_the_reason_and_one_line_for_each_way_out() {
    let study = Study::bar(
        "293.15 K",
        "293.15 K",
        &format!("{HOT_WALLS}{WEIGHT}"),
        STRESS,
    );
    let expected = "analysis `stress` would give wrong stresses: it calculates no temperature and ignores thermal constraints `hot_a` and `hot_b`, so every body would stay at 293.15 K and would have no thermal stress.
To include the heat: add `analysis heat { thermal steady { load_cases = [] } retain warmed }`, and replace `analysis stress` with `analysis stress after analysis.heat { thermomechanical preload { temperature = analysis.heat.state.warmed; load_cases = [load_case.weighed] } }`.
If you know the temperature: keep the analysis, and add `load warm { temperature_field on <region> = <temperature> }` for each body to the model, and `include load.warm` to `load_case.weighed`.
To leave the heat out: replace `analysis stress` with `analysis stress { structural static { load_cases = [load_case.weighed] } }`.";
    let message = study.refused(UNREAD);
    assert!(message.ends_with(expected), "{message}");
    for verb in ["check", "run"] {
        let output = study.output(verb, &[]);
        let printed = [output.stdout, output.stderr]
            .map(|bytes| String::from_utf8(bytes).unwrap())
            .concat();
        assert!(printed.contains(expected), "{verb}: {printed}");
    }
}

/// What the lines alone can't mend is said.
#[test]
fn the_refusal_names_what_else_the_study_needs() {
    // Heat that can't leave has no steady temperature.
    let model = format!("{FLUX}{WEIGHT}");
    let study = Study::bar("293.15 K", "293.15 K", &model, STRESS);
    let message = study.refused(UNREAD);
    assert!(
        message.contains("The model also needs a held temperature, convection or radiation"),
        "{message}"
    );
    let mut cooled = study.following(&message, INCLUDE_HEAT, "");
    cooled.source = cooled
        .source
        .replace("\n}\nstudy bar", &format!("{HOT_AIR}\n}}\nstudy bar"));
    cooled.pushes_like(81.0);

    // One stress step runs after a heat step.
    let two = format!("{STRESS}\n    analysis again {{ thermomechanical steady {{}} }}");
    let (_, payload) = Study::bar("293.15 K", "293.15 K", HOT_WALLS, &two).command("check");
    let messages = payload["diagnostics"].as_array().unwrap();
    assert_eq!(messages.len(), 2, "{payload:#}");
    for message in messages {
        let message = message["message"].as_str().unwrap();
        assert!(
            message.contains("so give each stress step a study of its own"),
            "{message}"
        );
    }

    // A block the heat step reads, with the value it has to have.
    for block in ["thermal", "thermomechanical"] {
        let mut study = Study::bar("293.15 K", "293.15 K", HOT_WALLS, STRESS);
        let line = format!("    {block} {{ reference_temperature = 293.15 K }}\n");
        assert_eq!(study.source.matches(&line).count(), 1);
        study.source = study.source.replace(&line, "");
        let message = study.refused(UNREAD);
        assert!(
            message.contains(&format!("The model also needs `{}`", line.trim())),
            "{message}"
        );
        study
            .following(&message, INCLUDE_HEAT, "")
            .pushes_like(80.0);
    }

    /// The warning of a static structural step whose model has thermal inputs.
    fn without_heat(unused: &str) -> String {
        format!("Analysis `stress` is purely structural, so it doesn't use {unused}, and the stresses contain no thermal stress. To include it, solve the temperature in a `thermal steady` analysis and read it in a `thermomechanical preload` analysis.")
    }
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
        &["Analysis `stress` takes its temperature from `load.warm` and doesn't use thermal constraint `held` and thermal boundaries `film` and `sky`. To use them, solve the temperature in a thermal step first."],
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
        (HOT_WALLS, "thermal constraints `hot_a` and `hot_b`"),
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

/// Inputs that a heat step of the study reads stay accepted, and so do steps that need none.
#[test]
fn thermal_inputs_of_the_heat_step_and_of_structural_steps_stay_accepted() {
    for input in [HOT_WALLS, HOT_AIR] {
        Study::bar("293.15 K", "293.15 K", input, HEAT_THEN_STRESS).pushes_like(80.0);
    }
    Study::bar(
        "353.15 K",
        "293.15 K",
        &format!("{HOT_WALLS}{WEIGHT}"),
        "analysis stress { structural static {} }",
    )
    .carries_its_weight_without("thermal constraints `hot_a` and `hot_b`");
}

/// `check` points at the first unused input and lists the lines of the others. The terminal
/// output of `run` has the same sentence.
#[test]
fn check_shows_the_line_of_every_unused_input() {
    let study = Study::bar(
        "293.15 K",
        "293.15 K",
        &format!("{HOT_WALLS}{HOT_AIR}{WEIGHT}"),
        "analysis stress { structural static {} }",
    );
    let expected =
        without_heat("thermal constraints `hot_a` and `hot_b` and thermal boundary `film`");
    let line = |declaration: &str| {
        let at = study.source.find(declaration).unwrap();
        study.source[..at].matches('\n').count() + 1
    };
    let printed = |verb| {
        let output = study.output(verb, &[]);
        assert!(output.status.success(), "{verb}");
        String::from_utf8(output.stdout).unwrap()
    };
    let checked = printed("check");
    for expected in [
        expected.clone(),
        format!("study.fea:{}:", line("constraint hot_a")),
        format!(
            "study.fea:{}:5: `hot_b` isn't used either",
            line("constraint hot_b")
        ),
        format!(
            "study.fea:{}:5: `film` isn't used either",
            line("load film")
        ),
        "0 error(s), 1 warning(s)".into(),
    ] {
        assert!(checked.contains(&expected), "no {expected:?} in\n{checked}");
    }
    let run = printed("run");
    assert_eq!(run.matches(&expected).count(), 1, "{run}");
}

/// A mode study finds its frequencies without the heat, and the warning's way to include it
/// changes them.
#[test]
fn the_frequencies_change_when_the_advice_of_the_warning_is_followed() {
    let frequency = |study: &Study| {
        let (success, payload) = study.command("run");
        assert!(success, "{}\n{payload:#}", study.source);
        let warnings = payload["diagnostics"].as_array().cloned();
        let modes = payload["modes"].as_array().unwrap().last().unwrap();
        (
            modes["frequencies_hz"][0].as_f64().unwrap(),
            warnings.unwrap_or_default(),
        )
    };
    let study = |model: &str, analyses: &str| {
        let mut study = Study::bar("293.15 K", "293.15 K", model, analyses);
        study.source = study
            .source
            .replace("analysis.stress.field", "analysis.modes.field");
        study
    };
    let modal = "analysis modes { structural modal { modes = 1 } }";
    let expected = "Analysis `modes` is purely structural, so it doesn't use thermal constraints `hot_a` and `hot_b`, and the frequencies don't include thermal stress. To include it, solve the temperature in a `thermal steady` analysis, read it in a `thermomechanical preload` analysis, and find the frequencies with `structural prestressed_modal`.";
    let ignored = study(HOT_WALLS, modal);
    assert_eq!(
        ignored.unused_input()["message"],
        format!("study `bar`: {expected}")
    );
    let (without, warnings) = frequency(&ignored);
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    assert_eq!(warnings[0]["code"], "FEA_INPUT_NOT_USED");
    assert_eq!(warnings[0]["message"], expected);
    let (plain, none) = frequency(&study("", modal));
    assert!(none.is_empty(), "{none:?}");
    assert_eq!(without, plain);

    let advised = study(
        HOT_WALLS,
        "analysis heat { thermal steady {} retain warmed }
    analysis stress after analysis.heat { thermomechanical preload { temperature = analysis.heat.state.warmed } }
    analysis modes after analysis.stress { structural prestressed_modal { prestress = analysis.stress.state.geometric_stiffness; modes = 1 } }",
    );
    let (heated, none) = frequency(&advised);
    assert!(none.is_empty(), "{none:?}");
    // Both ends are held, so the warm bar is compressed and swings slower.
    assert!(heated < 0.99 * plain, "{heated} Hz, cold {plain} Hz");
}

/// A thermomechanical step without a temperature is refused. That message covers the inputs, so
/// the structural step beside it adds none.
#[test]
fn a_refused_input_is_not_reported_a_second_time() {
    let study = Study::bar(
        "293.15 K",
        "293.15 K",
        &format!("{HOT_WALLS}{WEIGHT}"),
        &format!("{STRESS}\n    analysis cold {{ structural static {{}} }}"),
    );
    let (success, payload) = study.command("check");
    assert!(!success, "{payload:#}");
    let codes = payload["diagnostics"]
        .as_array()
        .unwrap()
        .iter()
        .map(|diagnostic| diagnostic["code"].as_str().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(codes, [UNREAD], "{payload:#}");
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
    assert!(
        message.contains("Write `reference_temperature = 293.15 K` in both"),
        "{message}"
    );
    let mut same = differing(HOT_WALLS, HEAT_THEN_STRESS);
    same.source = same.source.replace("353.15 K", "293.15 K");
    same.pushes_like(80.0);
    differing(FIELD, STRESS).pushes_like(80.0);
}

/// A bar at 313.15 K that gains 60 K in 10 s: 23.55 MW/m^3 over 3.925 MJ/m^3/K, without losses.
const WARMED: &str = "
    initial start { thermal.temperature { target = whole_model; uniform = 313.15 K } }
    load heater { heat_generation on geometry.bar.region.body = 23550000 W/m^3 }
    load_case heating { include load.heater }";
const WARM_UP: &str = "analysis heat {
        thermal transient {
            start_time = 0 s
            end_time = 10 s
            time_step = 5 s
            load_cases = [load_case.heating]
            initial_conditions = [model.initial.start]
        }
        retain warmed
    }";
const STRESS_AFTER_WARM_UP: &str = "analysis stress after analysis.heat { thermomechanical preload { temperature = analysis.heat.state.warmed; load_cases = [] } }";

/// Only the warm-up starts from the declared temperature; the stress step reads the state it
/// leaves. The clamped bar is 80 K above its stress-free temperature at the end.
#[test]
fn a_warm_up_from_a_declared_start_gives_the_thermal_stress() {
    let listed = format!("{WARM_UP}\n    {STRESS_AFTER_WARM_UP}");
    let unlisted = listed.replace(
        "            initial_conditions = [model.initial.start]\n",
        "",
    );
    assert_ne!(listed, unlisted);
    for analyses in [listed, unlisted] {
        Study::bar("293.15 K", "293.15 K", WARMED, &analyses).pushes_like(80.0);
    }

    // Two declared starts of the same bar: the warm-up names its own.
    let two = format!(
        "{WARMED}
    initial cold {{ thermal.temperature {{ target = whole_model; uniform = 293.15 K }} }}"
    );
    let analyses = format!("{WARM_UP}\n    {STRESS_AFTER_WARM_UP}");
    Study::bar("293.15 K", "293.15 K", &two, &analyses).pushes_like(80.0);
}

/// Free to grow, the 1 m bar gets 12e-6 /K x 80 K x 1 m = 0.96 mm longer and needs no force.
#[test]
fn a_warm_up_from_a_declared_start_lengthens_a_free_bar() {
    let analyses = format!("{WARM_UP}\n    {STRESS_AFTER_WARM_UP}");
    let mut study = Study::bar("293.15 K", "293.15 K", WARMED, &analyses);
    study.source = study
        .source
        .replace(
            "    constraint clamp_b { structural.fixed { target = geometry.bar.region.end_b } }",
            "",
        )
        .replace(
            "    output displacement = analysis.stress.field.node.displacement\n",
            "    output growth = max(magnitude(analysis.stress.field.node.displacement), over = geometry.bar.region.end_b)
    assessment by_hand {
        value = output.growth
        minimum = 0.96 mm
        maximum = 0.98 mm
        evidence = authored_samples
    }\n",
        );
    assert!(!study.source.contains("clamp_b"));
    let (success, payload) = study.command("run");
    assert!(success, "{payload:#}");
    assert_eq!(
        payload["assessments"][0]["result"]["status"], "passed",
        "{payload:#}"
    );
    let force = &payload["load_balance"][0]["supports"][0]["reaction_force_n"][0];
    assert!(force.as_f64().unwrap().abs() < 1.0, "{payload:#}");
}

/// Two steps read the warmed bar: its stress, and its frequencies under that stress.
#[test]
fn two_steps_read_the_bar_warmed_from_a_declared_start() {
    let analyses = format!(
        "{WARM_UP}
    {STRESS_AFTER_WARM_UP}
    analysis tuned after analysis.stress {{ structural prestressed_modal {{ prestress = analysis.stress.state.geometric_stiffness; modes = 1; load_cases = [] }} }}"
    );
    Study::bar("293.15 K", "293.15 K", WARMED, &analyses).pushes_like(80.0);
}

/// A declared start that no step of the study starts from.
#[test]
fn a_declared_start_that_no_step_uses_is_refused() {
    let analyses = "analysis stress { thermomechanical steady {} }
    analysis again { thermomechanical steady {} }";
    let model = format!(
        "{FIELD}
    initial start {{ thermal.temperature {{ target = whole_model; uniform = 313.15 K }} }}"
    );
    let message = Study::bar("293.15 K", "293.15 K", &model, analyses)
        .refused("fea.admission.initial_condition_step");
    assert!(
        message.contains("Initial condition `start` isn't used: no step of this study starts from it. Remove it from the model."),
        "{message}"
    );
}
