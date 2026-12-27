//! `runmat check` and `runmat run` are the single entry points for `.fea` documents. A run
//! applies every static rule `check` reports, so both report the same diagnostic id, before any
//! geometry, mesh or solve work. Every published example checks clean.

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

fn json(output: &Output) -> Value {
    let stdout = String::from_utf8_lossy(&output.stdout);
    serde_json::from_str(stdout.trim()).unwrap_or_else(|error| {
        panic!(
            "not JSON ({error}):\nstdout={stdout}\nstderr={}",
            String::from_utf8_lossy(&output.stderr)
        )
    })
}

fn error_codes(payload: &Value) -> Vec<String> {
    payload["diagnostics"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|diagnostic| {
            diagnostic["severity"]
                .as_str()
                .is_some_and(|severity| severity.eq_ignore_ascii_case("error"))
        })
        .map(|diagnostic| diagnostic["code"].as_str().unwrap_or_default().to_string())
        .collect()
}

fn fea_examples() -> Vec<PathBuf> {
    let examples = repository().join("docs/simulation/examples");
    let mut found = Vec::new();
    let mut directories = vec![examples];
    while let Some(directory) = directories.pop() {
        for entry in fs::read_dir(&directory).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                directories.push(path);
            } else if path.extension().is_some_and(|extension| extension == "fea") {
                found.push(path);
            }
        }
    }
    found.sort();
    found
}

// witness: FEA-PUBLIC-LANGUAGE-001/check_matches_run @ shared_infrastructure/mesh_independent/source_check; coverage: partial; boundary: Every published .fea example, including the finished bracket_strength study, passes `runmat check` with its static run admission; it does not run the studies.
#[test]
fn every_published_example_checks_clean() {
    let temp = TempDir::new().unwrap();
    let examples = fea_examples();
    assert!(examples.len() > 20, "{examples:?}");
    let failures = examples
        .iter()
        .filter_map(|path| {
            let output = runmat(
                &temp,
                &repository(),
                &["check", path.to_str().unwrap(), "--json"],
            );
            let payload = json(&output);
            (!output.status.success() || payload["status"] != "valid").then(|| {
                format!(
                    "{}: {}",
                    path.display(),
                    serde_json::to_string(&payload["diagnostics"]).unwrap()
                )
            })
        })
        .collect::<Vec<_>>();
    assert!(
        failures.is_empty(),
        "examples fail check:\n{}",
        failures.join("\n")
    );
}

fn project_with(temp: &TempDir, name: &str, source: &str) -> PathBuf {
    let project = temp.path().join("project");
    fs::create_dir_all(project.join("geometry")).unwrap();
    for entry in fs::read_dir(repository().join("docs/simulation/examples/geometry")).unwrap() {
        let path = entry.unwrap().path();
        if path.is_file() {
            fs::copy(
                &path,
                project.join("geometry").join(path.file_name().unwrap()),
            )
            .unwrap();
        }
    }
    // The materials each example imports from its `.module`.
    for entry in fs::read_dir(repository().join("docs/simulation/examples")).unwrap() {
        let path = entry.unwrap().path();
        if path
            .extension()
            .is_some_and(|extension| extension == "module")
        {
            fs::copy(&path, project.join(path.file_name().unwrap())).unwrap();
        }
    }
    fs::write(project.join(name), source).unwrap();
    project
}

fn example(name: &str) -> String {
    fs::read_to_string(repository().join("docs/simulation/examples").join(name)).unwrap()
}

/// Asserts `check` and `run` both refuse the source with `code`, and that the run stops before
/// any geometry or mesh work.
fn assert_check_and_run_agree(source: &str, code: &str, pending: Option<&str>) {
    assert_check_and_run_agree_with(source, &[], code, pending);
}

/// [`assert_check_and_run_agree`] with `files` (name, text) written beside the study.
fn assert_check_and_run_agree_with(
    source: &str,
    files: &[(&str, &str)],
    code: &str,
    pending: Option<&str>,
) {
    let temp = TempDir::new().unwrap();
    let project = project_with(&temp, "study.fea", source);
    for (name, text) in files {
        fs::write(project.join(name), text).unwrap();
    }
    let checked = runmat(&temp, &project, &["check", "study.fea", "--json"]);
    assert!(!checked.status.success(), "{checked:?}");
    let checked = json(&checked);
    assert!(
        error_codes(&checked).contains(&code.to_string()),
        "{checked:#}"
    );
    let run = runmat(&temp, &project, &["run", "study.fea", "--json"]);
    assert!(!run.status.success(), "{run:?}");
    let run = json(&run);
    assert!(error_codes(&run).contains(&code.to_string()), "{run:#}");
    if let Some(pending) = pending {
        let text = serde_json::to_string(&checked["diagnostics"]).unwrap();
        assert!(text.contains(&format!("pending:{pending}")), "{text}");
    }
    assert!(
        !temp.path().join("artifacts").exists()
            || fs::read_dir(temp.path().join("artifacts"))
                .unwrap()
                .next()
                .is_none(),
        "the refused run produced artifacts"
    );
}

#[test]
fn pending_family_procedures_are_refused_by_check_and_run_alike() {
    let acoustic_static = example("acoustic-cavity-harmonic.fea").replace(
        "acoustic harmonic { frequencies = [100, 200, 400] Hz }",
        "acoustic static {}",
    );
    assert_check_and_run_agree(
        &acoustic_static,
        "fea.admission.family_procedure",
        Some("acoustic.static"),
    );
    // A harmonic field is complex and has no spatial maximum, so the steady example's
    // extrema outputs leave; the study still asks for the pending procedure.
    let fluid_harmonic = example("fluid-plane-poiseuille.fea")
        .replace(
            "analysis flow { fluid steady {} }",
            "analysis flow { fluid harmonic { frequencies = [10] Hz } }",
        )
        .lines()
        .filter(|line| !line.contains("= max(") && !line.contains("= pressure_drop("))
        .collect::<Vec<_>>()
        .join("\n");
    assert_check_and_run_agree(
        &fluid_harmonic,
        "fea.admission.family_procedure",
        Some("fluid.harmonic"),
    );
}

#[test]
fn several_runnable_roots_list_the_choices_and_select_alike() {
    let temp = TempDir::new().unwrap();
    // The sweep owns its parameterized study's default entry. Add an independent
    // study so this fixture still exercises ambiguous default-root selection.
    let source = format!(
        "{}\nstudy standalone {{
    geometry = geometry.bar
    mesh = mesh.bar
    model = model.cooled_bar(film = 35 W/m^2/K)
    analysis heat {{ thermal steady {{}} }}
}}\n",
        example("bar-cooling-sweep.fea")
    );
    let project = project_with(&temp, "study.fea", &source);
    let checked = runmat(&temp, &project, &["check", "study.fea", "--json"]);
    assert!(checked.status.success(), "{checked:?}");
    let checked = json(&checked);
    assert_eq!(checked["roots"].as_array().unwrap().len(), 2, "{checked:#}");
    let run = runmat(&temp, &project, &["run", "study.fea"]);
    assert!(!run.status.success());
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(
        stderr.contains("--study standalone") && stderr.contains("--sweep cooling"),
        "{stderr}"
    );
    let unknown = runmat(
        &temp,
        &project,
        &["check", "study.fea", "--study", "missing", "--json"],
    );
    assert!(!unknown.status.success());
    assert!(json(&unknown)["selection_error"].is_string());
    let selected = runmat(
        &temp,
        &project,
        &["check", "study.fea", "--sweep", "cooling", "--json"],
    );
    assert!(selected.status.success(), "{selected:?}");
    assert_eq!(json(&selected)["selected"]["id"], "cooling");
}

#[test]
fn root_selection_flags_belong_to_fea_documents() {
    let temp = TempDir::new().unwrap();
    fs::write(temp.path().join("main.m"), "x = 1;\n").unwrap();
    for command in ["check", "run"] {
        let output = runmat(&temp, temp.path(), &[command, "main.m", "--study", "a"]);
        assert!(!output.status.success(), "{command}: {output:?}");
        assert!(String::from_utf8_lossy(&output.stderr).contains(".fea"));
    }
}

const NAMED_STUDY: &str = r#"
geometry pair {
    file = "./geometry/two-box-assembly.step"
    units = m
    region left_body : solid { select name "left_body"; expect exactly_one }
    region extra : face { select name "operator_saved_face"; expect exactly_one }
}
"#;

// witness: FEA-MESH-GEOMETRY-001/geometry_load_units_option @ shared_infrastructure/mesh_independent/source_check; coverage: partial; boundary: `select name` resolves only names authored in the STEP file; a selections file under .runmat/geometry is never read.
#[test]
fn only_names_authored_in_the_cad_file_resolve() {
    let temp = TempDir::new().unwrap();
    let project = project_with(&temp, "study.fea", NAMED_STUDY);
    // A former operator-local selections file names the face; it must have no effect.
    fs::create_dir_all(project.join("geometry/.runmat/geometry")).unwrap();
    fs::write(
        project.join("geometry/.runmat/geometry/two-box-assembly.step.json"),
        r#"{"schema_version":1,"source_digest":[1],"regions":[{"region_id":"operator_saved_face","role":"face","selector":{"kind":"persistent_id","value":"persistent-entity:sha256:00"},"cardinality":"exactly_one"}]}"#,
    )
    .unwrap();
    let output = runmat(&temp, &project, &["check", "study.fea", "--json"]);
    assert!(!output.status.success(), "{output:?}");
    let text = serde_json::to_string(&json(&output)["diagnostics"]).unwrap();
    assert!(text.contains("operator_saved_face"), "{text}");
    assert!(!text.contains("left_body\\\""), "{text}");
    assert!(
        text.contains("left_support"),
        "lists the authored face names: {text}"
    );
}

/// A structural modal study whose assigned material has no mass_density is refused by check
/// and run with the same static admission code, before meshing.
#[test]
fn modal_study_without_mass_density_is_refused_by_check_and_run_alike() {
    // The study's material is declared in its `.module`; this one declares steel without a
    // mass density.
    let module = example("cantilever-modal.materials.module")
        .replace("    mass_density = 7850 kg/m^3\n", "");
    assert!(!module.contains("mass_density"));
    let source = example("cantilever-modal.fea").replace(
        "\"./cantilever-modal.materials.module\"",
        "\"./massless.materials.module\"",
    );
    assert!(source.contains("massless.materials.module"));
    assert_check_and_run_agree_with(
        &source,
        &[("massless.materials.module", &module)],
        "fea.admission.material_mass_density",
        None,
    );
}

/// A modal step publishes one value per mode, so `field.mode.<quantity>` checks clean on it; a
/// static step extracts no modes, and check refuses the same output at its line.
#[test]
fn mode_located_field_output_checks_on_a_modal_step_only() {
    let modal = example("cantilever-modal.fea").replace(
        "output shapes = analysis.modes.field.node.displacement",
        "output shapes = analysis.modes.field.node.displacement\n    output frequencies = analysis.modes.field.mode.modal_frequency\n    output backward_errors = analysis.modes.field.mode.backward_error\n    output eigenvalues = analysis.modes.field.mode.eigenvalue\n    output participation = analysis.modes.field.mode.modal_participation\n    output residuals = analysis.modes.field.mode.residual",
    );
    assert!(modal.contains("output residuals"));
    let temp = TempDir::new().unwrap();
    let project = project_with(&temp, "study.fea", &modal);
    let checked = runmat(&temp, &project, &["check", "study.fea", "--json"]);
    assert!(checked.status.success(), "{checked:?}");
    assert_eq!(json(&checked)["diagnostics"], serde_json::json!([]));

    let fixed = modal.replace(
        "structural modal { modes = 2 } retain basis",
        "structural static {}",
    );
    assert!(fixed.contains("structural static {}"));
    let project = project_with(&temp, "static.fea", &fixed);
    let checked = runmat(&temp, &project, &["check", "static.fea", "--json"]);
    assert!(!checked.status.success(), "{checked:?}");
    let text = serde_json::to_string(&json(&checked)["diagnostics"]).unwrap();
    assert!(text.contains("does not produce"), "{text}");
    assert!(!text.contains("pending:"), "{text}");
}

/// Runs a shipped example with its steel's modulus and temperature coefficient replaced.
fn run_with_modulus(name: &str, modulus: &str, coefficient: &str) -> Value {
    let temp = TempDir::new().unwrap();
    let project = project_with(&temp, "study.fea", &example(&format!("{name}.fea")));
    let module = example(&format!("{name}.materials.module"));
    let changed = module
        .replace(
            "youngs_modulus = 200 GPa",
            &format!("youngs_modulus = {modulus}"),
        )
        .replace(
            "modulus_temperature_coefficient = 0 K^-1",
            &format!("modulus_temperature_coefficient = {coefficient} K^-1"),
        );
    fs::write(project.join(format!("{name}.materials.module")), changed).unwrap();
    let run = runmat(&temp, &project, &["run", "study.fea", "--json"]);
    assert!(run.status.success(), "{run:?}");
    json(&run)
}

/// A coefficient that halves the modulus at the study's temperature gives the wall force of the
/// clamped bar, and the vibration frequency after a heat preload, of steel declared with half
/// the modulus: half the force and `1/sqrt(2)` of the frequency of the constant steel.
#[test]
fn a_modulus_that_halves_with_temperature_matches_steel_of_half_the_modulus() {
    let force = |modulus: &str, coefficient: &str| {
        let run = run_with_modulus("thermal-stress-static", modulus, coefficient);
        run["load_balance"][0]["supports"][0]["reaction_force_n"][0]
            .as_f64()
            .unwrap()
    };
    let frequency = |modulus: &str, coefficient: &str| {
        let run = run_with_modulus("thermal-prestress", modulus, coefficient);
        run["modes"][0]["frequencies_hz"][0].as_f64().unwrap()
    };
    // 80 K above the reference temperature in the bar, 10 K in the preload.
    for (value, softening, expected_ratio) in [
        (&force as &dyn Fn(&str, &str) -> f64, "-0.00625", 0.5),
        (&frequency, "-0.05", 0.5_f64.sqrt()),
    ] {
        let softened = value("200 GPa", softening);
        let half = value("100 GPa", "0");
        let constant = value("200 GPa", "0");
        assert!(
            (softened / half - 1.0).abs() < 1.0e-8,
            "{softened} against {half}"
        );
        assert!(
            (softened / constant - expected_ratio).abs() < 1.0e-6,
            "{softened} against {constant}"
        );
    }
}

/// The run stops when the modulus reaches zero at the study's temperature, and says where.
#[test]
fn a_modulus_that_reaches_zero_stops_the_run_with_material_temperature_and_value() {
    let temp = TempDir::new().unwrap();
    let project = project_with(&temp, "study.fea", &example("thermal-stress-static.fea"));
    let module = example("thermal-stress-static.materials.module").replace(
        "modulus_temperature_coefficient = 0 K^-1",
        "modulus_temperature_coefficient = -0.0125 K^-1",
    );
    fs::write(
        project.join("thermal-stress-static.materials.module"),
        module,
    )
    .unwrap();
    let run = runmat(&temp, &project, &["run", "study.fea", "--json"]);
    assert!(!run.status.success());
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
    assert!(
        text.contains(
            "the elastic modulus of material `thermal-stress-static.materials.module::steel` is 0 Pa at 373.15 K; it must stay above zero over the temperatures of the study"
        ) && !text.contains("material coverage"),
        "{text}"
    );
}

/// The nonlinear thermal-stress solve holds the elastic modulus constant, so check and run
/// refuse a material that declares a temperature coefficient for it.
#[test]
fn a_temperature_dependent_modulus_is_refused_by_nonlinear_thermal_stress() {
    let linear = example("thermal-stress-static.fea");
    let source = linear.replace(
        "thermomechanical steady {}",
        "thermomechanical nonlinear { start_load_factor = 0; end_load_factor = 1 }",
    );
    assert_ne!(source, linear);
    let module = example("thermal-stress-static.materials.module");
    let softening = module.replace(
        "modulus_temperature_coefficient = 0 K^-1",
        "modulus_temperature_coefficient = -0.00625 K^-1",
    );
    assert_ne!(softening, module);
    assert_check_and_run_agree_with(
        &source,
        &[("thermal-stress-static.materials.module", &softening)],
        "fea.admission.modulus_temperature_coefficient",
        None,
    );
}

/// Only a study that also solves heat applies radiation, and only on outside faces of solids.
/// Check and run refuse it anywhere else before meshing.
#[test]
fn radiation_in_a_flow_study_is_refused_by_check_and_run_alike() {
    let radiating = |source: &str, before: &str, target: &str| {
        let source = source.replacen(
            before,
            &format!(
                "    load surroundings {{\n        thermal.radiation {{ target = {target}; ambient_temperature = 293.15 K; emissivity = 0.9 }}\n    }}\n{before}"
            ),
            1,
        );
        assert!(source.contains("thermal.radiation"));
        source
    };
    let fsi = radiating(
        &example("flexible-duct.fea"),
        "    interface coupled_wall {",
        "geometry.duct.region.mount",
    );
    let flow = radiating(
        &example("fluid-plane-poiseuille.fea"),
        "    load outlet",
        "geometry.channel.region.outlet",
    );
    for source in [&fsi, &flow] {
        assert_check_and_run_agree(source, "fea.admission.boundary", None);
    }
    let coolant = radiating(
        &example("cht-plate-channel.fea"),
        "    interface wetted {",
        "geometry.cell.region.channel_wall",
    );
    assert_check_and_run_agree(&coolant, "fea.admission.radiation_target", None);
}

/// The published yielding-solid study turned into a `thermomechanical nonlinear` one: a solid
/// that yields under a prescribed temperature.
fn heated_plastic_solid() -> String {
    let source = example("small-strain-j2.fea");
    let heated = source
        .replace(
            "model pull {",
            "model pull {\n thermomechanical { reference_temperature = 293.15 K }",
        )
        .replace(
            "load_case pull",
            "load heating { temperature_field on geometry.part.region.bulk = 303.15 K }\n load_case pull",
        )
        .replace("include load.end", "include load.end; include load.heating")
        .replace("structural nonlinear", "thermomechanical nonlinear")
        .replace("small-strain-j2.materials.module", "heated.materials.module");
    assert_eq!(heated.matches("heating").count(), 2, "{heated}");
    heated
}

fn heated_material() -> String {
    example("small-strain-j2.materials.module").replace(
        "    plastic = {",
        "    thermal = {
        reference_temperature = 293.15 K
        modulus_temperature_coefficient = 0 K^-1
        conductivity = 45 W/m/K
        specific_heat = 600 J/kg/K
        expansion_coefficient = 0.001 K^-1
    }
    plastic = {",
    )
}

/// A `thermomechanical nonlinear` study checks clean in the form the solver runs. The forms it
/// can't run are refused by check and run with one code, before meshing.
#[test]
fn thermomechanical_nonlinear_check_admits_exactly_what_the_solver_takes() {
    let admitted = heated_plastic_solid();
    let module = heated_material();
    let files = [("heated.materials.module", module.as_str())];
    let temp = TempDir::new().unwrap();
    let project = project_with(&temp, "study.fea", &admitted);
    fs::write(project.join(files[0].0), files[0].1).unwrap();
    let checked = json(&runmat(&temp, &project, &["check", "study.fea", "--json"]));
    assert_eq!(checked["status"], "valid", "{checked:#}");

    let without_temperature = admitted
        .replace(
            "load heating { temperature_field on geometry.part.region.bulk = 303.15 K }",
            "",
        )
        .replace("; include load.heating", "");
    let foundation = admitted.replace(
        "load heating",
        "connector mount { surface_normal_foundation { target = geometry.part.region.right; modulus = 1 N/m^3 } }\n load heating",
    );
    let convection = admitted.replace(
        "load heating",
        "load air { thermal.convection { target = geometry.part.region.right; ambient_temperature = 293.15 K; coefficient = 5 W/m^2/K } }\n load heating",
    );
    let structural = admitted.replace("thermomechanical nonlinear", "structural nonlinear");
    for refused in [&without_temperature, &foundation, &convection, &structural] {
        assert_ne!(refused, &admitted);
        assert_check_and_run_agree_with(refused, &files, "fea.admission.nonlinear_solid", None);
    }
}

/// The heated plate beside its coolant, solved over time. `loads` joins the model.
fn plate_beside_coolant(analysis: &str, loads: &str) -> String {
    let source = example("cht-plate-channel.fea");
    let changed = source
        .replacen(
            "conjugate_heat_transfer steady {}",
            &format!("conjugate_heat_transfer {analysis}"),
            1,
        )
        .replacen(
            "    interface wetted {",
            &format!("{loads}\n    interface wetted {{"),
            1,
        );
    assert_ne!(changed, source);
    changed
}

const OVER_TEN_SECONDS: &str = "transient { start_time = 0 s; end_time = 10 s; time_step = 1 s }";
const WARM_START: &str =
    "    initial start { thermal.temperature { target = whole_model; uniform = 293.15 K } }\n";

fn power(samples: &str) -> String {
    format!(
        "
    signal power : heat_generation_density over time {{
        {samples}
        interpolation = linear
        extrapolation = reject
    }}
    excitation heater {{
        heat_generation {{ target = geometry.cell.region.plate; signal = signal.power }}
    }}
    load_case running {{ include excitation.heater }}"
    )
}

const RAMP: &str =
    "samples = [{ at = 0 s, value = 0 W/m^3 }, { at = 10 s, value = 1000000 W/m^3 }]";
const SWITCHED: &str =
    "samples = [{ at = 0 s, value = 1000000 W/m^3 }, { at = 10 s, value = 0 W/m^3 }]
        jumps = [{ at = 5 s, left = 1000000 W/m^3, right = 0 W/m^3, continuity = right }]";
const LEVEL: &str =
    "samples = [{ at = 0 s, value = 1000000 W/m^3 }, { at = 10 s, value = 1000000 W/m^3 }]";

/// A study of coolant flow and heat takes constant values. `check` and `run` name the load or
/// constraint that changes over time, and the run stops before it meshes.
#[test]
fn flow_and_heat_name_a_load_that_changes_over_time() {
    let wall = "
    signal wall : temperature over time {
        samples = [{ at = 0 s, value = 293.15 K }, { at = 10 s, value = 303.15 K }]
        interpolation = linear
        extrapolation = reject
    }
    constraint heated_wall {
        thermal.temperature { target = geometry.cell.region.heater; value = signal.wall }
    }";
    let speed = "
    signal speed : velocity over time {
        samples = [
            { at = 0 s, value = [0.01, 0, 0] m/s },
            { at = 10 s, value = [0.02, 0, 0] m/s }
        ]
        interpolation = linear
        extrapolation = reject
        frame = global
    }";
    let varying_inlet = plate_beside_coolant(OVER_TEN_SECONDS, &format!("{WARM_START}{speed}"))
        .replacen(
            "value = [0.01 m/s, 0 m/s, 0 m/s]",
            "value = signal.speed",
            1,
        );
    for (source, input) in [
        (
            plate_beside_coolant(OVER_TEN_SECONDS, &format!("{WARM_START}{}", power(RAMP))),
            "Load `excitation.heater`",
        ),
        (
            plate_beside_coolant(
                OVER_TEN_SECONDS,
                &format!("{WARM_START}{}", power(SWITCHED)),
            ),
            "Load `excitation.heater`",
        ),
        (
            plate_beside_coolant(OVER_TEN_SECONDS, &format!("{WARM_START}{wall}")),
            "Constraint `heated_wall`",
        ),
        (varying_inlet, "Constraint `inlet_flow`"),
    ] {
        assert_check_and_run_agree(&source, "fea.admission.varying_input", None);
        let diagnostics = checked_diagnostics(&source);
        let sentence = format!(
            "{input} changes over time, which a study of coolant flow and heat can't use yet. Use a constant value."
        );
        assert!(diagnostics.contains(&sentence), "{diagnostics}");
    }
}

fn checked_diagnostics(source: &str) -> String {
    let temp = TempDir::new().unwrap();
    let project = project_with(&temp, "study.fea", source);
    json(&runmat(&temp, &project, &["check", "study.fea", "--json"]))["diagnostics"].to_string()
}

/// A table with one value is a constant load, a load case that isn't applied changes nothing, and
/// a steady study is checked as before.
#[test]
fn flow_and_heat_take_constant_loads_and_leave_out_unused_ones() {
    let unused = "
    signal level : heat_generation_density over constant { value = 1000000 W/m^3 }
    excitation steady_heater {
        heat_generation { target = geometry.cell.region.plate; signal = signal.level }
    }
    load_case level { include excitation.steady_heater }";
    let one_case = OVER_TEN_SECONDS.replacen(
        "time_step = 1 s",
        "time_step = 1 s; load_cases = [load_case.level]",
        1,
    );
    for source in [
        plate_beside_coolant(OVER_TEN_SECONDS, &format!("{WARM_START}{}", power(LEVEL))),
        plate_beside_coolant(&one_case, &format!("{WARM_START}{}{unused}", power(RAMP))),
        plate_beside_coolant("steady {}", &power(LEVEL)),
        plate_beside_coolant("steady {}", &power(RAMP)),
    ] {
        let diagnostics = checked_diagnostics(&source);
        assert_eq!(diagnostics, "[]", "{source}");
    }
}
