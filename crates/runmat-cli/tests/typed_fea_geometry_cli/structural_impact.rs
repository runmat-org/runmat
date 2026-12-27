//! Two stacked blocks dropped on the floor, from authored parts to published histories.
use super::*;

/// A square block of `side` and `height`, in millimeters, with named end faces.
fn block(name: &str, side: f64, height: f64) -> String {
    let half = 0.5 * side;
    format!(
        "part {name} {{
    sketch outline on origin.xy {{
        a = line(start = [-{half} mm, -{half} mm], end = [{half} mm, -{half} mm])
        b = line(start = [{half} mm, -{half} mm], end = [{half} mm, {half} mm])
        c = line(start = [{half} mm, {half} mm], end = [-{half} mm, {half} mm])
        d = line(start = [-{half} mm, {half} mm], end = [-{half} mm, -{half} mm])
    }}
    feature body = extrude(profile = sketch.outline, distance = {height} mm)
    region {name}_bottom : face = {{ select = [feature.body.face.start], expect = exactly_one }}
    region {name}_top : face = {{ select = [feature.body.face.end], expect = exactly_one }}
    output {name} = {{ body = feature.body.body, part_number = \"{name}\", color = \"#888888\" }}
}}
"
    )
}

const ASSEMBLY: &str = "import { base } from \"./base.part\"
import { lid } from \"./lid.part\"

assembly stack {
    instance base : base
    instance lid : lid = { placement = offset(translation = [0 mm, 0 mm, 4.05 mm]) }
}
";

const IMPACT_MATERIALS: &str = "material alloy = {
    mass_density = 2700 kg/m^3
    elastic = { youngs_modulus = 70 GPa, poisson_ratio = 0.33 }
    plastic = {
        law = cowper_symonds
        yield_stress = 100 MPa
        isotropic_hardening_modulus = 600 MPa
        reference_strain_rate = 6500 Hz
        rate_exponent = 4
    }
}
";

const IMPACT_STUDY: &str = "import { alloy } from \"./materials.module\"
import { stack } from \"./stack.assembly\"

geometry stack {
    design = stack
    region base : solid { select name \"base\"; expect exactly_one }
    region lid : solid { select name \"lid\"; expect exactly_one }
    region lid_top : face { select name \"lid_top\"; expect exactly_one }
}
mesh stack on geometry.stack {
    tetrahedra {
        order = quadratic
        target_size = 3 mm
    }
}
model stack {
    assign material.alloy to geometry.stack.region.base
    assign material.alloy to geometry.stack.region.lid
    EXTRA
}
study fall {
    geometry = geometry.stack
    mesh = mesh.stack
    model = model.stack
    analysis drop {
        structural impact {
            end_time = 40 us
            output_interval = 1 us
            drop {
                height = 2 m
                down = [0, 0, -1]
                friction = 0.3
            }
            part_contact { friction = 0.2 }
        }
    }
    output displacement = analysis.drop.field.node.displacement
    output peak_stress = max(analysis.drop.field.element.von_mises_stress, over = geometry.stack.region.lid)
    assessment lid_strength {
        value = output.peak_stress
        maximum = 1000 GPa
        evidence = authored_samples
    }
}
";

fn project(extra: &str) -> TempDir {
    let project = TempDir::new().unwrap();
    for (name, source) in [
        ("base.part", block("base", 12.0, 4.0)),
        ("lid.part", block("lid", 9.0, 3.0)),
        ("stack.assembly", ASSEMBLY.into()),
        ("materials.module", IMPACT_MATERIALS.into()),
        ("fall.fea", IMPACT_STUDY.replace("EXTRA", extra)),
        (
            "runmat.toml",
            "[package]\nname = \"fall\"\nversion = \"0.1.0\"\n\n[sources]\nroots = [\".\"]\n"
                .into(),
        ),
    ] {
        fs::write(project.path().join(name), source).unwrap();
    }
    project
}

/// The value an output declared as `id` has in the published run record.
pub(super) fn published_scalar(root: &std::path::Path, id: &str) -> f64 {
    fn search(root: &std::path::Path, id: &str) -> Option<f64> {
        fs::read_dir(root).ok()?.flatten().find_map(|entry| {
            let path = entry.path();
            if path.is_dir() {
                return search(&path, id);
            }
            path.extension().filter(|extension| *extension == "json")?;
            let document: Value = serde_json::from_slice(&fs::read(&path).ok()?).ok()?;
            document["metadata"]["observation_scalars"]
                .as_array()?
                .iter()
                .find(|scalar| scalar["observation_id"] == id)?["value"]
                .as_f64()
        })
    }
    search(root, id).unwrap_or_else(|| panic!("no run record holds output `{id}`"))
}

/// Every published document that holds impact histories.
fn histories(root: &std::path::Path, found: &mut Vec<Value>) {
    for entry in fs::read_dir(root).into_iter().flatten().flatten() {
        let path = entry.path();
        if path.is_dir() {
            histories(&path, found);
        } else if path
            .extension()
            .is_some_and(|extension| extension == "json")
        {
            let document: Value =
                serde_json::from_slice(&fs::read(&path).unwrap()).unwrap_or_default();
            let transient = &document["metadata"]["transient_results"];
            if transient["impact"].is_object() {
                found.push(transient.clone());
            }
        }
    }
}

fn numbers(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|number| number.as_f64().unwrap())
        .collect()
}

// witness: FEA-IMPACT-DYNAMICS-001/public_study @ structural_impact/tet10/public_study; coverage: partial;
//   boundary: A two-part drop from authored parts to published histories.
#[test]
fn dropped_assembly_publishes_part_loads_and_a_closed_energy_balance() {
    let project = project("");
    let study = project.path().join("fall.fea");
    let limit = "    assessment lid_strength {";
    let broken = format!(
        "    assessment lid_broken {{\n        value = output.peak_stress\n        \
         maximum = 1 Pa\n        evidence = authored_samples\n    }}\n{limit}"
    );
    let source = std::fs::read_to_string(&study).unwrap();
    std::fs::write(&study, source.replace(limit, &broken)).unwrap();
    let output = runmat(&project, &["run", "fall.fea", "--json"]);
    let text = String::from_utf8_lossy(&output.stdout).into_owned();
    assert!(
        output.status.success(),
        "stdout={text} stderr={}",
        String::from_utf8_lossy(&output.stderr)
    );
    let summary: Value = serde_json::from_str(&text[text.find('{').unwrap()..]).unwrap();
    assert_eq!(summary["procedure"], "impact");
    let parts = summary["impact"]["parts"].as_array().unwrap();
    assert_eq!(parts.len(), 2);
    assert!(parts
        .iter()
        .all(|part| part["peak_acceleration_g"].as_f64().unwrap() > 1000.0));

    let mut found = Vec::new();
    histories(project.path(), &mut found);
    let transient = found.first().expect("published impact histories");
    let impact = &transient["impact"];
    assert_eq!(transient["integration_method"], "central_difference");
    assert_eq!(numbers(&impact["times_s"]).len(), 41);
    for snapshots in [
        "displacement_snapshots",
        "stress_snapshots",
        "equivalent_plastic_strain_snapshots",
        "contact_pressure_snapshots",
    ] {
        assert_eq!(transient[snapshots].as_array().unwrap().len(), 41);
    }

    // The declared `max` over the lid reaches the run record.
    let peak = published_scalar(project.path(), "peak_stress");
    assert!(peak.is_finite() && peak > 0.0, "peak stress {peak} Pa");
    // A limit on it judges every output time, and the largest stress decides.
    let run: Value = serde_json::from_str(&text).unwrap();
    let verdict = |name: &str| {
        let assessments = run["assessments"].as_array().unwrap();
        let named = |entry: &&Value| entry["definition"]["assessment_id"] == name;
        assessments.iter().find(named).unwrap().clone()
    };
    assert_eq!(verdict("lid_broken")["result"]["status"], "failed");
    let verdict = verdict("lid_strength");
    assert_eq!(verdict["result"]["status"], "passed", "{verdict}");
    assert_eq!(verdict["judged_samples"]["count"], 41, "{verdict}");
    let largest = verdict["evidence"]["value"].as_f64().unwrap();
    assert!(
        largest > peak,
        "{largest} Pa over the run, {peak} Pa at its end"
    );

    // Two blocks: 12 x 12 x 4 mm and 9 x 9 x 3 mm of 2,700 kg/m3, falling 2 m.
    let bodies = impact["bodies"].as_array().unwrap();
    let mass = |name: &str| {
        bodies
            .iter()
            .find(|body| body["name"] == name)
            .unwrap_or_else(|| panic!("no part `{name}` in {bodies:?}"))["mass_kg"]
            .as_f64()
            .unwrap()
    };
    let (base, lid) = (2700.0 * 576e-9, 2700.0 * 243e-9);
    assert!((mass("base") - base).abs() < 1e-9 * base);
    assert!((mass("lid") - lid).abs() < 1e-9 * lid);
    let kinetic = numbers(&impact["energy"]["kinetic_j"]);
    let fallen = (base + lid) * 9.80665 * 2.0;
    assert!((kinetic[0] - fallen).abs() < 1e-9 * fallen);
    assert!(impact["energy_error"].as_f64().unwrap() < 0.02);

    // The floor pushes up, and the lid is stopped by the base, not by the floor.
    let pushed = |forces: &Value| {
        forces
            .as_array()
            .unwrap()
            .iter()
            .map(|force| force[2].as_f64().unwrap())
            .fold(0.0, f64::max)
    };
    assert!(pushed(&impact["floor_force_n"]) > 0.0);
    let lid = bodies.iter().find(|body| body["name"] == "lid").unwrap();
    assert!(pushed(&lid["force_n"]) > 0.0);
}

// witness: FEA-IMPACT-DYNAMICS-001/public_study @ structural_impact/tet10/public_study; coverage: partial;
//   boundary: A traction in an impact study is a check error.
#[test]
fn an_impact_reports_loads_it_would_not_apply() {
    let project = project(
        "load push {\n traction on geometry.stack.region.lid_top = [0, 0, -1] Pa\n }\n load_case all { include load.push }",
    );
    let output = runmat(&project, &["check", "fall.fea", "--json"]);
    let text = String::from_utf8_lossy(&output.stdout);
    assert!(!output.status.success(), "{text}");
    assert!(text.contains("fea.admission.impact"), "{text}");
}

/// Five output intervals of 0.008 ms add up to another last digit than an end time of 0.04 ms, and
/// a history may write its times in another unit. Each output reads the written time, in the run
/// and when the saved result is assessed again.
#[test]
fn an_impact_gives_its_outputs_at_the_written_times() {
    let project = project("");
    let path = project.path().join("fall.fea");
    let study = fs::read_to_string(&path)
        .unwrap()
        .replace("end_time = 40 us", "end_time = 0.04 ms")
        .replace("output_interval = 1 us", "output_interval = 0.008 ms");
    let end = study.rfind('}').unwrap();
    let study = format!(
        "{}    output history = sample(output.peak_stress, over = time, at = [0 us, 24 us, 0.032 ms, 40 us])
    output largest = max(output.history, over = time)
    output computed = sample(output.peak_stress, over = time, at = [0 us, 8 us, 16 us, 24 us, 32 us, 40 us])
    output highest = max(output.computed, over = time)
    assessment computed_times {{ value = output.highest; maximum = 10 GPa; evidence = authored_samples }}
    assessment every_time {{ value = output.peak_stress; maximum = 10 GPa; evidence = authored_samples }}
    assessment written_times {{ value = output.largest; maximum = 10 GPa; evidence = authored_samples }}
}}
",
        &study[..end]
    );
    fs::write(&path, &study).unwrap();
    let json = |args: &[&str]| -> Value {
        let output = runmat(&project, args);
        let text = String::from_utf8_lossy(&output.stdout).into_owned();
        assert!(
            output.status.success(),
            "{args:?} stdout={text} stderr={}",
            String::from_utf8_lossy(&output.stderr)
        );
        serde_json::from_str(&text[text.find('{').unwrap()..]).unwrap()
    };
    let measured = |payload: &Value| -> Vec<(String, f64)> {
        payload["assessments"]
            .as_array()
            .unwrap()
            .iter()
            .map(|assessment| {
                let result = &assessment["result"];
                (
                    result["status"].as_str().unwrap().to_owned(),
                    result["measured"]["value_si"].as_f64().unwrap(),
                )
            })
            .collect()
    };
    assert!(runmat(&project, &["check", "fall.fea"]).status.success());
    let run = json(&["run", "fall.fea", "--json"]);
    let solved = measured(&run);
    let [_, (_, highest), (every_status, every_time), (written_status, largest)] =
        solved.as_slice()
    else {
        panic!("{run:#}");
    };
    assert_eq!(
        (every_status.as_str(), written_status.as_str()),
        ("passed", "passed")
    );
    // The limit on the output judges all six computed times. The highest stress is at 8 us, which
    // the history of four written times leaves out.
    assert_eq!(every_time, highest);
    assert!(
        *largest > 0.0 && every_time > largest,
        "{every_time} {largest}"
    );

    fs::write(&path, study.replace("maximum = 10 GPa", "maximum = 1 Pa")).unwrap();
    let again = json(&[
        "reassess",
        "fall.fea",
        "--study",
        "fall",
        "--original-definition",
        run["study_definition_digest"].as_str().unwrap(),
        "--result-manifest",
        run["result_manifest_artifact_path"].as_str().unwrap(),
        "--json",
    ]);
    assert_eq!(
        measured(&again)[2..],
        [
            ("failed".to_owned(), *every_time),
            ("failed".to_owned(), *largest)
        ]
    );
}
