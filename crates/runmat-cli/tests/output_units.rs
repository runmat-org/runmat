//! The unit of a study output reduced over a region or over time, as a script reads it from a
//! solved run. Every output has a name that states another quantity.

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use tempfile::TempDir;

const BAR: &str = r#"import { steel } from "./thermal-stress-static.materials.module"

geometry bar {
    file = "./geometry/bar.step"
    units = mm
    region body : solid { select name "Bar"; expect exactly_one }
    region end_a : face { select name "End A"; expect exactly_one }
    region end_b : face { select name "End B"; expect exactly_one }
}
mesh bar on geometry.bar {
    tetrahedra {
        order = quadratic
        target_size = 0.1 m
        maximum_deviation = 0.001 m
    }
}
model bar {
    thermal { reference_temperature = 293.15 K }
    assign material.steel to geometry.bar.region.body
    MODEL
}
study bar {
    geometry = geometry.bar
    mesh = mesh.bar
    model = model.bar
    STUDY
}
"#;

/// Solves the bar and returns the unit each stored output of `fields` states.
fn units(model: &str, study: &str, fields: &[&str]) -> Vec<String> {
    let temp = TempDir::new().unwrap();
    let project = temp.path().join("project");
    fs::create_dir_all(project.join("geometry")).unwrap();
    let examples = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../docs/simulation/examples");
    for file in [
        "geometry/bar.step",
        "thermal-stress-static.materials.module",
    ] {
        fs::copy(examples.join(file), project.join(file)).unwrap();
    }
    let source = BAR.replace("MODEL", model).replace("STUDY", study);
    fs::write(project.join("study.fea"), &source).unwrap();
    let mut script = String::from("results = fea.results(fea.run(\"study.fea\"));\n");
    for field in fields {
        // A statistic over time is listed under a name `fea.OutputField` does not take.
        let read = if field.ends_with(".series") {
            format!(
                "for k = 1:numel(results.field_descriptors)
    if strcmp(results.field_descriptors{{k}}.field_id, \"{field}\")
        field = results.field_descriptors{{k}};
    end
end
"
            )
        } else {
            format!("field = fea.field(results, fea.OutputField.named(\"{field}\"));\n")
        };
        script.push_str(&read);
        script.push_str("fprintf(\"unit=%s;\\n\", field.unit);\n");
    }
    fs::write(project.join("read.m"), script).unwrap();
    let artifacts = toml::Value::String(temp.path().join("artifacts").to_string_lossy().into());
    let config = temp.path().join("runmat.toml");
    fs::write(
        &config,
        format!(
            "[runtime.accelerate]\nenabled = false\nprovider = \"inprocess\"\n\n[runtime.fea]\nartifact_store = \"filesystem\"\nartifact_root = {artifacts}\nstudy_artifact_root = {artifacts}\n"
        ),
    )
    .unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_runmat"))
        .current_dir(&project)
        .args(["--offline", "run", "read.m"])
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
        .expect("run runmat");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{source}\n{stdout}\n{stderr}");
    let units: Vec<_> = stdout
        .lines()
        .filter_map(|line| line.trim().strip_prefix("unit=")?.strip_suffix(';'))
        .map(str::to_string)
        .collect();
    assert_eq!(units.len(), fields.len(), "{stdout}\n{stderr}");
    units
}

#[test]
fn reduced_mechanical_outputs_state_the_unit_of_their_reduction() {
    let units = units(
        "constraint held { structural.fixed { target = geometry.bar.region.end_a } }
    load pull { traction on geometry.bar.region.end_b = [1000, 0, 0] Pa }
    load_case pulled { include load.pull }",
        "analysis pull { structural static {} }
    output temperature = mean(analysis.pull.field.element.von_mises_stress, over = geometry.bar.region.body)
    output stress_total = integral(analysis.pull.field.element.von_mises_stress, over = geometry.bar.region.body)
    output displacement = resultant(analysis.pull.field.element.stress, over = geometry.bar.region.end_a)
    output velocity = moment(analysis.pull.field.element.stress, about = [0, 0, 0] m, over = geometry.bar.region.end_a)
    output stress = rms(analysis.pull.field.node.displacement, over = geometry.bar.region.body)
    output reaction_force = norm(analysis.pull.field.node.displacement, over = geometry.bar.region.body)",
        &[
            "temperature",
            "stress_total",
            "displacement",
            "velocity",
            "stress",
            "reaction_force",
        ],
    );
    // A norm is the square root of an integral: its unit has half a power of a length.
    assert_eq!(units, ["Pa", "N*m", "N", "N*m", "m", ""]);
}

#[test]
fn a_heat_flow_and_a_variance_over_time_state_their_own_units() {
    let units = units(
        "constraint cold { thermal.temperature { target = geometry.bar.region.end_a; value = 300 K } }
    load source { heat_generation on geometry.bar.region.body = 1000000 W/m^3 }
    load_case heated { include load.source }
    initial start { thermal.temperature { target = geometry.bar.region.body; uniform = 300 K } }",
        "analysis heat {
        thermal transient {
            start_time = 0 s
            end_time = 4 s
            time_step = 1 s
        }
    }
    output pressure = flux(analysis.heat.field.element.heat_flux, through = geometry.bar.region.end_a)
    output velocity = mean(analysis.heat.field.node.temperature, over = geometry.bar.region.body)
    output strain = integral(analysis.heat.field.node.temperature, over = geometry.bar.region.body)
    output history = sample(output.velocity, over = time, at = [0 s, 2 s, 4 s])
    output force = variance(output.history, over = time, weighting = uniform_samples)",
        &["pressure", "velocity", "strain", "force.series"],
    );
    assert_eq!(units, ["W", "K", "K*m^3", "K^2"]);
}
