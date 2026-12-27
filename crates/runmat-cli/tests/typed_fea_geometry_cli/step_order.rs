//! Several steps in one study, whose names sort differently from their order in the study. Each
//! step keeps its own loads and its own result.
use super::structural_load_balance::json_summary;
use super::structural_vertex_moment::{example, example_project, replaced};
use super::*;
use std::collections::BTreeMap;

/// The value of each assessment of a run, by its name.
fn values(project: &TempDir) -> BTreeMap<String, f64> {
    let output = runmat(project, &["run", "src/main.fea", "--json"]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    json_summary(&output)["assessments"]
        .as_array()
        .unwrap()
        .iter()
        .map(|assessment| {
            (
                assessment["definition"]["assessment_id"]
                    .as_str()
                    .unwrap()
                    .to_owned(),
                assessment["result"]["measured"]["value_si"]
                    .as_f64()
                    .unwrap(),
            )
        })
        .collect()
}

#[test]
fn static_steps_run_in_the_order_of_the_study() {
    let mut study = example("portal-frame.fea");
    study = replaced(
        &study,
        "    load_case service { include load.wind }",
        "    load breeze { force on geometry.frame.region.left_top = [2.5, 0, 0] kN }
    load_case service { include load.wind }
    load gust { force on geometry.frame.region.left_top = [5, 0, 0] kN }
    load_case light { include load.breeze }
    load_case middle { include load.gust }",
    );
    study = replaced(
        &study,
        "    analysis static { structural static {} }",
        "    analysis windy { structural static { load_cases = [load_case.service] } }
    analysis mild { structural static { load_cases = [load_case.light] } }
    analysis brisk { structural static { load_cases = [load_case.middle] } }",
    );
    let outputs = ["windy", "mild", "brisk"].map(|step| {
        format!(
            "    output {step} = max(analysis.{step}.field.element.beam_normal_stress, over = geometry.frame.region.left_column)
    assessment {step} {{ value = output.{step}; maximum = 1 GPa; evidence = authored_samples }}\n"
        )
    });
    study = replaced(
        &study,
        "    output displacement = analysis.static.field.node.displacement\n",
        &outputs.concat(),
    );
    let project = example_project(
        "portal-frame",
        &study,
        &example("portal-frame.materials.module"),
    );
    let stress = values(&project);
    assert!(stress["windy"] > 1.0e6, "{stress:?}");
    assert!(
        (stress["windy"] / stress["mild"] - 4.0).abs() < 1.0e-6,
        "{stress:?}"
    );
    assert!(
        (stress["windy"] / stress["brisk"] - 2.0).abs() < 1.0e-6,
        "{stress:?}"
    );
}

#[test]
fn stress_steps_with_given_temperatures_run_in_the_order_of_the_study() {
    let mut study = replaced(
        &example("thermal-stress-static.fea"),
        "./thermal-stress-static.materials.module",
        "./bar.materials.module",
    );
    study = replaced(
        &study,
        "    load_case operating { include load.operating_temperature }",
        "    load warm_temperature { temperature_field on geometry.bar.region.body = 313.15 K }
    load_case operating { include load.operating_temperature }
    load_case warm { include load.warm_temperature }",
    );
    let begin = study.find("    analysis coupled {").unwrap();
    study.truncate(begin);
    study.push_str(
        "    analysis hot { thermomechanical steady { load_cases = [load_case.operating] } }
    analysis cooler { thermomechanical steady { load_cases = [load_case.warm] } }\n",
    );
    for step in ["hot", "cooler"] {
        study.push_str(&format!(
            "    output {step} = interpolate(analysis.{step}.field.node.von_mises_stress, at = [500 mm, 50 mm, 50 mm])
    assessment {step} {{ value = output.{step}; maximum = 1 GPa; evidence = authored_samples }}\n"
        ));
    }
    study.push_str("}\n");
    let project = example_project(
        "bar",
        &study,
        &example("thermal-stress-static.materials.module"),
    );
    // 80 K and 20 K above the reference temperature.
    let stress = values(&project);
    assert!(stress["hot"] > 1.0e8, "{stress:?}");
    assert!(
        (stress["hot"] / stress["cooler"] - 4.0).abs() < 1.0e-6,
        "{stress:?}"
    );
}
