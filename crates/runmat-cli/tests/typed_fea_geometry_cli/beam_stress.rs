//! Stress outputs of beams whose section numbers don't determine the stress.
use super::*;

const FRAME: &str = "portal-frame.fea";
const CODE: &str = "FEA_BEAM_STRESS_UNDETERMINED";

fn general(name: &str, [y, z, radius]: [f64; 3]) -> String {
    format!(
        "section {name} {{ general_beam {{
        area = 10000 mm^2
        iy = 8333333 mm^4
        iz = 8333333 mm^4
        torsion_constant = 14083333 mm^4
        outer_fiber_y = {y} mm
        outer_fiber_z = {z} mm
        torsion_outer_radius = {radius} mm
    }} }}"
    )
}

/// The documented frame with other member sections, and `lines` as its outputs. The first section
/// is `member`; the girder takes `girder` if there is one.
fn frame(sections: &[String], lines: &str) -> TempDir {
    let examples =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/simulation/examples");
    let project = TempDir::new().unwrap();
    fs::create_dir_all(project.path().join("geometry")).unwrap();
    for file in [
        "portal-frame.materials.module",
        "geometry/portal-frame.step",
    ] {
        fs::copy(examples.join(file), project.path().join(file)).unwrap();
    }
    let mut source = fs::read_to_string(examples.join(FRAME)).unwrap();
    let mut replace = |old: &str, new: &str| {
        assert_eq!(source.matches(old).count(), 1, "{old}");
        source = source.replace(old, new);
    };
    replace(
        "    output displacement = analysis.static.field.node.displacement\n",
        lines,
    );
    if !sections.is_empty() {
        replace(
            "section member { rectangular_beam {\n        width = 100 mm\n        height = 100 mm\n    } }",
            &sections.join("\n    "),
        );
    }
    if sections.len() > 1 {
        replace(
            "assign section.member to geometry.frame.region.girder",
            "assign section.girder to geometry.frame.region.girder",
        );
    }
    fs::write(project.path().join(FRAME), source).unwrap();
    project
}

fn json(project: &TempDir, verb: &str) -> Value {
    let output = runmat(project, &[verb, FRAME, "--json"]);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let payload = serde_json::from_str(stdout.trim()).unwrap_or_else(|error| {
        panic!(
            "{verb} gave no JSON ({error}):\n{stdout}\n{}",
            String::from_utf8_lossy(&output.stderr)
        )
    });
    assert!(output.status.success(), "{verb}: {payload:#}");
    payload
}

/// The messages with our code, anywhere in the payload.
fn warnings(payload: &Value) -> Vec<String> {
    match payload {
        Value::Object(map) if map.get("code").and_then(Value::as_str) == Some(CODE) => {
            // The check writes `Warning`, the stored result `warning`.
            let severity = map["severity"].as_str().unwrap();
            assert!(severity.eq_ignore_ascii_case("warning"), "{severity}");
            vec![map["message"].as_str().unwrap().to_owned()]
        }
        Value::Object(map) => map.values().flat_map(warnings).collect(),
        Value::Array(items) => items.iter().flat_map(warnings).collect(),
        _ => Vec::new(),
    }
}

/// The warning `check` gives and the one the run stores, which must be the same.
fn warning(sections: &[String], quantity: &str) -> Option<String> {
    let lines = format!(
        "    output displacement = analysis.static.field.node.displacement
    output s = analysis.static.field.element.{quantity}\n"
    );
    let project = frame(sections, &lines);
    let checked = warnings(&json(&project, "check"));
    let stored = warnings(&json(&project, "run"));
    assert_eq!(stored.len(), checked.len(), "{checked:?} {stored:?}");
    let stored = stored.first().cloned();
    if let Some(stored) = &stored {
        assert!(checked[0].ends_with(stored), "{checked:?} {stored}");
    }
    stored
}

#[test]
fn a_bending_stress_without_its_outer_distance_carries_a_warning() {
    let missing = general("member", [50.0, 0.0, 50.0]);
    let message = warning(&[missing], "beam_bending_stress").unwrap();
    assert_eq!(
        message,
        "Output `s`: the bending stress of section `member` can't be calculated because its \
         outer distance `outer_fiber_z` is 0. The 0 stored for it isn't a result. Give the \
         distance, or use the bending moment."
    );
}

#[test]
fn an_output_without_any_right_value_is_left_out() {
    let none = general("member", [0.0, 0.0, 50.0]);
    let message = warning(&[none.clone()], "beam_bending_stress").unwrap();
    assert!(
        message.starts_with("Output `s` isn't in the result: "),
        "{message}"
    );
    assert!(!message.contains("The 0 stored"), "{message}");
    // The girder has its distances, so the output stays.
    let both = [none, general("girder", [50.0, 50.0, 50.0])];
    let message = warning(&both, "beam_bending_stress").unwrap();
    assert!(message.contains("The 0 stored"), "{message}");
}

#[test]
fn a_torsion_stress_of_a_section_given_by_numbers_says_what_it_is() {
    let square = general("member", [50.0, 50.0, 50.0]);
    let message = warning(&[square], "beam_torsion_stress").unwrap();
    assert!(message.contains("only for round sections"), "{message}");
    // The documented square by its sides, whose torsion radius the program sets itself.
    assert_eq!(warning(&[], "beam_torsion_stress"), None);
    assert_eq!(warning(&[], "beam_bending_stress"), None);
}
