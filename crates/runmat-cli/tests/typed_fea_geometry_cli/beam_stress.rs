//! Stress outputs of beams against hand values, and of sections whose numbers don't determine them.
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
    json_with_status(project, verb, true)
}

/// `passes`: whether the command ends with success. A run does also with a failed or undecided limit.
fn json_with_status(project: &TempDir, verb: &str, passes: bool) -> Value {
    let output = runmat(project, &[verb, FRAME, "--json"]);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let payload = serde_json::from_str(stdout.trim()).unwrap_or_else(|error| {
        panic!(
            "{verb} gave no JSON ({error}):\n{stdout}\n{}",
            String::from_utf8_lossy(&output.stderr)
        )
    });
    assert_eq!(output.status.success(), passes, "{verb}: {payload:#}");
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
        // The document a host shows names the study the same way.
        assert_eq!(checked[0], format!("study `portal_frame_static`: {stored}"));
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
fn a_warning_names_its_step_in_a_study_with_two_steps() {
    let lines = "    output s = analysis.static.field.element.beam_bending_stress
    output t = analysis.again.field.element.beam_bending_stress\n";
    let project = frame(&[general("member", [50.0, 0.0, 50.0])], lines);
    let first = "analysis static { structural static {} }";
    let both = format!("{first}\n    analysis again {{ structural static {{}} }}");
    edit(&project, false, &[(first, &both)]);
    let stored = warnings(&json(&project, "run"));
    assert_eq!(stored.len(), 2, "{stored:?}");
    assert!(stored[0].starts_with("Step `static`: Output `s`: "));
    assert!(stored[1].starts_with("Step `again`: Output `t`: "));
    let checked = warnings(&json(&project, "check"));
    let named = stored
        .iter()
        .map(|stored| format!("study `portal_frame_static`: {stored}"))
        .collect::<Vec<_>>();
    assert_eq!(checked, named);
}

#[test]
fn an_output_without_any_right_value_is_left_out() {
    let none = general("member", [0.0, 0.0, 50.0]);
    let message = warning(std::slice::from_ref(&none), "beam_bending_stress").unwrap();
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

/// 10 kN across the top of the documented frame, 4 m wide and 3 m high with fixed feet. The
/// slope-deflection solution with stretching members has 8.868 kN m and 3.068 kN at the left foot:
/// 53.21 and 0.31 MPa. The girder has 6.137 kN m and 4.998 kN.
#[test]
fn the_largest_normal_stress_of_a_frame_is_the_hand_value_on_two_meshes() {
    for (size, over, hand, maximum, verdict) in [
        (
            "250 mm",
            "geometry.frame.region.left_column",
            53.516e6,
            "54 MPa",
            "passed",
        ),
        (
            "100 mm",
            "geometry.frame.region.left_column",
            53.516e6,
            "53 MPa",
            "failed",
        ),
        (
            "250 mm",
            "geometry.frame.region.girder",
            37.321e6,
            "40 MPa",
            "passed",
        ),
    ] {
        let lines = format!(
            "    output s = max(analysis.static.field.element.beam_normal_stress, over = {over})
    assessment strength {{
        value = output.s
        maximum = {maximum}
        evidence = authored_samples
    }}\n"
        );
        let project = frame(&[], &lines);
        let path = project.path().join(FRAME);
        let source = fs::read_to_string(&path).unwrap();
        fs::write(
            &path,
            source.replace("target_size = 250 mm", &format!("target_size = {size}")),
        )
        .unwrap();
        let payload = json(&project, "run");
        let result = &payload["assessments"][0]["result"];
        let measured = &result["measured"];
        let value = measured
            .as_f64()
            .or_else(|| measured["value_si"].as_f64())
            .unwrap_or_else(|| panic!("{payload:#}"));
        assert!(
            (value / hand - 1.0).abs() < 2.0e-4,
            "{over}: {value} against {hand}"
        );
        assert_eq!(result["status"], verdict);
    }
}

#[test]
fn a_largest_normal_stress_is_left_out_when_one_beam_has_no_value() {
    let sections = [
        general("member", [50.0, 50.0, 50.0]),
        general("girder", [50.0, 0.0, 50.0]),
    ];
    let lines = |over: &str| {
        format!(
            "    output s = max(analysis.static.field.element.beam_normal_stress, over = {over})
    assessment strength {{
        value = output.s
        maximum = 1 GPa
        evidence = authored_samples
    }}\n"
        )
    };
    let project = frame(&sections, &lines("geometry.frame.region.girder"));
    let payload = json(&project, "run");
    let result = &payload["assessments"][0]["result"];
    assert_eq!(result["status"], "indeterminate", "{payload:#}");
    assert_eq!(result["issue"], "missing_output", "{payload:#}");
    let message = &warnings(&payload)[0];
    assert!(
        message.starts_with("Output `s` isn't in the result: "),
        "{message}"
    );
    assert!(message.contains("section `girder`"), "{message}");
    // The left column doesn't have that section.
    let project = frame(&sections, &lines("geometry.frame.region.left_column"));
    let payload = json(&project, "run");
    assert_eq!(warnings(&payload), Vec::<String>::new());
}

/// Changes the study, and lets the edges `Right column` and `Left column` of the file carry the
/// same name if `columns` is given.
fn edit(project: &TempDir, columns: bool, edits: &[(&str, &str)]) {
    let path = project.path().join(FRAME);
    let mut source = fs::read_to_string(&path).unwrap();
    for (old, new) in edits {
        assert!(source.contains(old), "{old}");
        source = source.replace(old, new);
    }
    fs::write(&path, source).unwrap();
    if columns {
        let path = project.path().join("geometry/portal-frame.step");
        let step = fs::read_to_string(&path).unwrap();
        assert_eq!(step.matches("'Right column'").count(), 1);
        fs::write(&path, step.replace("'Right column'", "'Left column'")).unwrap();
    }
}

const GIRDER: &str = "region girder : edge { select name \"Girder\"; expect exactly_one }";
const RIGHT: &str = "select name \"Right column\"; expect exactly_one";
const LEFT: &str = "select name \"Left column\"; expect exactly_one";

fn normal_stress_over(region: &str) -> String {
    format!(
        "    output s = max(analysis.static.field.element.beam_normal_stress, over = geometry.frame.region.{region})
    assessment strength {{
        value = output.s
        maximum = 1 GPa
        evidence = authored_samples
    }}\n"
    )
}

fn measured(payload: &Value) -> f64 {
    let measured = &payload["assessments"][0]["result"]["measured"];
    measured
        .as_f64()
        .or_else(|| measured["value_si"].as_f64())
        .unwrap_or_else(|| panic!("{payload:#}"))
}

#[test]
fn an_output_can_name_the_edges_of_a_section_in_another_way() {
    let second = format!(
        "{GIRDER}\n    {}",
        GIRDER.replace("region girder", "region beam")
    );
    // Both columns carry one name in the file, so that one region holds two members.
    let mut both = vec![
        (
            RIGHT.to_owned(),
            "select name \"Left column\"; expect one_or_more".to_owned(),
        ),
        (
            format!("    region left_column : edge {{ {LEFT} }}\n"),
            String::new(),
        ),
    ];
    for kind in ["material.steel", "section.member", "orientation.frame_axes"] {
        both.push((
            format!("    assign {kind} to geometry.frame.region.left_column\n"),
            String::new(),
        ));
    }
    let named = vec![(GIRDER.to_owned(), second)];
    for (region, columns, edits, hand) in [
        ("girder", false, &named, 37.321e6),
        ("beam", false, &named, 37.321e6),
        ("right_column", true, &both, 53.516e6),
    ] {
        let project = frame(&[], &normal_stress_over(region));
        let edits = edits
            .iter()
            .map(|(old, new)| (old.as_str(), new.as_str()))
            .collect::<Vec<_>>();
        edit(&project, columns, &edits);
        json(&project, "check");
        let value = measured(&json(&project, "run"));
        assert!(
            (value / hand - 1.0).abs() < 2.0e-4,
            "{region}: {value} against {hand}"
        );
    }
}

#[test]
fn a_second_name_reads_only_the_sections_of_its_own_edges() {
    let second = format!(
        "{GIRDER}\n    {}",
        GIRDER.replace("region girder", "region beam")
    );
    for (girder, member, left_out) in [
        ([50.0, 50.0], [50.0, 0.0], false),
        ([50.0, 0.0], [50.0, 50.0], true),
    ] {
        let sections = [
            general("member", [member[0], member[1], 50.0]),
            general("girder", [girder[0], girder[1], 50.0]),
        ];
        let project = frame(&sections, &normal_stress_over("beam"));
        edit(&project, false, &[(GIRDER, &second)]);
        let checked = warnings(&json(&project, "check"));
        let payload = json(&project, "run");
        let stored = warnings(&payload);
        assert_eq!(checked.len(), usize::from(left_out), "{checked:?}");
        assert_eq!(stored.len(), usize::from(left_out), "{stored:?}");
        let status = if left_out { "indeterminate" } else { "passed" };
        assert_eq!(payload["assessments"][0]["result"]["status"], status);
    }
}

#[test]
fn an_output_over_edges_without_a_section_is_refused() {
    let without = ["material.steel", "section.member", "orientation.frame_axes"]
        .map(|kind| format!("    assign {kind} to geometry.frame.region.ground\n"));
    let edits = without.each_ref().map(|line| (line.as_str(), "")).to_vec();
    let project = frame(&[], &normal_stress_over("ground"));
    edit(&project, false, &edits);
    let payload = json_with_status(&project, "check", false);
    let text = payload.to_string();
    assert!(
        text.contains("Output `s` reads `beam_normal_stress` over the region `ground`"),
        "{payload:#}"
    );
    assert!(
        text.contains("`girder`, `left_column`, `right_column`"),
        "{payload:#}"
    );
}
