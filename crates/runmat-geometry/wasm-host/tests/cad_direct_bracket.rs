//! Offset face on an L bracket's inside face, which a corner round, a hole and a patterned cut
//! touch: a distance the leg can take moves the face; one past the leg's thickness fails the
//! feature with an error instead of leaving the body as it was.

use serde_json::{json, Value};

fn call(function: &str, args: &[&str]) -> Value {
    let request = json!({ "fn": function, "args": args });
    serde_json::from_str(&runmat_geometry_wasm_host::cad::call(&request.to_string())).expect("json")
}

/// A 50 x 50 mm L section, 4 mm thick, extruded 50 mm, with 2 mm rounds on both corners, a
/// hole through the horizontal leg and a cut through the vertical leg patterned three times.
const BRACKET: &str = "part bracket {
    sketch section on origin.xy {
        bottom = line(start = [0 mm, 0 mm], end = [50 mm, 0 mm])
        foot_end = line(start = [50 mm, 0 mm], end = [50 mm, 4 mm])
        inside_horizontal = line(start = [50 mm, 4 mm], end = [4 mm, 4 mm])
        inside_vertical = line(start = [4 mm, 4 mm], end = [4 mm, 50 mm])
        top_end = line(start = [4 mm, 50 mm], end = [0 mm, 50 mm])
        outside_vertical = line(start = [0 mm, 50 mm], end = [0 mm, 0 mm])
    }
    feature body = extrude(profile = sketch.section, distance = 50 mm)
    feature corner_fillets = fillet(edges = [edges_between(feature.body.face.side(section.inside_horizontal), feature.body.face.side(section.inside_vertical)), edges_between(feature.body.face.side(section.bottom), feature.body.face.side(section.outside_vertical))], radius = 2 mm)
    feature holes = hole(face = feature.body.face.side(section.inside_horizontal), at = { a = point(35 mm, 4 mm, 25 mm) }, diameter = 6 mm, through_all = true)
    sketch slot on origin.yz {
        c = circle(center = [20 mm, 20 mm], radius = 2 mm)
    }
    feature extrude1 = extrude(profile = sketch.slot, through_all = true, mode = cut)
    feature row = pattern(features = [extrude1], layout = linear(direction = origin.z, spacing = 10 mm, count = 3))
    output bracket = { body = feature.body.body }
}
";

/// A 40 x 20 x 10 mm block.
const BLOCK: &str = "part bracket {
    sketch s1 on origin.xy {
        l1 = line(start = [0 mm, 0 mm], end = [40 mm, 0 mm])
        l2 = line(start = [40 mm, 0 mm], end = [40 mm, 20 mm])
        l3 = line(start = [40 mm, 20 mm], end = [0 mm, 20 mm])
        l4 = line(start = [0 mm, 20 mm], end = [0 mm, 0 mm])
    }
    feature body = extrude(profile = sketch.s1, distance = 10 mm)
    output bracket = { body = feature.body.body }
}
";

fn volume(part: &str) -> Result<f64, Value> {
    let mass = call(
        "analyze",
        &[
            "/p/bracket.part",
            part,
            "{}",
            &json!({ "command": "evaluate.mass-properties" }).to_string(),
        ],
    );
    if mass["ok"] != true {
        return Err(mass);
    }
    Ok(mass["data"]["volume"].as_f64().unwrap() * 1e9)
}

/// The part after Offset face on `face` by `d` mm: its text and its error diagnostics.
fn offset(part: &str, face: &str, d: f64) -> (String, Vec<Value>) {
    let request =
        json!({ "command": "direct.offset-face", "values": { "faces": [face], "distance": d } })
            .to_string();
    let out = call("edit", &["/p/bracket.part", part, "{}", &request]);
    assert_eq!(out["ok"], true, "{out}");
    let text = out["files"][0]["text"].as_str().unwrap().to_owned();
    let compiled = call("compile", &["/p/bracket.part", &text, "{}", "{}"]);
    let errors = compiled["diagnostics"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|d| d["severity"] == "error")
        .cloned()
        .collect();
    (text, errors)
}

/// The bracket's inside face is 2271.7 mm² once its round is lifted (46 x 50 mm less the 6 mm
/// hole): 1 mm out adds that, 1 mm in removes it, and the round is rebuilt at 2 mm.
#[test]
fn offset_face_moves_the_bracket_inside_face_by_a_distance_the_leg_allows() {
    let face = "feature.body.face.side(section.inside_horizontal)";
    let before = volume(BRACKET).expect("bracket");
    let slab = 46.0 * 50.0 - std::f64::consts::PI * 9.0;
    for d in [-1.0, 1.0] {
        let (text, errors) = offset(BRACKET, face, d);
        assert!(text.contains("direct.move_faces("), "{text}");
        assert!(errors.is_empty(), "{d} mm: {errors:?}");
        let after = volume(&text).expect("after");
        assert!(
            (after - before - d * slab).abs() < 1.0,
            "{d} mm: {after:.2} mm³ after {before:.2}, want a change of {:.1}",
            d * slab
        );
    }
}

/// 4.21 mm into a 4 mm leg passes through it: the feature fails with an error that says so,
/// rather than regenerating to the bracket as it was.
#[test]
fn offset_face_through_the_whole_leg_fails_with_an_error() {
    let face = "feature.body.face.side(section.inside_horizontal)";
    let (text, errors) = offset(BRACKET, face, -4.21);
    // The error sits on offset1 in the source.
    let at = text.find("feature offset1").expect("offset1") as u64;
    let error = errors
        .iter()
        .find(|e| e["start"].as_u64().is_some_and(|s| s >= at))
        .unwrap_or_else(|| panic!("no error on offset1: {errors:?}\n{text}"));
    let message = error["message"].as_str().unwrap();
    assert!(
        message.contains("passes through the body")
            && message.contains("4.21 mm")
            && message.contains("4 mm thick"),
        "{message}"
    );
}

/// A 10 mm block takes 4.21 mm and 1 mm in either direction: its top face moves by that.
#[test]
fn offset_face_moves_a_block_face() {
    let face = "feature.body.face.side(s1.l3)";
    for d in [-4.21, -1.0, 1.0] {
        let (text, errors) = offset(BLOCK, face, d);
        assert!(errors.is_empty(), "{d} mm: {errors:?}");
        let after = volume(&text).expect("after");
        assert!(
            (after - (8000.0 + 400.0 * d)).abs() < 0.01,
            "{d} mm: {after}"
        );
    }
    // Through the whole 20 mm depth behind the face: an error.
    let (_, errors) = offset(BLOCK, face, -20.0);
    assert!(
        errors.iter().any(|e| e["message"]
            .as_str()
            .unwrap_or("")
            .contains("passes through the body")),
        "{errors:?}"
    );
}
