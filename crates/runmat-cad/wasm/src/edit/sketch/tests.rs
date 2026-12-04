use crate::runtime::compile_part;
use serde_json::{json, Value};

pub(super) const PLATE: &str = "part plate {\n    sketch s1 on origin.xy {\n        l1 = line(start = [0 mm, 0 mm], end = [40 mm, 0 mm])\n        l2 = line(start = [40 mm, 0 mm], end = [40 mm, 20 mm])\n        l3 = line(start = [40 mm, 20 mm], end = [0 mm, 20 mm])\n        l4 = line(start = [0 mm, 20 mm], end = [0 mm, 0 mm])\n    }\n    feature body = extrude(profile = sketch.s1, distance = 5 mm)\n}\n";

pub(super) fn run(text: &str, command: &str, values: Value) -> Value {
    let request = json!({ "command": command, "values": values }).to_string();
    serde_json::from_str(&crate::edit::edit_json(
        "/p/plate.part",
        text,
        &Default::default(),
        &request,
    ))
    .unwrap()
}

pub(super) fn applied(text: &str, command: &str, values: Value) -> String {
    let out = run(text, command, values);
    assert_eq!(out["ok"], true, "{out}");
    let text = out["files"][0]["text"].as_str().unwrap().to_owned();
    compile_part("/p/plate.part", &text).unwrap_or_else(|d| panic!("{d:?}\n{text}"));
    text
}

/// The lines of `after` that `before` doesn't have.
pub(super) fn added(before: &str, after: &str) -> Vec<String> {
    after
        .lines()
        .filter(|l| !before.lines().any(|b| b == *l))
        .map(str::to_owned)
        .collect()
}

#[test]
fn a_sketch_starts_on_a_picked_plane_or_face() {
    let on_top = applied(PLATE, "part.sketch", json!({ "plane": "origin:front" }));
    assert_eq!(
        added(PLATE, &on_top),
        vec!["    sketch sketch1 on origin.zx {"]
    );
    let on_face = applied(
        PLATE,
        "part.sketch",
        json!({ "plane": ["feature.body.face.end"] }),
    );
    assert!(
        added(PLATE, &on_face)[0].starts_with("    sketch sketch1 on feature.body.face.end"),
        "{on_face}"
    );
}

/// A sketch on a curved face is refused when the face is picked, with the code the rebuild
/// gives (`cad.ref.kind_mismatch`), and no edit is written. The flat end of the same disc is a
/// sketch plane.
#[test]
fn a_sketch_on_a_curved_face_is_refused_at_the_pick() {
    const DISC: &str = "part plate {\n    sketch s1 on origin.xy {\n        c1 = circle(center = [0 mm, 0 mm], radius = 10 mm)\n    }\n    feature body = extrude(profile = sketch.s1, distance = 5 mm)\n}\n";
    let out = run(
        DISC,
        "part.sketch",
        json!({ "plane": ["feature.body.face.side(s1.c1)"] }),
    );
    assert_eq!(out["ok"], false, "{out}");
    let message = out["message"].as_str().unwrap();
    assert!(
        message.starts_with("cad.ref.kind_mismatch:") && message.contains("is not planar"),
        "{message}"
    );
    let on_end = applied(
        DISC,
        "part.sketch",
        json!({ "plane": ["feature.body.face.end"] }),
    );
    assert!(
        added(DISC, &on_end)[0].starts_with("    sketch sketch1 on feature.body.face.end"),
        "{on_end}"
    );
}

/// An agent that sent `part.sketch` with no plane, or with a plane in a form the part grammar
/// doesn't take, got "pick a plane" with nothing to go on and gave up on the part.
#[test]
fn a_sketch_without_a_usable_plane_names_the_forms_with_an_example() {
    for values in [
        json!({}),
        json!({ "plane": "plane:XY" }),
        json!({ "plane": "XY" }),
    ] {
        let out = run(PLATE, "part.sketch", values.clone());
        assert_eq!(out["ok"], false, "{out}");
        let message = out["message"].as_str().unwrap();
        for form in [
            "origin.xy",
            "origin:top",
            "plane.<name>",
            "feature.body.face.end",
            r#""values": {"plane": "origin.xy"}"#,
        ] {
            assert!(message.contains(form), "{values}: {message}");
        }
    }
    // The same in source text: `on XY` names the plane forms, not the model's internal types.
    let text = PLATE.replace("sketch s1 on origin.xy", "sketch s1 on XY");
    let diagnostics = match compile_part("/p/plate.part", &text) {
        Ok(_) => panic!("`on XY` isn't a plane"),
        Err(d) => format!("{d:?}"),
    };
    assert!(
        diagnostics.contains("origin.xy") && diagnostics.contains("sketch base on origin.xy"),
        "{diagnostics}"
    );
    assert!(
        !diagnostics.contains("PlaneRef") && !diagnostics.contains("internally tagged"),
        "{diagnostics}"
    );
    let on_xy = applied(PLATE, "part.sketch", json!({ "plane": "origin.xy" }));
    assert_eq!(
        added(PLATE, &on_xy),
        vec!["    sketch sketch1 on origin.xy {"]
    );
}

#[test]
fn drawing_tools_write_entities_into_the_open_sketch() {
    // A line from l2's end (snapped) along x: one statement and its horizontal relation.
    let line = applied(
        PLATE,
        "sketch.line",
        json!({ "sketch": "s1", "start": { "x": 40, "y": 20, "of": "l2.end" }, "end": { "x": 60, "y": 20 }, "align": "horizontal" }),
    );
    assert_eq!(
        added(PLATE, &line),
        vec![
            "        l5 = line(start = l2.end, end = [60 mm, 20 mm])",
            "        constrain horizontal(l5)"
        ]
    );
    // A rectangle: four lines sharing corners, two horizontal and two vertical.
    let rect = applied(
        PLATE,
        "sketch.rectangle",
        json!({ "sketch": "s1", "type": "corner", "first": { "x": 5, "y": 5 }, "second": { "x": 15, "y": 12 } }),
    );
    let new = added(PLATE, &rect);
    assert_eq!(
        new.iter().filter(|l| l.contains("= line(")).count(),
        4,
        "{new:?}"
    );
    assert!(
        new.contains(&"        l6 = line(start = l5.end, end = [15 mm, 12 mm])".to_owned()),
        "{new:?}"
    );
    assert_eq!(
        new.iter()
            .filter(|l| l.contains("constrain horizontal"))
            .count(),
        2
    );
    assert_eq!(
        new.iter()
            .filter(|l| l.contains("constrain vertical"))
            .count(),
        2
    );
    // A hexagon: six lines in a closed chain, all equal, its first corner on +x.
    let hex = applied(
        PLATE,
        "sketch.polygon",
        json!({ "sketch": "s1", "sides": 6, "center": { "x": 20, "y": 20 }, "radius": 5, "fit": "inscribed", "rotation": 0 }),
    );
    let new = added(PLATE, &hex);
    assert_eq!(
        new.iter().filter(|l| l.contains("= line(")).count(),
        6,
        "{new:?}"
    );
    assert_eq!(
        new.iter().filter(|l| l.contains("constrain equal")).count(),
        5,
        "{new:?}"
    );
    assert!(
        new.iter().any(|l| l.contains("start = [25 mm, 20 mm]")),
        "{new:?}"
    );
    // A circle, a slot (two lines, two arcs, tangent and equal), a point.
    let circle = applied(
        PLATE,
        "sketch.circle",
        json!({ "sketch": "s1", "type": "center", "center": { "x": 30, "y": 10 }, "radius": 3 }),
    );
    assert_eq!(
        added(PLATE, &circle),
        vec!["        c1 = circle(center = [30 mm, 10 mm], radius = 3 mm)"]
    );
    let slot = applied(
        PLATE,
        "sketch.slot",
        json!({ "sketch": "s1", "type": "straight", "start": { "x": 10, "y": 30 }, "end": { "x": 30, "y": 30 }, "width": 6 }),
    );
    let new = added(PLATE, &slot);
    assert_eq!(
        new.iter().filter(|l| l.contains("= arc(")).count(),
        2,
        "{new:?}"
    );
    assert_eq!(
        new.iter()
            .filter(|l| l.contains("constrain tangent"))
            .count(),
        4,
        "{new:?}"
    );
    // A tool the sketch dispatcher has no code for says so and marks the call, so the command
    // registry's build check finds it.
    crate::edit::take_unhandled();
    let unknown = run(PLATE, "sketch.no-such-tool", json!({ "sketch": "s1" }));
    assert_eq!(unknown["ok"], false);
    assert!(
        unknown["message"]
            .as_str()
            .unwrap()
            .contains("has no handler"),
        "{unknown}"
    );
    assert!(crate::edit::take_unhandled());
}

#[test]
fn relations_and_dimensions_take_canvas_picks() {
    let par = applied(
        PLATE,
        "sketch.constraint",
        json!({ "sketch": "s1", "relation": "parallel", "entities": ["sketch.s1.l1", "sketch.s1.l3"] }),
    );
    assert_eq!(
        added(PLATE, &par),
        vec!["        constrain parallel(l1, l3)"]
    );
    let len = applied(
        PLATE,
        "sketch.dimension",
        json!({ "sketch": "s1", "entities": ["sketch.s1.l1"], "value": 40 }),
    );
    assert_eq!(
        added(PLATE, &len),
        vec!["        constrain length(l1) = 40 mm"]
    );
    let dist = applied(
        PLATE,
        "sketch.dimension",
        json!({ "sketch": "s1", "entities": ["sketch.s1.l1.start", "sketch.s1.l2.end"], "value": 44.72 }),
    );
    assert_eq!(
        added(PLATE, &dist),
        vec!["        constrain distance(l1.start, l2.end) = 44.72 mm"]
    );
    let bad = run(
        PLATE,
        "sketch.constraint",
        json!({ "sketch": "s1", "relation": "parallel", "entities": ["sketch.s1.l1"] }),
    );
    assert_eq!(bad["ok"], false);
}

/// A dimension placed without a value keeps the size the sketch has now, as the editor shows
/// it before a value is typed.
#[test]
fn a_dimension_without_a_value_keeps_the_current_size() {
    let dimension = |entities: Value| {
        added(
            PLATE,
            &applied(
                PLATE,
                "sketch.dimension",
                json!({ "sketch": "s1", "entities": entities }),
            ),
        )
    };
    assert_eq!(
        dimension(json!(["sketch.s1.l2"])),
        vec!["        constrain length(l2) = 20 mm"]
    );
    assert_eq!(
        dimension(json!(["sketch.s1.l1", "sketch.s1.l3"])),
        vec!["        constrain distance(l1, l3) = 20 mm"]
    );
}

/// A plate with a line across it (l5, x = 20) and a circle on the right edge (c1).
const CROSSED: &str = "part plate {\n    sketch s1 on origin.xy {\n        l1 = line(start = [0 mm, 0 mm], end = [40 mm, 0 mm])\n        l2 = line(start = [40 mm, 0 mm], end = [40 mm, 20 mm])\n        l3 = line(start = [40 mm, 20 mm], end = [0 mm, 20 mm])\n        l4 = line(start = [0 mm, 20 mm], end = [0 mm, 0 mm])\n        l5 = line(start = [20 mm, -10 mm], end = [20 mm, 30 mm])\n        c1 = circle(center = [40 mm, 10 mm], radius = 5 mm)\n    }\n}\n";

#[test]
fn trim_removes_the_piece_around_the_click() {
    // The end of l5 outside the plate, above l3, goes: l5 now ends on l3.
    let top = applied(
        CROSSED,
        "sketch.trim",
        json!({ "sketch": "s1", "entities": ["sketch.s1.l5"], "at": { "x": 20, "y": 26 } }),
    );
    assert!(
        top.contains("l5 = line(start = [20 mm, -10 mm], end = [20 mm, 20 mm])"),
        "{top}"
    );
    // l1's piece left of l5 goes: l1 now starts on l5.
    let left = applied(
        CROSSED,
        "sketch.trim",
        json!({ "sketch": "s1", "entities": ["sketch.s1.l1"], "at": { "x": 10, "y": 0 } }),
    );
    assert!(
        left.contains("l1 = line(start = [20 mm, 0 mm], end = [40 mm, 0 mm])"),
        "{left}"
    );
    // Nothing crosses l4 but its own corners: a click on it deletes it.
    let gone = applied(
        CROSSED,
        "sketch.trim",
        json!({ "sketch": "s1", "entities": ["sketch.s1.l4"], "at": { "x": 0, "y": 10 } }),
    );
    assert!(!gone.contains("l4 = line"), "{gone}");
    // The middle of l2, inside the circle, goes: l2 splits at the circle.
    let split = applied(
        CROSSED,
        "sketch.trim",
        json!({ "sketch": "s1", "entities": ["sketch.s1.l2"], "at": { "x": 40, "y": 10 } }),
    );
    assert!(
        split.contains("l2 = line(start = [40 mm, 0 mm], end = [40 mm, 5 mm])"),
        "{split}"
    );
    assert!(
        split.contains("line(start = [40 mm, 15 mm], end = [40 mm, 20 mm])"),
        "{split}"
    );
    // The circle's half inside the plate goes: an arc remains, outside.
    let arc = applied(
        CROSSED,
        "sketch.trim",
        json!({ "sketch": "s1", "entities": ["sketch.s1.c1"], "at": { "x": 35, "y": 10 } }),
    );
    assert!(
        arc.contains(
            "c1 = arc(center = [40 mm, 10 mm], start = [40 mm, 5 mm], end = [40 mm, 15 mm])"
        ),
        "{arc}"
    );
}

#[test]
fn extend_runs_a_line_end_to_the_next_curve() {
    let text = CROSSED.replace(
        "l5 = line(start = [20 mm, -10 mm], end = [20 mm, 30 mm])",
        "l5 = line(start = [20 mm, 5 mm], end = [20 mm, 12 mm])",
    );
    let up = applied(
        &text,
        "sketch.extend",
        json!({ "sketch": "s1", "entities": ["sketch.s1.l5"], "at": { "x": 20, "y": 11 } }),
    );
    assert!(
        up.contains("l5 = line(start = [20 mm, 5 mm], end = [20 mm, 20 mm])"),
        "{up}"
    );
    let down = applied(
        &text,
        "sketch.extend",
        json!({ "sketch": "s1", "entities": ["sketch.s1.l5"], "at": { "x": 20, "y": 6 } }),
    );
    assert!(
        down.contains("l5 = line(start = [20 mm, 0 mm], end = [20 mm, 12 mm])"),
        "{down}"
    );
    // Picked without a click (the panel or the Outline): the end with the nearer curve goes.
    let nearer = applied(
        &text,
        "sketch.extend",
        json!({ "sketch": "s1", "entities": ["sketch.s1.l5"] }),
    );
    assert!(
        nearer.contains("l5 = line(start = [20 mm, 0 mm], end = [20 mm, 12 mm])"),
        "{nearer}"
    );
    let none = run(
        &text.replace(
            "l3 = line(start = [40 mm, 20 mm], end = [0 mm, 20 mm])\n",
            "",
        ),
        "sketch.extend",
        json!({ "sketch": "s1", "entities": ["sketch.s1.l5"], "at": { "x": 20, "y": 11 } }),
    );
    assert_eq!(none["ok"], false, "{none}");
}

#[test]
fn fillet_and_chamfer_round_and_bevel_a_corner_and_the_part_still_extrudes() {
    let round = applied(
        PLATE,
        "sketch.fillet",
        json!({ "sketch": "s1", "corners": ["sketch.s1.l1.end"], "radius": 5 }),
    );
    let new = added(PLATE, &round);
    assert!(
        new.iter()
            .any(|l| l.contains("l1 = line(start = [0 mm, 0 mm], end = [35 mm, 0 mm])")),
        "{round}"
    );
    assert!(
        new.iter().any(|l| l.contains("arc(center = [35 mm, 5 mm]")
            && l.contains("l1.end")
            && l.contains("l2.start")),
        "{round}"
    );
    assert!(
        new.iter().any(|l| l.contains("tangent")) && new.iter().any(|l| l.contains("radius")),
        "{round}"
    );
    // Picked as the two lines that meet there.
    let bevel = applied(
        PLATE,
        "sketch.chamfer",
        json!({ "sketch": "s1", "corners": ["sketch.s1.l2", "sketch.s1.l3"], "distance": 4, "angle": 45 }),
    );
    assert!(
        bevel.contains("[40 mm, 16 mm]") && bevel.contains("[36 mm, 20 mm]"),
        "{bevel}"
    );
    let too_big = run(
        PLATE,
        "sketch.fillet",
        json!({ "sketch": "s1", "corners": ["sketch.s1.l1.end"], "radius": 30 }),
    );
    assert_eq!(too_big["ok"], false, "{too_big}");
}

#[test]
fn mirror_pattern_and_transform_copy_or_move_the_picked_entities() {
    let holes = PLATE.replace("        l4 = line(start = [0 mm, 20 mm], end = [0 mm, 0 mm])\n", "        l4 = line(start = [0 mm, 20 mm], end = [0 mm, 0 mm])\n        c1 = circle(center = [10 mm, 10 mm], radius = 3 mm)\n        l5 = line(start = [20 mm, 0 mm], end = [20 mm, 20 mm])\n");
    let mirrored = applied(
        &holes,
        "sketch.mirror",
        json!({ "sketch": "s1", "entities": ["sketch.s1.c1"], "about": ["sketch.s1.l5"] }),
    );
    assert!(
        added(&holes, &mirrored)
            .iter()
            .any(|l| l.contains("c2 = circle(center = [30 mm, 10 mm], radius = 3 mm)")),
        "{mirrored}"
    );
    let row = applied(
        &holes,
        "sketch.pattern",
        json!({ "sketch": "s1", "layout": "linear", "entities": ["sketch.s1.c1"], "spacing": 8, "direction": 0, "instances": 3 }),
    );
    assert!(
        row.contains("center = [18 mm, 10 mm]") && row.contains("center = [26 mm, 10 mm]"),
        "{row}"
    );
    let ring = applied(
        &holes,
        "sketch.pattern",
        json!({ "sketch": "s1", "layout": "circular", "entities": ["sketch.s1.c1"], "center": { "x": 20, "y": 10 }, "angle": 360, "instances": 2 }),
    );
    assert!(ring.contains("center = [30 mm, 10 mm]"), "{ring}");
    let moved = applied(
        &holes,
        "sketch.transform",
        json!({ "sketch": "s1", "type": "move", "entities": ["sketch.s1.c1"], "dx": 2, "dy": -1 }),
    );
    assert!(
        moved.contains("c1 = circle(center = [12 mm, 9 mm]"),
        "{moved}"
    );
    let scaled = applied(
        &holes,
        "sketch.transform",
        json!({ "sketch": "s1", "type": "scale", "entities": ["sketch.s1.c1"], "base": { "x": 10, "y": 10 }, "factor": 2 }),
    );
    assert!(scaled.contains("radius = 6 mm"), "{scaled}");
}

#[test]
fn split_construction_and_auto_constrain() {
    let split = applied(
        PLATE,
        "sketch.split",
        json!({ "sketch": "s1", "entity": ["sketch.s1.l1"], "at": { "x": 15, "y": 0 } }),
    );
    assert!(
        split.contains("l1 = line(start = [0 mm, 0 mm], end = [15 mm, 0 mm])")
            && split.contains("start = l1.end, end = [40 mm, 0 mm]"),
        "{split}"
    );
    let open = PLATE.replace(
        "    feature body = extrude(profile = sketch.s1, distance = 5 mm)\n",
        "",
    );
    let toggled = applied(
        &open,
        "sketch.construction",
        json!({ "sketch": "s1", "entities": ["sketch.s1.l4"] }),
    );
    assert_ne!(toggled, open);
    let back = applied(
        &toggled,
        "sketch.construction",
        json!({ "sketch": "s1", "entities": ["sketch.s1.l4"] }),
    );
    assert_eq!(back, open);
    let auto = applied(PLATE, "sketch.auto-constrain", json!({ "sketch": "s1" }));
    let new = added(PLATE, &auto);
    assert_eq!(
        new.iter().filter(|l| l.contains("horizontal")).count(),
        2,
        "{auto}"
    );
    assert_eq!(
        new.iter().filter(|l| l.contains("vertical")).count(),
        2,
        "{auto}"
    );
    assert_eq!(
        new.iter().filter(|l| l.contains("coincident")).count(),
        4,
        "{auto}"
    );
    let again = run(&auto, "sketch.auto-constrain", json!({ "sketch": "s1" }));
    assert_eq!(again["ok"], false, "{again}");
}

/// A plate with a mirror line (l5, x = 20), a line on l1's line (l6), two circles and a point.
const RELATED: &str = "part plate {\n    sketch s1 on origin.xy {\n        l1 = line(start = [0 mm, 0 mm], end = [40 mm, 0 mm])\n        l2 = line(start = [40 mm, 0 mm], end = [40 mm, 20 mm])\n        l3 = line(start = [40 mm, 20 mm], end = [0 mm, 20 mm])\n        l4 = line(start = [0 mm, 20 mm], end = [0 mm, 0 mm])\n        l5 = line(start = [20 mm, -10 mm], end = [20 mm, 30 mm])\n        l6 = line(start = [50 mm, 1 mm], end = [60 mm, 1 mm])\n        c1 = circle(center = [10 mm, 10 mm], radius = 3 mm)\n        c2 = circle(center = [11 mm, 10 mm], radius = 4 mm)\n        p1 = point(at = [18 mm, 2 mm])\n    }\n}\n";

#[test]
fn every_relation_the_menu_offers_is_written_and_solved() {
    let catalog = serde_json::to_value(
        runmat_cad::commands::catalog()
            .command("sketch.constraint")
            .unwrap(),
    )
    .unwrap();
    let offered: Vec<String> = catalog["inputs"][0]["options"]
        .as_array()
        .unwrap()
        .iter()
        .map(|o| o["value"].as_str().unwrap().to_owned())
        .collect();
    let picks = |relation: &str| -> (Vec<&str>, &str) {
        match relation {
            "coincident" => (vec!["p1.at", "l1.start"], "coincident(p1.at, l1.start)"),
            "horizontal" => (vec!["l1"], "horizontal(l1)"),
            "vertical" => (vec!["l2"], "vertical(l2)"),
            "parallel" => (vec!["l1", "l3"], "parallel(l1, l3)"),
            "perpendicular" => (vec!["l1", "l2"], "perpendicular(l1, l2)"),
            "tangent" => (vec!["l1", "c1"], "tangent(l1, c1)"),
            "equal" => (vec!["l1", "l2"], "equal(l1, l2)"),
            "concentric" => (vec!["c1", "c2"], "concentric(c1, c2)"),
            // Picked line first: the point still comes first in the file.
            "midpoint" => (vec!["l1", "p1.at"], "midpoint(p1.at, l1)"),
            "symmetric" => (
                vec!["l1.start", "l1.end", "l5"],
                "symmetric(l1.start, l1.end, l5)",
            ),
            "collinear" => (vec!["l1", "l6"], "collinear(l1, l6)"),
            "coradial" => (vec!["c1", "c2"], "coradial(c1, c2)"),
            "fix" => (vec!["p1.at"], "fix(p1.at)"),
            other => {
                panic!("the Relations menu offers `{other}` and this test has no picks for it")
            }
        }
    };
    for relation in &offered {
        let (entities, written) = picks(relation);
        let entities: Vec<String> = entities.iter().map(|e| format!("sketch.s1.{e}")).collect();
        let text = applied(
            RELATED,
            "sketch.constraint",
            json!({ "sketch": "s1", "relation": relation, "entities": entities }),
        );
        assert_eq!(
            added(RELATED, &text),
            vec![format!("        constrain {written}")],
            "{relation}"
        );
    }
}

#[test]
fn a_midpoint_relation_puts_the_point_halfway_along_the_line() {
    let text = applied(
        RELATED,
        "sketch.constraint",
        json!({ "sketch": "s1", "relation": "midpoint", "entities": ["sketch.s1.p1.at", "sketch.s1.l1"] }),
    );
    let part = compile_part("/p/plate.part", &text).unwrap();
    let display = serde_json::to_value(&part.display).unwrap();
    let points = display["sketches"][0]["entities"].as_array().unwrap();
    let at = points.iter().find(|e| e["id"] == "p1").unwrap()["points"]["at"].clone();
    let (start, end) = {
        let l1 = points.iter().find(|e| e["id"] == "l1").unwrap();
        (l1["points"]["start"].clone(), l1["points"]["end"].clone())
    };
    for axis in 0..2 {
        let mid = (start[axis].as_f64().unwrap() + end[axis].as_f64().unwrap()) / 2.0;
        // Display coordinates are f32 metres.
        assert!(
            (at[axis].as_f64().unwrap() - mid).abs() < 1e-7,
            "{at} vs {start} .. {end}"
        );
    }
}

#[test]
fn an_angle_that_clashes_is_a_conflict_and_leaves_the_rectangle_where_it_was() {
    let boxed = PLATE.replace(
        "        l4 = line(start = [0 mm, 20 mm], end = [0 mm, 0 mm])\n",
        "        l4 = line(start = [0 mm, 20 mm], end = [0 mm, 0 mm])\n        constrain horizontal(l1)\n        constrain vertical(l2)\n        constrain horizontal(l3)\n        constrain vertical(l4)\n        constrain length(l1) = 40 mm\n",
    );
    let shown = |text: &str| {
        let part = compile_part("/p/plate.part", text).unwrap();
        serde_json::to_value(&part.display).unwrap()["sketches"][0].clone()
    };
    let before = shown(&boxed);
    assert_eq!(before["status"], "under_defined", "{before}");
    let out = run(
        &boxed,
        "sketch.dimension",
        json!({ "sketch": "s1", "type": "angle", "entities": ["sketch.s1.l3", "sketch.s1.l2"], "value": 5 }),
    );
    assert_eq!(out["ok"], true, "{out}");
    let after = shown(out["files"][0]["text"].as_str().unwrap());
    assert_eq!(after["status"], "over_defined", "{after}");
    assert_eq!(after["conflicting"], json!([5]), "{after}");
    let points = |sketch: &Value| -> Vec<Value> {
        sketch["entities"]
            .as_array()
            .unwrap()
            .iter()
            .map(|e| json!([e["id"], e["points"]]))
            .collect()
    };
    assert_eq!(points(&after), points(&before));
}

#[test]
fn a_spline_runs_through_the_picked_points_and_closes_on_request() {
    // Through a snapped corner and two clicked points.
    let open = applied(
        PLATE,
        "sketch.spline",
        json!({ "sketch": "s1", "type": "through_points", "points": [
            { "x": 0, "y": 20, "of": "l3.end" }, { "x": 10, "y": 30 }, { "x": 30, "y": 25 }
        ] }),
    );
    let new = added(PLATE, &open);
    assert_eq!(new.len(), 1, "{new:?}");
    assert!(new[0].contains("sp1 = spline("), "{new:?}");
    assert!(
        new[0].contains("l3.end") && new[0].contains("30 mm"),
        "{new:?}"
    );
    // Canvas picks of sketch points, closed.
    let closed = applied(
        PLATE,
        "sketch.spline",
        json!({ "sketch": "s1", "points": ["sketch.s1.l1.start", "sketch.s1.l2.start", "sketch.s1.l3.start"], "closed": true }),
    );
    let new = added(PLATE, &closed);
    assert!(
        new.iter()
            .any(|l| l.contains("spline(") && l.contains("closed")),
        "{new:?}"
    );
    // One point, or an equation curve the sketch model lacks, says why.
    let short = run(
        PLATE,
        "sketch.spline",
        json!({ "sketch": "s1", "points": [{ "x": 1, "y": 1 }] }),
    );
    assert_eq!(short["ok"], false, "{short}");
    let control = run(
        PLATE,
        "sketch.spline",
        json!({ "sketch": "s1", "type": "equation", "x": "t", "y": "sin(t)" }),
    );
    assert!(
        control["message"]
            .as_str()
            .unwrap()
            .contains("equation curves"),
        "{control}"
    );
}

#[test]
fn delete_on_a_picked_line_keeps_the_points_other_lines_took_from_it() {
    let text = applied(
        PLATE,
        "sketch.line",
        json!({ "sketch": "s1", "start": { "x": 40, "y": 20, "of": "l2.end" }, "end": { "x": 60, "y": 20 } }),
    );
    let request = json!({ "command": "part.delete", "selection": ["sketch.s1.l2"] }).to_string();
    let out: Value = serde_json::from_str(&crate::edit::edit_json(
        "/p/plate.part",
        &text,
        &Default::default(),
        &request,
    ))
    .unwrap();
    assert_eq!(out["ok"], true, "{out}");
    let after = out["files"][0]["text"].as_str().unwrap();
    assert!(!after.contains("l2 = line("), "{after}");
    assert!(!after.contains("l2.end"), "{after}");
    assert!(
        after.contains("l5 = line(start = [40 mm, 20 mm]")
            || after.contains("= line(start = [40 mm, 20 mm], end = [60 mm"),
        "{after}"
    );
}

/// The polygon and text forms take their centre or anchor as a picked sketch point (the Outline
/// or the view), as the clicked tools do.
#[test]
fn a_polygon_centres_on_a_picked_sketch_point() {
    let text = applied(
        PLATE,
        "sketch.polygon",
        json!({ "sketch": "s1", "sides": 6, "radius": 5, "center": ["sketch.s1.l2.end"] }),
    );
    assert!(added(PLATE, &text).len() >= 6, "{text}");
    let text = applied(
        PLATE,
        "sketch.text",
        json!({ "sketch": "s1", "text": "AB", "height": 5, "at": ["sketch.s1.l1.start"] }),
    );
    assert!(text.contains("text(text = \"AB\", at = l1.start"), "{text}");
}

/// Construction runs at once on what is selected: the editor's selection reaches the tool.
#[test]
fn construction_toggles_the_selected_curve() {
    let request = json!({ "command": "sketch.construction", "values": { "sketch": "s1" }, "selection": ["sketch.s1.l1"] }).to_string();
    let out: Value = serde_json::from_str(&crate::edit::edit_json(
        "/p/plate.part",
        PLATE,
        &Default::default(),
        &request,
    ))
    .unwrap();
    assert_eq!(out["ok"], true, "{out}");
    assert!(
        out["files"][0]["text"]
            .as_str()
            .unwrap()
            .contains("end = [40 mm, 0 mm], construction = true)"),
        "{out}"
    );
}

/// A point field takes a point of the model as well as a sketch point: the origin from the
/// Outline, a click on the sketch plane (`point(x mm, y mm, z mm)`) or a vertex. Each lands
/// where it sits seen straight onto the sketch plane; a tool that keeps the point shares the
/// sketch's origin point.
#[test]
fn a_point_field_takes_the_origin_a_clicked_point_or_a_vertex() {
    let text = applied(
        PLATE,
        "sketch.polygon",
        json!({ "sketch": "s1", "sides": 4, "radius": 5, "center": ["origin:point"] }),
    );
    assert!(
        text.contains("[5 mm, 0 mm]") && text.contains("[0 mm, 5 mm]"),
        "{text}"
    );
    let text = applied(
        PLATE,
        "sketch.circle",
        json!({ "sketch": "s1", "type": "center", "center": ["point(10 mm, 5 mm, 0 mm)"], "radius": 3 }),
    );
    assert!(
        added(PLATE, &text)
            .iter()
            .any(|l| l.contains("circle(center = [10 mm, 5 mm], radius = 3 mm)")),
        "{text}"
    );
    let text = applied(
        PLATE,
        "sketch.text",
        json!({ "sketch": "s1", "text": "AB", "height": 5, "at": ["origin:point"] }),
    );
    // The origin is the sketch's fixed origin point, which the text shares.
    assert!(
        text.contains("text(text = \"AB\", at = p1.at") && text.contains("fix(p1.at)"),
        "{text}"
    );
    // On Front (x along the model's z, y along its x), a clicked point reads in the sketch's axes.
    let front = applied(PLATE, "part.sketch", json!({ "plane": "origin:front" }));
    let text = applied(
        &front,
        "sketch.point",
        json!({ "sketch": "sketch1", "at": ["point(3 mm, 0 mm, 7 mm)"] }),
    );
    assert!(
        added(&front, &text)
            .iter()
            .any(|l| l.contains("point(at = [7 mm, 3 mm])")),
        "{text}"
    );
    // A vertex of the plate's body, on a sketch on the top plane.
    let compiled = compile_part("/p/plate.part", PLATE).unwrap();
    let display = serde_json::to_value(&compiled.display).unwrap();
    let vertex = display["bodies"][0]["vertices"]
        .as_array()
        .unwrap()
        .iter()
        .find(|v| v["reference"].is_string() && v["point"][2].as_f64().unwrap() > 0.004)
        .unwrap_or_else(|| panic!("no top vertex: {display}"))
        .clone();
    let [x, y] = [0, 1].map(|i| (vertex["point"][i].as_f64().unwrap() * 1000.0).round());
    let text = applied(
        PLATE,
        "sketch.point",
        json!({ "sketch": "s1", "at": [vertex["reference"].as_str().unwrap()] }),
    );
    assert!(
        added(PLATE, &text)
            .iter()
            .any(|l| l.contains(&format!("point(at = [{x} mm, {y} mm])"))),
        "{text}"
    );
}

/// A pick that names no point is refused as before, with the field's prompt.
#[test]
fn a_point_field_refuses_a_pick_that_names_no_point() {
    let out = run(
        PLATE,
        "sketch.polygon",
        json!({ "sketch": "s1", "sides": 4, "radius": 5, "center": ["origin:top"] }),
    );
    assert_eq!(out["ok"], false, "{out}");
}
