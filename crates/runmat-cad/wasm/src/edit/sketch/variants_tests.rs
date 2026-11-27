//! The drawing tools' other forms and the relations snaps record (`variants`, `snaps`).

use super::tests::{added, applied, run, PLATE};
use serde_json::json;

fn draw(command: &str, values: serde_json::Value) -> Vec<String> {
    let mut v = values;
    v["sketch"] = json!("s1");
    added(PLATE, &applied(PLATE, command, v))
}

#[test]
fn a_three_point_circle_passes_through_its_points() {
    let lines = draw(
        "sketch.circle",
        json!({ "type": "three_point", "points": [{ "x": 10, "y": 0 }, { "x": 0, "y": 10 }, { "x": -10, "y": 0 }] }),
    );
    assert_eq!(
        lines,
        vec!["        c1 = circle(center = [0 mm, 0 mm], radius = 10 mm)"],
        "{lines:?}"
    );
    // A point it snapped to lies on it.
    let lines = draw(
        "sketch.circle",
        json!({ "type": "three_point", "points": ["sketch.s1.l1.start", { "x": 40, "y": 20 }, { "x": 40, "y": 0 }] }),
    );
    assert!(
        lines.iter().any(|l| l.contains("coincident(l1.start, c1)")),
        "{lines:?}"
    );
    let out = run(
        PLATE,
        "sketch.circle",
        json!({ "sketch": "s1", "type": "three_point", "points": [{ "x": 0, "y": 0 }, { "x": 1, "y": 0 }, { "x": 2, "y": 0 }] }),
    );
    assert_eq!(out["ok"], false, "{out}");
}

#[test]
fn a_three_point_arc_runs_through_its_middle_point() {
    // Through the top: counter-clockwise from (10, 0) to (-10, 0).
    let up = draw(
        "sketch.arc",
        json!({ "type": "three_point", "start": { "x": 10, "y": 0 }, "end": { "x": -10, "y": 0 }, "through": { "x": 0, "y": 10 } }),
    );
    assert_eq!(
        up,
        vec![
            "        a1 = arc(center = [0 mm, 0 mm], start = [10 mm, 0 mm], end = [-10 mm, 0 mm])"
        ]
    );
    // Through the bottom: the ends swap so the arc still runs counter-clockwise.
    let down = draw(
        "sketch.arc",
        json!({ "type": "three_point", "start": { "x": 10, "y": 0 }, "end": { "x": -10, "y": 0 }, "through": { "x": 0, "y": -10 } }),
    );
    assert_eq!(
        down,
        vec![
            "        a1 = arc(center = [0 mm, 0 mm], start = [-10 mm, 0 mm], end = [10 mm, 0 mm])"
        ]
    );
}

#[test]
fn a_tangent_arc_leaves_a_line_end_tangent() {
    // l1 runs along +x to (40, 0); an arc to (40, 20) turns left about (40, 10).
    let lines = draw(
        "sketch.arc",
        json!({ "type": "tangent", "start": { "x": 40, "y": 0, "of": "l1.end" }, "end": { "x": 50, "y": 10 } }),
    );
    assert!(
        lines
            .iter()
            .any(|l| l.contains("a1 = arc(center = [40 mm, 10 mm], start = l1.end")),
        "{lines:?}"
    );
    assert!(
        lines.iter().any(|l| l.contains("tangent(l1, a1)")),
        "{lines:?}"
    );
    let out = run(
        PLATE,
        "sketch.arc",
        json!({ "sketch": "s1", "type": "tangent", "start": { "x": 5, "y": 5 }, "end": { "x": 9, "y": 9 } }),
    );
    assert_eq!(out["ok"], false, "a tangent arc needs a curve end: {out}");
}

#[test]
fn three_point_rectangles_and_parallelograms_take_their_third_point() {
    let rect = draw(
        "sketch.rectangle",
        json!({ "type": "three_point", "first": { "x": 0, "y": 0 }, "second": { "x": 30, "y": 30 }, "third": { "x": 20, "y": 40 } }),
    );
    assert_eq!(
        rect.iter().filter(|l| l.contains("= line(")).count(),
        4,
        "{rect:?}"
    );
    assert!(
        rect.iter().any(|l| l.contains("perpendicular(l5, l6)")),
        "{rect:?}"
    );
    let para = draw(
        "sketch.rectangle",
        json!({ "type": "parallelogram", "first": { "x": 0, "y": 0 }, "second": { "x": 30, "y": 0 }, "third": { "x": 40, "y": 10 } }),
    );
    assert!(
        para.iter().any(|l| l.contains("end = [10 mm, 10 mm]")),
        "the fourth corner: {para:?}"
    );
    assert!(
        !para.iter().any(|l| l.contains("perpendicular")),
        "{para:?}"
    );
}

#[test]
fn a_centre_point_slot_reaches_both_ways_from_its_centre() {
    let lines = draw(
        "sketch.slot",
        json!({ "type": "center", "start": { "x": 20, "y": 10 }, "end": { "x": 30, "y": 10 }, "width": 4 }),
    );
    assert!(
        lines
            .iter()
            .any(|l| l.contains("start = [10 mm, 8 mm], end = [30 mm, 8 mm]")),
        "{lines:?}"
    );
}

#[test]
fn an_origin_snap_shares_one_fixed_origin_point() {
    let once = applied(
        PLATE,
        "sketch.line",
        json!({ "sketch": "s1", "start": { "x": 0, "y": 0, "origin": true }, "end": { "x": 10, "y": 30 } }),
    );
    let lines = added(PLATE, &once);
    assert!(
        lines
            .iter()
            .any(|l| l.contains("p1 = point(at = [0 mm, 0 mm]")),
        "{lines:?}"
    );
    assert!(lines.iter().any(|l| l.contains("fix(p1.at)")), "{lines:?}");
    assert!(
        lines.iter().any(|l| l.contains("l5 = line(start = p1.at")),
        "{lines:?}"
    );
    // A second snap and a relation on the origin reuse the point.
    let twice = applied(
        &once,
        "sketch.constraint",
        json!({ "sketch": "s1", "relation": "coincident", "entities": ["origin:point", "sketch.s1.l4.end"] }),
    );
    let more = added(&once, &twice);
    assert!(
        more.iter().any(|l| l.contains("coincident(p1.at, l4.end)")),
        "{more:?}"
    );
    assert!(!more.iter().any(|l| l.contains("p2")), "{more:?}");
}

#[test]
fn snaps_record_on_curve_midpoint_and_line_relations() {
    let lines = draw(
        "sketch.line",
        json!({
            "start": { "x": 20, "y": 0, "mid": "l1" },
            "end": { "x": 40, "y": 10, "on": "l2" },
            "perpendicular": "l1"
        }),
    );
    assert!(
        lines.iter().any(|l| l.contains("midpoint(l5.start, l1)")),
        "{lines:?}"
    );
    assert!(
        lines.iter().any(|l| l.contains("coincident(l5.end, l2)")),
        "{lines:?}"
    );
    assert!(
        lines.iter().any(|l| l.contains("perpendicular(l5, l1)")),
        "{lines:?}"
    );
    let out = run(
        PLATE,
        "sketch.line",
        json!({ "sketch": "s1", "start": { "x": 0, "y": 5, "on": "zz" }, "end": { "x": 9, "y": 9 } }),
    );
    assert_eq!(out["ok"], false, "{out}");
}

#[test]
fn values_typed_while_drawing_become_dimensions() {
    let lines = draw(
        "sketch.line",
        json!({ "start": { "x": 0, "y": 30 }, "end": { "x": 25, "y": 30 }, "dimensions": { "length": 25 } }),
    );
    assert!(
        lines
            .iter()
            .any(|l| l.contains("length(l5)") && l.contains("25 mm")),
        "{lines:?}"
    );
    let circle = draw(
        "sketch.circle",
        json!({ "type": "center", "center": { "x": 10, "y": 10 }, "radius": 4, "dimensions": { "radius": 4 } }),
    );
    assert!(
        circle
            .iter()
            .any(|l| l.contains("radius(c1)") && l.contains("4 mm")),
        "{circle:?}"
    );
}

#[test]
fn an_arc_slot_is_four_tangent_arcs_about_its_centreline() {
    let lines = draw(
        "sketch.slot",
        json!({ "type": "arc", "center": { "x": 0, "y": 0 }, "start": { "x": 20, "y": 0 }, "end": { "x": 0, "y": 20 }, "width": 4 }),
    );
    assert_eq!(
        lines.iter().filter(|l| l.contains("= arc(")).count(),
        4,
        "{lines:?}"
    );
    assert!(
        lines.iter().any(|l| l.contains("start = [22 mm, 0 mm]")),
        "{lines:?}"
    );
    assert_eq!(
        lines.iter().filter(|l| l.contains("tangent(")).count(),
        4,
        "{lines:?}"
    );
    // Wider than its centreline's radius allows, it's refused with the reason.
    let out = run(
        PLATE,
        "sketch.slot",
        json!({ "sketch": "s1", "type": "arc", "center": { "x": 0, "y": 0 }, "start": { "x": 2, "y": 0 }, "end": { "x": 0, "y": 2 }, "width": 6 }),
    );
    assert_eq!(out["ok"], false, "{out}");
}
