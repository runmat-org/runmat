//! `sketch.ellipse` through the dispatcher: an ellipse or a partial ellipse with its semi-axes
//! dimensioned, parabolas and conics as conic splines, and control-point and style splines.

use super::tests::{added, applied, run, PLATE};
use crate::runtime::regenerate_part;
use serde_json::json;

#[test]
fn an_ellipse_lands_with_both_semi_axes_dimensioned_and_draws() {
    let text = applied(
        PLATE,
        "sketch.ellipse",
        json!({ "sketch": "s1", "type": "full", "center": { "x": 20, "y": 10 }, "major": 12, "minor": 5, "angle": 15 }),
    );
    assert_eq!(
        added(PLATE, &text),
        vec![
            "        e1 = ellipse(center = [20 mm, 10 mm], major = 12 mm, minor = 5 mm, angle = 15 deg)",
            "        constrain major_radius(e1) = 12 mm",
            "        constrain minor_radius(e1) = 5 mm",
        ]
    );
    let part = regenerate_part("/p/plate.part", &text).unwrap_or_else(|d| panic!("{d:?}"));
    let sketch = part.display.sketches.iter().find(|s| s.id == "s1").unwrap();
    let e = sketch.entities.iter().find(|e| e.id == "e1").unwrap();
    assert_eq!(e.kind, "ellipse");
    let [a, b, turn] = e.ellipse.expect("an ellipse's axes");
    assert!(
        (a - 0.012).abs() < 1e-6
            && (b - 0.005).abs() < 1e-6
            && (turn.to_degrees() - 15.0).abs() < 1e-3
    );
    // The curve is sampled all the way round, from the end of the major axis back to it.
    assert!(e.samples.len() > 32);
    assert_eq!(e.samples.first(), e.samples.last());
    // The dimension tool on an ellipse dimensions its major axis, or its minor on request.
    let dims = applied(
        &text,
        "sketch.dimension",
        json!({ "sketch": "s1", "entities": ["sketch.s1.e1"], "value": 4, "axis": "minor" }),
    );
    assert_eq!(
        added(&text, &dims),
        vec!["        constrain minor_radius(e1) = 4 mm"]
    );
}

#[test]
fn a_partial_ellipse_puts_its_ends_on_the_ellipse() {
    let text = applied(
        PLATE,
        "sketch.ellipse",
        json!({ "sketch": "s1", "type": "partial", "center": { "x": 20, "y": 10 }, "major": 10, "minor": 4,
                "start": { "x": 40, "y": 10 }, "end": { "x": 20, "y": 30 } }),
    );
    let new = added(PLATE, &text);
    assert_eq!(
        new[0],
        "        e1 = ellipse(center = [20 mm, 10 mm], major = 10 mm, minor = 4 mm, start = [30 mm, 10 mm], end = [20 mm, 14 mm])",
        "{new:?}"
    );
}

#[test]
fn parabolas_and_conics_land_as_conic_splines_with_their_vertex_at_the_centre() {
    let text = applied(
        PLATE,
        "sketch.ellipse",
        json!({ "sketch": "s1", "type": "parabola", "center": { "x": 20, "y": 10 }, "major": 8, "minor": 6 }),
    );
    assert_eq!(
        added(PLATE, &text),
        vec!["        cn1 = spline(points = [[28 mm, 4 mm], [12 mm, 10 mm], [28 mm, 16 mm]], rho = 0.5)"]
    );
    let part = regenerate_part("/p/plate.part", &text).unwrap_or_else(|d| panic!("{d:?}"));
    let sketch = part.display.sketches.iter().find(|s| s.id == "s1").unwrap();
    let e = sketch.entities.iter().find(|e| e.id == "cn1").unwrap();
    assert_eq!(e.kind, "spline");
    // The middle sample is the vertex: the centre.
    let mid = e.samples[e.samples.len() / 2];
    assert!(
        (mid[0] - 0.020).abs() < 1e-6 && (mid[1] - 0.010).abs() < 1e-6,
        "{mid:?}"
    );
    let conic = applied(
        PLATE,
        "sketch.ellipse",
        json!({ "sketch": "s1", "type": "conic", "center": { "x": 0, "y": 0 }, "major": 4, "minor": 2, "rho": 0.25, "angle": 90 }),
    );
    assert_eq!(
        added(PLATE, &conic),
        vec!["        cn1 = spline(points = [[2 mm, 4 mm], [0 mm, -12 mm], [-2 mm, 4 mm]], rho = 0.25)"]
    );
    let out = run(
        PLATE,
        "sketch.ellipse",
        json!({ "sketch": "s1", "type": "conic", "center": { "x": 0, "y": 0 }, "major": 3, "minor": 2, "rho": 1 }),
    );
    assert_eq!(out["ok"], false, "{out}");
}

#[test]
fn control_point_and_style_splines_land_with_their_degree() {
    let pts = json!([{ "x": 0, "y": 0 }, { "x": 10, "y": 20 }, { "x": 30, "y": 20 }, { "x": 40, "y": 0 }]);
    let text = applied(
        PLATE,
        "sketch.spline",
        json!({ "sketch": "s1", "type": "control_points", "points": pts, "degree": 2 }),
    );
    assert_eq!(
        added(PLATE, &text),
        vec!["        sp1 = spline(points = [[0 mm, 0 mm], [10 mm, 20 mm], [30 mm, 20 mm], [40 mm, 0 mm]], degree = 2)"]
    );
    regenerate_part("/p/plate.part", &text).unwrap_or_else(|d| panic!("{d:?}"));
    let style = applied(
        PLATE,
        "sketch.spline",
        json!({ "sketch": "s1", "type": "style", "points": pts }),
    );
    assert!(added(PLATE, &style)[0].ends_with("degree = 3)"));
    let part = regenerate_part("/p/plate.part", &style).unwrap_or_else(|d| panic!("{d:?}"));
    let sketch = part.display.sketches.iter().find(|s| s.id == "s1").unwrap();
    let e = sketch.entities.iter().find(|e| e.id == "sp1").unwrap();
    // One Bezier span: its middle is (P0 + 3 P1 + 3 P2 + P3) / 8 = (20, 15) mm.
    let mid = e.samples[e.samples.len() / 2];
    assert!(
        (mid[0] - 0.020).abs() < 1e-6 && (mid[1] - 0.015).abs() < 1e-6,
        "{mid:?}"
    );
    let closed = applied(
        PLATE,
        "sketch.spline",
        json!({ "sketch": "s1", "type": "control_points", "points": pts, "closed": true }),
    );
    assert!(added(PLATE, &closed)[0].ends_with("closed = true, degree = 3)"));
    regenerate_part("/p/plate.part", &closed).unwrap_or_else(|d| panic!("{d:?}"));
}

#[test]
fn an_ellipse_needs_both_radii() {
    let out = run(
        PLATE,
        "sketch.ellipse",
        json!({ "sketch": "s1", "center": { "x": 0, "y": 0 }, "major": 3 }),
    );
    assert!(
        out["message"].as_str().unwrap().contains("minor radius"),
        "{out}"
    );
}
