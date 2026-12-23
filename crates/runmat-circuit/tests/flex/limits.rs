//! Holes near stiffeners and bends, and an edge that turns inside a bend: each limit just
//! inside, at and just outside.

use super::*;
use runmat_circuit::geom::poly::circle_ring;

/// A strip with two copper layers, one bend at x = 60 mm and `items` on it.
fn strip(items: &str, outline: &str) -> Board {
    let text = r#"layout strip {
        stackup flex {
            finish = ENIG
            flexible = true
            layer top = { kind = coverlay, thickness = 0.025 mm, material = polyimide }
            layer "top adhesive" = { kind = adhesive, thickness = 0.0195 mm, material = acrylic_adhesive }
            layer "F.Cu" = { kind = copper, thickness = 0.018 mm, weight = 0.5, foil = rolled_annealed, material = copper }
            layer base = { kind = core, thickness = 0.025 mm, material = polyimide }
            layer "B.Cu" = { kind = copper, thickness = 0.018 mm, weight = 0.5, foil = rolled_annealed, material = copper }
            layer "bottom adhesive" = { kind = adhesive, thickness = 0.0195 mm, material = acrylic_adhesive }
            layer bottom = { kind = coverlay, thickness = 0.025 mm, material = polyimide }
        }
        bend hinge = { from = [60, 0] mm, to = [60, 20] mm, radius = 2 mm, angle = 90 deg, duty = install }
        folding = { fixed = [1, 1] mm }
        flex_limits = { inside_radius = 0 mm }
        net GND
        outline = OUTLINE mm
        ITEMS
    }"#;
    board(text, &[("OUTLINE", outline), ("ITEMS", items)])
}

const PLAIN: &str = "[[0, 0], [120, 0], [120, 20], [0, 20]]";

/// A lead's land and 1 mm hole at `x`, 10 mm up.
fn lead(x: f64) -> String {
    format!(
        r#"package lead = {{ pads = [{{ number = "1", shape = circle, size = [2, 2] mm, at = [0, 0] mm, drill = 1 mm, layers = through }}] }}
        footprint J1 = {{ package = lead, at = [{x}, 10] mm, pads = {{ "1" = GND }} }}"#
    )
}

const PLATE: &str = "stiffener plate = { side = bottom, outline = [[20, 2], [40, 2], [40, 18], [20, 18]] mm, material = fr4, thickness = 0.2 mm, attach = { kind = bonded, material = acrylic_adhesive, thickness = 0.025 mm } }";

fn of(f: Vec<DrcFinding>, code: &str) -> Vec<DrcFinding> {
    f.into_iter().filter(|f| f.code == code).collect()
}

#[test]
fn a_stiffener_s_hole_clears_the_lead_s_hole() {
    let relieved = |r: f64| {
        let mut b = strip(&format!("{PLATE}\n{}", lead(30.0)), PLAIN);
        if r > 0.0 {
            b.flex.stiffeners[0].outline.holes =
                vec![circle_ring(Point::mm(30.0, 10.0), mm(r), 50)];
        }
        of(check(&mut b), "stiffener-hole")
    };
    // 0.5 mm of hole and 0.2 mm around it; the ring is a polygon within 50 nm of the circle.
    assert_clean(&relieved(0.7002));
    assert_clean(&relieved(0.7001));
    let f = assert_only(&relieved(0.6998), "stiffener-hole");
    assert_eq!(f.required, Some(200_000.0));
    assert!(
        (f.actual.unwrap() - 199_800.0).abs() < 100.0,
        "{:?}",
        f.actual
    );
    // No hole at all.
    assert_eq!(relieved(0.0).len(), 1);
}

#[test]
fn a_plated_hole_keeps_its_distance_from_a_stiffener_s_edge() {
    let via = |x: f64| {
        let v = format!("{PLATE}\nroute GND = {{ vias = [{{ at = [{x}, 10] mm, size = 0.6 mm, drill = 0.3 mm }}] }}");
        of(check(&mut strip(&v, PLAIN)), "stiffener-setback")
    };
    // 1.27 mm from the plate's edge at x = 40 to the hole's, on both sides of the edge.
    for (inside, at, outside) in [(41.421, 41.42, 41.419), (38.579, 38.58, 38.581)] {
        assert_clean(&via(inside));
        assert_clean(&via(at));
        let f = assert_only(&via(outside), "stiffener-setback");
        assert_eq!(
            (f.actual, f.required),
            (Some(1_269_000.0), Some(1_270_000.0))
        );
    }
}

/// Where the curve of the strip's bend ends, right of its line.
fn curve_end() -> f64 {
    let m = FlexModel::of(&strip("", PLAIN));
    60.0 + m.folds.strips[0].as_ref().unwrap().length * 0.5e-6
}

#[test]
fn a_lead_s_hole_stays_out_of_a_bend() {
    let hole = |x: f64| of(check(&mut strip(&lead(x), PLAIN)), "hole-in-bend");
    // The land is 1 mm in radius and stays 0.5 mm from the curve.
    let at = curve_end() + 1.5;
    assert_clean(&hole(at + 0.0001));
    assert_clean(&hole(at + 0.000_002));
    let f = assert_only(&hole(at - 0.001), "hole-in-bend");
    assert_eq!(f.required, Some(500_000.0));
    assert!(
        (f.actual.unwrap() - 499_000.0).abs() < 100.0,
        "{:?}",
        f.actual
    );
    assert_only(&hole(60.0), "hole-in-bend");
}

#[test]
fn the_board_s_edge_runs_straight_through_a_bend() {
    let step = |x: f64| {
        let outline = format!("[[0, 0], [120, 0], [120, 18], [{x}, 18], [{x}, 20], [0, 20]]");
        of(check(&mut strip("", &outline)), "outline-in-bend")
    };
    let end = curve_end();
    assert_clean(&step(end + 0.001));
    assert_clean(&step(end));
    let f = assert_only(&step(end - 0.001), "outline-in-bend");
    assert_eq!(f.severity, Severity::Warning);
    assert!(f.items.contains(&BItem::Flex(Subject::Bend(0))));
}
