//! A corner arc written with its `start` and `end` swapped sweeps the long way round: the sketch
//! still closes and regenerates, but the profile doubles back at each end of the arc and grows a
//! lobe. The check warns on that arc and says which way to write it; it leaves alone the major
//! arcs a profile means (a round end the chain runs into smoothly, a keyhole, a circle).

mod common;
use common::*;
use runmat_cad::diagnostics::{DiagCode, Severity};
use runmat_cad::regen::RegenResult;

fn regen(sketch: &str) -> RegenResult {
    let text = format!(
        "part p {{\n    sketch s on origin.xy {{\n{sketch}    }}\n    feature plate = extrude(profile = sketch.s, distance = 2 mm)\n}}\n"
    );
    let parsed = runmat_cad::syntax::parse_part("p.part", &text);
    assert!(parsed.is_valid(), "{text}\n{:#?}", parsed.diagnostics);
    Env::new().regen(&parsed.document.unwrap())
}

fn reversed(r: &RegenResult) -> Vec<String> {
    r.diagnostics
        .diagnostics
        .iter()
        .filter(|d| d.code == DiagCode::SketchReversedArc)
        .inspect(|d| assert_eq!(d.severity, Severity::Warning))
        .map(|d| d.message.clone())
        .collect()
}

/// A 20 × 10 mm plate with its bottom-left corner rounded (radius 2 mm) by `corner`.
fn plate(corner: &str) -> String {
    format!(
        "        bottom = line(start = [2 mm, 0 mm], end = [20 mm, 0 mm])
        right = line(start = [20 mm, 0 mm], end = [20 mm, 10 mm])
        top = line(start = [20 mm, 10 mm], end = [0 mm, 10 mm])
        left = line(start = [0 mm, 10 mm], end = [0 mm, 2 mm])
        {corner}
"
    )
}

#[test]
fn a_corner_arc_entered_against_the_perimeter_warns_and_names_the_fix() {
    // Counter-clockwise from the bottom line's end to the left line's: 270°.
    let r = regen(&plate(
        "corner = arc(center = [2 mm, 2 mm], start = [2 mm, 0 mm], end = [0 mm, 2 mm])",
    ));
    assert_eq!(
        reversed(&r),
        ["arc `corner` sweeps 270° and turns back on `bottom` and `left`, which meet it tangent: its ends look swapped for this corner; swap its `start` and `end` to sweep 90°"]
    );
}

#[test]
fn a_corner_arc_in_perimeter_order_does_not_warn() {
    let r = regen(&plate(
        "corner = arc(center = [2 mm, 2 mm], start = [0 mm, 2 mm], end = [2 mm, 0 mm])",
    ));
    assert!(reversed(&r).is_empty(), "{:#?}", r.diagnostics.diagnostics);
}

#[test]
fn a_round_end_the_chain_runs_into_smoothly_does_not_warn() {
    // A teardrop: a 5 mm circle's arc from (-3, 4) the long way round to (3, 4), closed by the
    // two lines tangent to it there, which meet above at (0, 6.25).
    let r = regen(
        "        round = arc(center = [0 mm, 0 mm], start = [-3 mm, 4 mm], end = [3 mm, 4 mm])
        right = line(start = [3 mm, 4 mm], end = [0 mm, 6.25 mm])
        left = line(start = [0 mm, 6.25 mm], end = [-3 mm, 4 mm])
",
    );
    assert!(reversed(&r).is_empty(), "{:#?}", r.diagnostics.diagnostics);
}

#[test]
fn a_major_arc_its_neighbors_meet_at_an_angle_does_not_warn() {
    // A three-quarter disc: a 270° arc closed by two radii.
    let r = regen(
        "        round = arc(center = [0 mm, 0 mm], start = [5 mm, 0 mm], end = [0 mm, -5 mm])
        down = line(start = [0 mm, -5 mm], end = [0 mm, 0 mm])
        out = line(start = [0 mm, 0 mm], end = [5 mm, 0 mm])
",
    );
    assert!(reversed(&r).is_empty(), "{:#?}", r.diagnostics.diagnostics);
}
