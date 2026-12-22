//! Corner arcs entered against the profile's direction.
//!
//! An arc runs counter-clockwise from its `start` to its `end`. A rounded corner between two
//! lines is a quarter arc; written with its ends swapped it becomes the three-quarter arc on the
//! other side of the same center. The sketch still closes, and both lines still meet it
//! tangent, but the profile doubles back at each end of the arc and the region grows a lobe.
//!
//! [`reversed_corner_arcs`] finds such arcs: an arc that sweeps more than 180° and, at both of
//! its ends, meets exactly one profile curve that is tangent to it there and leaves the joint
//! along the arc's own direction (the profile turns back by 180°). A full circle has no ends, and
//! a major arc that the chain runs into smoothly (a teardrop, a keyhole) is left alone.

use super::*;
use crate::ids::SketchEntityId;

/// A curve's end at a joint: the point and the unit direction the curve leaves the joint in.
struct End {
    curve: SketchEntityId,
    at: [f64; 2],
    away: [f64; 2],
}

/// An arc whose ends double back on tangent neighbors.
pub(super) struct ReversedArc {
    pub arc: SketchEntityId,
    /// Its sweep, degrees.
    pub sweep: f64,
    /// The curves it meets at its start and at its end.
    pub neighbors: [SketchEntityId; 2],
}

fn unit(v: [f64; 2]) -> Option<[f64; 2]> {
    let n = v[0].hypot(v[1]);
    (n > 0.0).then(|| [v[0] / n, v[1] / n])
}

/// The counter-clockwise tangent of the circle about `c` at `p`.
fn ccw_tangent(c: [f64; 2], p: [f64; 2]) -> Option<[f64; 2]> {
    unit([-(p[1] - c[1]), p[0] - c[0]])
}

/// Each profile line's and arc's two ends; other curves are left out.
fn ends(sketch: &Sketch, solved: &SolvedSketch) -> Vec<End> {
    let mut out = Vec::new();
    for e in sketch.entities.iter().filter(|e| !e.construction) {
        let id = &e.id;
        let (Some(s), Some(t)) = (
            solved.point(id, PointRole::Start),
            solved.point(id, PointRole::End),
        ) else {
            continue;
        };
        let (away_s, away_t) = match &e.geometry {
            SketchGeometry::Line { .. } => (
                unit([t[0] - s[0], t[1] - s[1]]),
                unit([s[0] - t[0], s[1] - t[1]]),
            ),
            SketchGeometry::Arc { .. } => {
                let Some(c) = solved.point(id, PointRole::Center) else {
                    continue;
                };
                (
                    ccw_tangent(c, s),
                    ccw_tangent(c, t).map(|d| [-d[0], -d[1]]),
                )
            }
            _ => continue,
        };
        for (at, away) in [(s, away_s), (t, away_t)] {
            if let Some(away) = away {
                out.push(End {
                    curve: id.clone(),
                    at,
                    away,
                });
            }
        }
    }
    out
}

/// The sketch's arcs that sweep more than 180° and double back on a tangent neighbor at both
/// ends, in sketch order.
pub(super) fn reversed_corner_arcs(sketch: &Sketch, solved: &SolvedSketch) -> Vec<ReversedArc> {
    let ends = ends(sketch, solved);
    let mut out = Vec::new();
    for e in sketch.entities.iter().filter(|e| !e.construction) {
        if !matches!(e.geometry, SketchGeometry::Arc { .. }) {
            continue;
        }
        let id = &e.id;
        let (Some(c), Some(s), Some(t)) = (
            solved.point(id, PointRole::Center),
            solved.point(id, PointRole::Start),
            solved.point(id, PointRole::End),
        ) else {
            continue;
        };
        let radius = (s[0] - c[0]).hypot(s[1] - c[1]);
        if radius <= 0.0 {
            continue;
        }
        let a0 = (s[1] - c[1]).atan2(s[0] - c[0]);
        let a1 = (t[1] - c[1]).atan2(t[0] - c[0]);
        let sweep = (a1 - a0).rem_euclid(std::f64::consts::TAU).to_degrees();
        // A closed arc (start on end) is a full circle's worth: no corner.
        if sweep <= 180.0 + 1e-6 || sweep >= 360.0 - 1e-6 {
            continue;
        }
        let tol = 1e-6 * radius.max(1e-3);
        // At each end: the one other curve there, which must leave the joint along the arc's
        // own direction (a cusp: tangent, but turned back).
        let mut neighbors = Vec::new();
        for (at, own) in [
            (s, ccw_tangent(c, s)),
            (t, ccw_tangent(c, t).map(|d| [-d[0], -d[1]])),
        ] {
            let Some(own) = own else { break };
            let here: Vec<&End> = ends
                .iter()
                .filter(|x| &x.curve != id)
                .filter(|x| (x.at[0] - at[0]).hypot(x.at[1] - at[1]) <= tol)
                .collect();
            let [other] = here.as_slice() else { break };
            let cross = own[0] * other.away[1] - own[1] * other.away[0];
            let dot = own[0] * other.away[0] + own[1] * other.away[1];
            if cross.abs() > 1e-6 || dot <= 0.0 {
                break;
            }
            neighbors.push(other.curve.clone());
        }
        if let [a, b] = neighbors.as_slice() {
            out.push(ReversedArc {
                arc: id.clone(),
                sweep,
                neighbors: [a.clone(), b.clone()],
            });
        }
    }
    out
}

/// The warning's text for `r`: what the arc does and the endpoint order that fixes it.
pub(super) fn reversed_arc_message(r: &ReversedArc) -> String {
    format!(
        "arc `{}` sweeps {:.0}° and turns back on `{}` and `{}`, which meet it tangent: its ends look swapped for this corner; swap its `start` and `end` to sweep {:.0}°",
        r.arc,
        r.sweep,
        r.neighbors[0],
        r.neighbors[1],
        360.0 - r.sweep
    )
}
