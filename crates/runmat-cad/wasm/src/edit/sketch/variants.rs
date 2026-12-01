//! The drawing tools' other forms, each from the points its clicks (or its form's picks) give:
//! a circle through three points, an arc through three points or tangent to the end it starts
//! on, a rectangle from three points (a rotated rectangle) or a parallelogram, and a slot drawn
//! from its centre. Each is written with the sketch model's lines, circles and arcs, and the
//! relations that keep its shape (perpendicular and parallel sides, the tangent start).

use super::{constraint, mm, model, of, point, xy, EditFailure};
use runmat_cad::ids::SketchEntityId;
use runmat_cad::model::sketch::{
    PointExpr, PointRole, Sketch, SketchConstraint, SketchConstraintKind as K, SketchEntity,
    SketchGeometry as G, SketchTarget,
};
use serde_json::{Map, Value};

type Drawn = (Vec<SketchEntity>, Vec<SketchConstraint>);
type P = (f64, f64);

fn entity(id: &str, geometry: G) -> SketchEntity {
    SketchEntity {
        id: SketchEntityId::new(id),
        geometry,
        construction: false,
        projected: None,
    }
}

fn at(p: P) -> PointExpr {
    // `+ 0.0` writes a negative zero as 0.
    PointExpr::Coords {
        x: mm(p.0 + 0.0),
        y: mm(p.1 + 0.0),
    }
}

/// The centre of the circle through `a`, `b` and `c`, or None when they lie on one line.
pub(super) fn circumcentre(a: P, b: P, c: P) -> Option<P> {
    let d = 2.0 * (a.0 * (b.1 - c.1) + b.0 * (c.1 - a.1) + c.0 * (a.1 - b.1));
    let scale = (a.0.abs() + a.1.abs() + b.0.abs() + b.1.abs() + c.0.abs() + c.1.abs()).max(1.0);
    if d.abs() < 1e-9 * scale * scale {
        return None;
    }
    let (sa, sb, sc) = (
        a.0 * a.0 + a.1 * a.1,
        b.0 * b.0 + b.1 * b.1,
        c.0 * c.0 + c.1 * c.1,
    );
    Some((
        (sa * (b.1 - c.1) + sb * (c.1 - a.1) + sc * (a.1 - b.1)) / d,
        (sa * (c.0 - b.0) + sb * (a.0 - c.0) + sc * (b.0 - a.0)) / d,
    ))
}

/// The `points` field's three points: coordinates and, for a snapped one, the point it names.
fn three_points(values: &Map<String, Value>) -> Result<Vec<(P, Option<String>)>, EditFailure> {
    let items = match values.get("points") {
        Some(Value::Array(items)) => items.clone(),
        _ => Vec::new(),
    };
    let points: Vec<(P, Option<String>)> = items
        .iter()
        .filter_map(|v| {
            let x = super::num(&v["x"])?;
            let y = super::num(&v["y"])?;
            Some(((x, y), v["of"].as_str().map(str::to_owned)))
        })
        .collect();
    if points.len() != 3 || points.len() != items.len() {
        return Err(model("a 3-point circle takes three points on the sketch"));
    }
    Ok(points)
}

/// A point the user snapped to (`l1.end`) as a relation target.
fn snapped(of: &str) -> Option<SketchTarget> {
    let (entity, word) = of.rsplit_once('.')?;
    Some(SketchTarget::point(entity, super::role(word)?))
}

/// A circle through three points; each point that was an existing sketch point lies on it.
pub(super) fn circle_three_point(
    values: &Map<String, Value>,
    name: &mut dyn FnMut(&str) -> String,
) -> Result<Drawn, EditFailure> {
    let pts = three_points(values)?;
    let centre = circumcentre(pts[0].0, pts[1].0, pts[2].0).ok_or_else(|| {
        model("the three points lie on one line; a circle can't pass through them")
    })?;
    let r = ((pts[0].0 .0 - centre.0).powi(2) + (pts[0].0 .1 - centre.1).powi(2)).sqrt();
    let id = name("c");
    let relations = pts
        .iter()
        .filter_map(|(_, of)| of.as_deref().and_then(snapped))
        .map(|p| {
            constraint(K::Coincident {
                a: p,
                b: SketchTarget::entity(&id),
            })
        })
        .collect();
    Ok((
        vec![entity(
            &id,
            G::Circle {
                center: at(centre),
                radius: mm(r),
            },
        )],
        relations,
    ))
}

/// Whether going counter-clockwise from `s` to `e` about `c` passes `m`.
fn ccw_passes(c: P, s: P, e: P, m: P) -> bool {
    let ang = |p: P| (p.1 - c.1).atan2(p.0 - c.0);
    let tau = std::f64::consts::TAU;
    let sweep = |p: P| (ang(p) - ang(s)).rem_euclid(tau);
    sweep(m) < sweep(e)
}

/// An arc from `start` to `end` through `through` (the model's arcs run counter-clockwise, so the
/// two ends swap when the point lies the other way round).
pub(super) fn arc_three_point(
    values: &Map<String, Value>,
    name: &mut dyn FnMut(&str) -> String,
) -> Result<Drawn, EditFailure> {
    let (Some(s), Some(e), Some(m)) = (
        xy(values, "start"),
        xy(values, "end"),
        xy(values, "through"),
    ) else {
        return Err(model("pick the arc's start, its end and a point on it"));
    };
    let c = circumcentre(s, e, m)
        .ok_or_else(|| model("the three points lie on one line; an arc can't pass through them"))?;
    let (start, end) = (point(values, "start")?, point(values, "end")?);
    let (start, end) = if ccw_passes(c, s, e, m) {
        (start, end)
    } else {
        (end, start)
    };
    Ok((
        vec![entity(
            &name("a"),
            G::Arc {
                center: at(c),
                start,
                end,
            },
        )],
        Vec::new(),
    ))
}

/// The direction a curve leaves its end `role` (pointing away from the curve), from its
/// geometry: a line runs on past its end; an arc goes on along its tangent.
fn leaving(sketch: &Sketch, entity: &str, role: PointRole) -> Option<(f64, f64)> {
    let e = sketch.entities.iter().find(|e| e.id.0 == entity)?;
    let pos = |p: &PointExpr| super::modify::position(sketch, p, 0);
    let unit = |d: (f64, f64)| {
        let l = (d.0 * d.0 + d.1 * d.1).sqrt();
        (l > 1e-12).then(|| (d.0 / l, d.1 / l))
    };
    match (&e.geometry, role) {
        (G::Line { start, end }, PointRole::End) => {
            let (a, b) = (pos(start)?, pos(end)?);
            unit((b.0 - a.0, b.1 - a.1))
        }
        (G::Line { start, end }, PointRole::Start) => {
            let (a, b) = (pos(start)?, pos(end)?);
            unit((a.0 - b.0, a.1 - b.1))
        }
        // Counter-clockwise arcs: at the end the curve heads on counter-clockwise; at the start
        // it came from the clockwise side.
        (G::Arc { center, start, end }, r) => {
            let c = pos(center)?;
            let p = pos(if r == PointRole::Start { start } else { end })?;
            let (rx, ry) = (p.0 - c.0, p.1 - c.1);
            unit(if r == PointRole::End {
                (-ry, rx)
            } else {
                (ry, -rx)
            })
        }
        _ => None,
    }
}

/// An arc tangent to the line or arc its start sits on, ending at `end`, and the Tangent relation
/// that keeps it so.
pub(super) fn arc_tangent(
    values: &Map<String, Value>,
    sketch: &Sketch,
    name: &mut dyn FnMut(&str) -> String,
) -> Result<Drawn, EditFailure> {
    let refuse = || model("start a tangent arc on the end of a line or an arc");
    let of_start = values
        .get("start")
        .and_then(|v| v["of"].as_str())
        .ok_or_else(refuse)?
        .to_owned();
    let (source, word) = of_start.rsplit_once('.').ok_or_else(refuse)?;
    let role = super::role(word).ok_or_else(refuse)?;
    let t = leaving(sketch, source, role).ok_or_else(refuse)?;
    let (Some(s), Some(e)) = (xy(values, "start"), xy(values, "end")) else {
        return Err(model("pick where the tangent arc ends"));
    };
    // The centre lies on the normal at the start, as far from the start as from the end.
    let n = (-t.1, t.0);
    let (dx, dy) = (e.0 - s.0, e.1 - s.1);
    let denom = 2.0 * (dx * n.0 + dy * n.1);
    if denom.abs() < 1e-9 {
        return Err(model(
            "the end lies straight on from the start; a tangent arc can't reach it",
        ));
    }
    let k = (dx * dx + dy * dy) / denom;
    let c = (s.0 + n.0 * k, s.1 + n.1 * k);
    let (start, end) = (point(values, "start")?, point(values, "end")?);
    // Turning left (k > 0) the arc runs counter-clockwise from the start; turning right it runs
    // counter-clockwise from the end.
    let (a_start, a_end) = if k > 0.0 { (start, end) } else { (end, start) };
    let id = name("a");
    Ok((
        vec![entity(
            &id,
            G::Arc {
                center: at(c),
                start: a_start,
                end: a_end,
            },
        )],
        vec![constraint(K::Tangent {
            a: SketchTarget::entity(source),
            b: SketchTarget::entity(&id),
        })],
    ))
}

/// Four lines through `corners` in order, each corner shared, and the relations that keep the
/// shape: opposite sides parallel, and for a rectangle the first corner square.
fn quad(corners: [P; 4], square: bool, name: &mut dyn FnMut(&str) -> String) -> Drawn {
    let ids: Vec<String> = (0..4).map(|_| name("l")).collect();
    let lines = (0..4)
        .map(|k| {
            let start = if k == 0 {
                at(corners[0])
            } else {
                of(&ids[k - 1], PointRole::End)
            };
            let end = if k == 3 {
                of(&ids[0], PointRole::Start)
            } else {
                at(corners[k + 1])
            };
            entity(&ids[k], G::Line { start, end })
        })
        .collect();
    let t = |i: usize| SketchTarget::entity(&ids[i]);
    let mut relations = vec![
        constraint(K::Parallel { a: t(0), b: t(2) }),
        constraint(K::Parallel { a: t(1), b: t(3) }),
    ];
    if square {
        relations.push(constraint(K::Perpendicular { a: t(0), b: t(1) }));
    }
    (lines, relations)
}

/// A rectangle from three points: the first two give one side, the third how far the opposite
/// side lies (square to the first). A parallelogram: three of its corners in order.
pub(super) fn rectangle_three_point(
    values: &Map<String, Value>,
    parallelogram: bool,
    name: &mut dyn FnMut(&str) -> String,
) -> Result<Drawn, EditFailure> {
    let (Some(a), Some(b), Some(c)) = (
        xy(values, "first"),
        xy(values, "second"),
        xy(values, "third"),
    ) else {
        return Err(model("pick the shape's three points on the sketch"));
    };
    let (ux, uy) = (b.0 - a.0, b.1 - a.1);
    let len = (ux * ux + uy * uy).sqrt();
    if len < 1e-6 {
        return Err(model("the first two points must be apart"));
    }
    let corners = if parallelogram {
        [a, b, c, (a.0 + c.0 - b.0, a.1 + c.1 - b.1)]
    } else {
        // The third point's distance from the first side, square to it.
        let n = (-uy / len, ux / len);
        let h = (c.0 - b.0) * n.0 + (c.1 - b.1) * n.1;
        [
            a,
            b,
            (b.0 + n.0 * h, b.1 + n.1 * h),
            (a.0 + n.0 * h, a.1 + n.1 * h),
        ]
    };
    let cross = (corners[1].0 - corners[0].0) * (corners[2].1 - corners[1].1)
        - (corners[1].1 - corners[0].1) * (corners[2].0 - corners[1].0);
    if cross.abs() < 1e-6 {
        return Err(model(
            "the third point lies on the first side; the shape has no height",
        ));
    }
    Ok(quad(corners, !parallelogram, name))
}

/// A centre-point slot: `start` is the slot's centre and `end` the centre of one end, so the
/// other end sits as far the other way. Returns the values a straight slot takes.
pub(super) fn slot_from_centre(
    values: &Map<String, Value>,
) -> Result<Map<String, Value>, EditFailure> {
    let (Some(c), Some(e)) = (xy(values, "start"), xy(values, "end")) else {
        return Err(model("pick the slot's centre and the centre of one end"));
    };
    let mut out = values.clone();
    out.insert(
        "start".into(),
        serde_json::json!({ "x": 2.0 * c.0 - e.0, "y": 2.0 * c.1 - e.1 }),
    );
    out.insert("end".into(), serde_json::json!({ "x": e.0, "y": e.1 }));
    out.insert("type".into(), Value::String("straight".into()));
    Ok(out)
}
