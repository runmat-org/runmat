//! A dimension placed without a value keeps the sketch's current size: the value is measured
//! from the sketch's written coordinates, else from the solved sketch as the regenerated part
//! draws it (points written as expressions).

use super::modify::{position, point_expr, shape, Shape};
use super::target;
use runmat_cad::model::sketch::{Sketch, SketchGeometry as G, SketchTarget};
use serde_json::Value;

type P = [f64; 2];

/// The solved sketch draws in metres; dimension values are millimetres.
const MM: f64 = 1000.0;

fn point(entity: &Value, word: &str) -> Option<P> {
    let p = entity["points"][word].as_array()?;
    Some([p.first()?.as_f64()?, p.get(1)?.as_f64()?])
}

fn dist(a: P, b: P) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

/// The distance from `p` to the infinite line through `a` and `b`.
fn to_line(p: P, a: P, b: P) -> f64 {
    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
    let len = dx.hypot(dy);
    if len == 0.0 {
        return dist(p, a);
    }
    ((p[0] - a[0]) * dy - (p[1] - a[1]) * dx).abs() / len
}

/// What one pick stands for in the solved sketch.
enum Measured {
    Point(P),
    Line(P, P),
    /// A circle or an arc: its centre and radius, and whether it is a full circle.
    Round(P, f64, bool),
    /// An ellipse's semi-axes.
    Ellipse(f64, f64),
}

/// What a pick stands for in the written sketch, in millimetres.
fn written(sketch: &Sketch, t: &SketchTarget) -> Option<Measured> {
    let (id, role) = match t {
        SketchTarget::Entity { entity } => (entity, None),
        SketchTarget::Point { entity, role } => (entity, Some(*role)),
    };
    let e = sketch.entities.iter().find(|e| e.id == *id)?;
    let at = |p| position(sketch, p, 0).map(|(x, y)| [x, y]);
    if let Some(role) = role {
        return at(point_expr(&e.geometry, role)?).map(Measured::Point);
    }
    Some(match (&e.geometry, shape(sketch, e)) {
        (G::Point { at: p }, _) => Measured::Point(at(p)?),
        (_, Some(Shape::Segment(a, b))) => Measured::Line([a.0, a.1], [b.0, b.1]),
        (G::Circle { .. }, Some(Shape::Round(c, r, _, _))) => Measured::Round([c.0, c.1], r, true),
        (_, Some(Shape::Round(c, r, _, _))) => Measured::Round([c.0, c.1], r, false),
        _ => return None,
    })
}

/// What a pick stands for in the solved sketch, in metres.
fn measured(sketch: &Value, t: &SketchTarget) -> Option<Measured> {
    let (id, role) = match t {
        SketchTarget::Entity { entity } => (entity.0.as_str(), None),
        SketchTarget::Point { entity, role } => (entity.0.as_str(), Some(*role)),
    };
    let entity = sketch["entities"]
        .as_array()?
        .iter()
        .find(|e| e["id"].as_str() == Some(id))?;
    if let Some(role) = role {
        return point(entity, &role.word()).map(Measured::Point);
    }
    Some(match entity["kind"].as_str()? {
        "point" => Measured::Point(point(entity, "at")?),
        "line" => Measured::Line(point(entity, "start")?, point(entity, "end")?),
        "circle" => Measured::Round(point(entity, "center")?, entity["radius"].as_f64()?, true),
        "arc" => {
            let c = point(entity, "center")?;
            let r = entity["radius"]
                .as_f64()
                .or_else(|| Some(dist(c, point(entity, "start")?)))?;
            Measured::Round(c, r, false)
        }
        "ellipse" => {
            let axes = entity["ellipse"].as_array()?;
            Measured::Ellipse(axes.first()?.as_f64()?, axes.get(1)?.as_f64()?)
        }
        _ => return None,
    })
}

/// The value (mm, or degrees for an angle) a dimension on `picks` of sketch `id` would have
/// now; `None` when the picks aren't a shape the dimension measures. The written coordinates
/// give the exact value, so the solver has nothing to move; the solved sketch (single
/// precision) covers points written as expressions.
pub(super) fn current_value<'a>(
    written_sketch: Option<&Sketch>,
    solved: impl FnOnce() -> Option<&'a Value>,
    id: &str,
    picks: &[String],
    angle: bool,
    minor: bool,
) -> Option<f64> {
    let targets = picks
        .iter()
        .map(|p| target(p, id).ok())
        .collect::<Option<Vec<_>>>()?;
    if let Some(sketch) = written_sketch {
        let shapes: Option<Vec<_>> = targets.iter().map(|t| written(sketch, t)).collect();
        if let Some(v) = shapes.and_then(|s| value_of(&s, 1.0, angle, minor)) {
            return Some(v);
        }
    }
    let solved = solved()?;
    let shapes: Vec<_> = targets
        .iter()
        .map(|t| measured(solved, t))
        .collect::<Option<_>>()?;
    // The display draws in single precision: round off its noise (0.1 µm, 0.0001°).
    value_of(&shapes, MM, angle, minor).map(|v| (v * 1e4).round() / 1e4)
}

/// The dimension's value from the picks' shapes, drawn at `scale` millimetres per unit.
fn value_of(shapes: &[Measured], scale: f64, angle: bool, minor: bool) -> Option<f64> {
    use Measured as M;
    let at = |m: &M| match m {
        M::Point(p) => Some(*p),
        M::Round(c, _, _) => Some(*c),
        _ => None,
    };
    Some(match shapes {
        [M::Line(a, b)] => dist(*a, *b) * scale,
        [M::Round(_, r, true)] => 2.0 * r * scale,
        [M::Round(_, r, false)] => r * scale,
        [M::Ellipse(major, minor_axis)] => (if minor { *minor_axis } else { *major }) * scale,
        [M::Line(a, b), M::Line(c, d)] if angle => {
            let (u, v) = ([b[0] - a[0], b[1] - a[1]], [d[0] - c[0], d[1] - c[1]]);
            let cos = (u[0] * v[0] + u[1] * v[1]) / (u[0].hypot(u[1]) * v[0].hypot(v[1]));
            cos.clamp(-1.0, 1.0).acos().to_degrees()
        }
        [M::Line(a, b), M::Line(c, _)] => to_line(*c, *a, *b) * scale,
        [M::Line(a, b), other] | [other, M::Line(a, b)] => to_line(at(other)?, *a, *b) * scale,
        [x, y] => dist(at(x)?, at(y)?) * scale,
        _ => return None,
    })
    .filter(|v| v.is_finite() && *v > 0.0)
}
