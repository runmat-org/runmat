//! What the canvas's snaps record. A drawing tool's point value carries what its click snapped
//! to, besides where it landed (`{ x, y }`):
//!
//! - `of: "l1.end"`: an existing point; the tool shares it (handled by `point`).
//! - `origin: true`: the model's origin. The sketch model names no origin, so the origin is a
//!   sketch point of its own, fixed where the origin sits on the plane (a construction point,
//!   made once and reused); the tool shares that point, and relations and dimensions that pick
//!   the origin (`origin:point`) name it.
//! - `on: "l1"` (or a list, at an intersection): a curve the point lies on, written as Coincident.
//! - `mid: "l1"`: the middle of that line, written as Midpoint.
//!
//! A line's values may also carry `tangent`, `perpendicular` or `parallel`: the curve the
//! line was drawn tangent, perpendicular or parallel to, written as that relation.

use super::{constraint, fresh, mm, model, EditFailure};
use runmat_cad::ids::SketchEntityId;
use runmat_cad::model::sketch::{
    PointExpr, PointRole, Sketch, SketchConstraint, SketchConstraintKind as K, SketchEntity,
    SketchGeometry as G, SketchTarget,
};
use runmat_cad::value::ValueExpr;
use serde_json::{Map, Value};

type MakeRelation = fn(SketchTarget, SketchTarget) -> K;

/// The point fields whose values can carry snaps.
pub(super) const SNAP_FIELDS: [&str; 8] = [
    "center", "at", "start", "end", "first", "second", "third", "through",
];

fn is_origin_pick(v: &Value) -> bool {
    matches!(v.as_str(), Some("origin:point" | "origin.point"))
}

fn quantity_mm(v: &ValueExpr) -> Option<f64> {
    match v {
        ValueExpr::Quantity { value, unit } if unit == "mm" => Some(*value),
        _ => None,
    }
}

/// The sketch's origin point at `(x, y)`: an existing point entity fixed there, else a new
/// construction point and its Fix relation, added to `sketch`. Answers its name.
fn origin_point(sketch: &mut Sketch, (x, y): (f64, f64)) -> String {
    let fixed = |id: &SketchEntityId| {
        sketch.constraints.iter().any(|c| match &c.kind {
            K::Fix {
                target: SketchTarget::Point { entity, .. } | SketchTarget::Entity { entity },
            } => entity == id,
            _ => false,
        })
    };
    let found = sketch.entities.iter().find(|e| match &e.geometry {
        G::Point {
            at: PointExpr::Coords { x: px, y: py },
        } => {
            let near = |a: &ValueExpr, b: f64| quantity_mm(a).is_some_and(|a| (a - b).abs() < 1e-4);
            near(px, x) && near(py, y) && fixed(&e.id)
        }
        _ => false,
    });
    if let Some(e) = found {
        return e.id.0.clone();
    }
    let id = fresh(sketch, &[], "p");
    sketch.entities.push(SketchEntity {
        id: SketchEntityId::new(&id),
        geometry: G::Point {
            at: PointExpr::Coords { x: mm(x), y: mm(y) },
        },
        construction: true,
        projected: None,
    });
    sketch.constraints.push(constraint(K::Fix {
        target: SketchTarget::point(&id, PointRole::At),
    }));
    id
}

/// `values` with every origin snap and origin pick written as the sketch's origin point
/// (made when first needed): point values `{ x, y, origin: true }` share it, and an
/// `origin:point` among a relation's or dimension's picks names it. `origin_at` is where the
/// origin sits on the plane (`placed_points` puts it there when a pick named the origin).
pub(super) fn with_origin(
    values: &Map<String, Value>,
    sketch: &mut Sketch,
    id: &str,
) -> Result<Map<String, Value>, EditFailure> {
    let flagged = |v: &Value| v["origin"] == Value::Bool(true);
    let xy = |v: &Value| Some((super::num(&v["x"])?, super::num(&v["y"])?));
    let mut at = SNAP_FIELDS
        .iter()
        .filter_map(|k| values.get(*k))
        .chain(
            values
                .get("points")
                .and_then(Value::as_array)
                .into_iter()
                .flatten(),
        )
        .find(|v| flagged(v))
        .and_then(xy);
    let picked = ["entities", "points"].iter().any(|k| {
        values
            .get(*k)
            .and_then(Value::as_array)
            .is_some_and(|a| a.iter().any(is_origin_pick))
    });
    if at.is_none() && picked {
        at = values.get("origin_at").and_then(xy);
        if at.is_none() {
            return Err(model(
                "the origin isn't on this sketch's plane view yet; pick it again",
            ));
        }
    }
    let Some(at) = at else {
        return Ok(values.clone());
    };
    let point = origin_point(sketch, at);
    let shared = format!("{point}.at");
    let mut out = values.clone();
    let share = |v: &Value| -> Value {
        let mut v = v.clone();
        if flagged(&v) {
            v["of"] = Value::String(shared.clone());
        }
        v
    };
    for k in SNAP_FIELDS {
        if let Some(v) = values.get(k) {
            out.insert(k.into(), share(v));
        }
    }
    for k in ["entities", "points"] {
        if let Some(Value::Array(items)) = values.get(k) {
            let items = items
                .iter()
                .map(|v| {
                    if is_origin_pick(v) {
                        Value::String(format!("sketch.{id}.{shared}"))
                    } else {
                        share(v)
                    }
                })
                .collect();
            out.insert(k.into(), Value::Array(items));
        }
    }
    Ok(out)
}

/// Each point of `entities` written as coordinates, with where it sits.
fn coordinate_points(entities: &[SketchEntity]) -> Vec<(SketchTarget, (f64, f64))> {
    let mut out = Vec::new();
    for e in entities {
        let mut add = |p: &PointExpr, role: PointRole| {
            if let PointExpr::Coords { x, y } = p {
                if let (Some(x), Some(y)) = (quantity_mm(x), quantity_mm(y)) {
                    out.push((SketchTarget::point(&e.id.0, role), (x, y)));
                }
            }
        };
        match &e.geometry {
            G::Point { at } => add(at, PointRole::At),
            G::Line { start, end } => {
                add(start, PointRole::Start);
                add(end, PointRole::End);
            }
            G::Arc { center, start, end } => {
                add(center, PointRole::Center);
                add(start, PointRole::Start);
                add(end, PointRole::End);
            }
            G::Circle { center, .. } | G::Ellipse { center, .. } => add(center, PointRole::Center),
            _ => {}
        }
    }
    out
}

fn ids(v: &Value) -> Vec<String> {
    match v {
        Value::String(s) if !s.is_empty() => vec![s.clone()],
        Value::Array(items) => items
            .iter()
            .filter_map(|i| i.as_str().map(str::to_owned))
            .collect(),
        _ => Vec::new(),
    }
}

/// The values the user typed into the canvas's value boxes while drawing, kept as driving
/// dimensions (`dimensions: { length, radius, width, height }`, millimetres): a line's length, a
/// circle's radius, a rectangle's width (its first side) and height (its second).
fn typed_dimensions(
    command: &str,
    values: &Map<String, Value>,
    drawn: &[SketchEntity],
) -> Vec<SketchConstraint> {
    let Some(dims) = values.get("dimensions").and_then(Value::as_object) else {
        return Vec::new();
    };
    let typed = |k: &str| dims.get(k).and_then(super::num).filter(|v| *v > 0.0);
    let curve = |i: usize| drawn.get(i).map(|e| SketchTarget::entity(&e.id.0));
    let mut out = Vec::new();
    let mut length = |i: usize, v: Option<f64>| {
        if let (Some(line), Some(v)) = (curve(i), v) {
            out.push(constraint(K::Length { line, value: mm(v) }));
        }
    };
    match command {
        "sketch.line" => length(0, typed("length")),
        "sketch.rectangle" => {
            length(0, typed("width"));
            length(1, typed("height"));
        }
        "sketch.circle" => {
            if let (Some(c), Some(r)) = (curve(0), typed("radius")) {
                out.push(constraint(K::Radius {
                    curve: c,
                    value: mm(r),
                }));
            }
        }
        _ => {}
    }
    out
}

/// The relations a tool's snaps record on the entities it just drew (see the module notes).
/// A snap naming a curve the sketch doesn't have is refused.
pub(super) fn relations(
    command: &str,
    values: &Map<String, Value>,
    sketch: &Sketch,
    drawn: &[SketchEntity],
) -> Result<Vec<SketchConstraint>, EditFailure> {
    let known = |e: &str| {
        if sketch.entities.iter().any(|x| x.id.0 == e) {
            Ok(SketchTarget::entity(e))
        } else {
            Err(model(format!("the sketch has no curve `{e}` to snap to")))
        }
    };
    let points = coordinate_points(drawn);
    let mut out = Vec::new();
    for k in SNAP_FIELDS {
        let Some(v) = values.get(k).filter(|v| v.is_object()) else {
            continue;
        };
        // A point shared with another already sits where that one is.
        if v["of"].is_string() {
            continue;
        }
        let (Some(x), Some(y)) = (super::num(&v["x"]), super::num(&v["y"])) else {
            continue;
        };
        let Some((point, _)) = points
            .iter()
            .find(|(_, p)| (p.0 - x).abs() < 1e-4 && (p.1 - y).abs() < 1e-4)
        else {
            continue;
        };
        for curve in ids(&v["on"]) {
            out.push(constraint(K::Coincident {
                a: point.clone(),
                b: known(&curve)?,
            }));
        }
        for line in ids(&v["mid"]) {
            out.push(constraint(K::Midpoint {
                point: point.clone(),
                line: known(&line)?,
            }));
        }
    }
    out.extend(typed_dimensions(command, values, drawn));
    if command == "sketch.line" {
        if let Some(line) = drawn.first().map(|e| SketchTarget::entity(&e.id.0)) {
            let makers: [(&str, MakeRelation); 3] = [
                ("tangent", |a, b| K::Tangent { a, b }),
                ("perpendicular", |a, b| K::Perpendicular { a, b }),
                ("parallel", |a, b| K::Parallel { a, b }),
            ];
            for (key, make) in makers {
                for other in values.get(key).map(ids).unwrap_or_default() {
                    out.push(constraint(make(line.clone(), known(&other)?)));
                }
            }
        }
    }
    Ok(out)
}
