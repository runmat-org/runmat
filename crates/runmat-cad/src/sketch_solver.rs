//! The sketch solver seam and its two implementations.
//!
//! - [`ExplicitSketchSolver`] takes coordinates as written (a stub for tests that do not
//!   exercise constraints).
//! - [`ConstraintSketchSolver`] adapts `runmat-constraint` (A1). It honours that crate's
//!   contract: internal constraints (arc radius) are skipped when mapping back, the later
//!   constraint in statement order is the one reported redundant, starting values come from the
//!   `solved { }` cache when present (so branches stay put), and the report is mapped here
//!   because it has no serde.

use crate::ids::SketchEntityId;
use crate::model::sketch::{
    EllipseMeasure, PointExpr, PointRole, Sketch, SketchConstraintKind as K, SketchGeometry as G,
    SketchSolveFailure, SketchSolveStatus, SketchTarget, SolvedCache, SolvedEllipse, SolvedKey,
    SolvedSketch, SolvedText,
};
use crate::units::Dimension;
use crate::value::{Evaluator, ValueEnv};
use std::collections::BTreeMap;

pub trait SketchSolver {
    /// An id and version for cache keys.
    fn id(&self) -> String;
    fn solve(
        &self,
        sketch: &Sketch,
        eval: &Evaluator<'_>,
        env: &ValueEnv,
    ) -> Result<SolvedSketch, SketchSolveFailure>;
}

fn fail(message: impl Into<String>) -> SketchSolveFailure {
    SketchSolveFailure {
        message: message.into(),
        constraints: Vec::new(),
    }
}

/// The ends at which two open curves (lines, arcs) start out meeting, when they do.
fn shared_end(
    a: &SketchTarget,
    b: &SketchTarget,
    start: &BTreeMap<(SketchEntityId, PointRole), [f64; 2]>,
) -> Option<(runmat_constraint::CurveEnd, runmat_constraint::CurveEnd)> {
    use runmat_constraint::CurveEnd;
    let (SketchTarget::Entity { entity: ea }, SketchTarget::Entity { entity: eb }) = (a, b) else {
        return None;
    };
    let ends = [
        (PointRole::Start, CurveEnd::Start),
        (PointRole::End, CurveEnd::End),
    ];
    for (ra, ca) in ends {
        for (rb, cb) in ends {
            let (Some(p), Some(q)) = (start.get(&(ea.clone(), ra)), start.get(&(eb.clone(), rb)))
            else {
                continue;
            };
            let scale = p[0]
                .abs()
                .max(p[1].abs())
                .max(q[0].abs())
                .max(q[1].abs())
                .max(1e-3);
            if (p[0] - q[0]).hypot(p[1] - q[1]) <= 1e-9 * scale {
                return Some((ca, cb));
            }
        }
    }
    None
}

type Points = BTreeMap<(SketchEntityId, PointRole), [f64; 2]>;
type Ellipses = BTreeMap<SketchEntityId, SolvedEllipse>;
type StartingGeometry = (Points, BTreeMap<SketchEntityId, f64>, Ellipses);

/// Starting geometry: every entity point evaluated from its expression, shared points
/// (`l1.end`) resolved, and the `solved { }` cache preferred where it has a value.
fn starting_points(
    sketch: &Sketch,
    eval: &Evaluator<'_>,
    env: &ValueEnv,
) -> Result<StartingGeometry, SketchSolveFailure> {
    let by_id: BTreeMap<&SketchEntityId, &G> = sketch
        .entities
        .iter()
        .map(|e| (&e.id, &e.geometry))
        .collect();
    fn expr_of(g: &G, role: PointRole) -> Option<&PointExpr> {
        g.point(role)
    }
    fn point(
        by_id: &BTreeMap<&SketchEntityId, &G>,
        id: &SketchEntityId,
        role: PointRole,
        eval: &Evaluator<'_>,
        env: &ValueEnv,
        depth: u32,
    ) -> Result<[f64; 2], SketchSolveFailure> {
        if depth > 64 {
            return Err(fail(format!("point references loop at {}.{:?}", id, role)));
        }
        let g = by_id
            .get(id)
            .ok_or_else(|| fail(format!("unknown sketch entity `{}`", id)))?;
        let e =
            expr_of(g, role).ok_or_else(|| fail(format!("`{}` has no {:?} point", id, role)))?;
        match e {
            PointExpr::Coords { x, y } => {
                let x = eval
                    .eval_as(x, env, Dimension::LENGTH)
                    .map_err(|e| fail(e.to_string()))?;
                let y = eval
                    .eval_as(y, env, Dimension::LENGTH)
                    .map_err(|e| fail(e.to_string()))?;
                Ok([x, y])
            }
            PointExpr::Of { entity, role } => point(by_id, entity, *role, eval, env, depth + 1),
        }
    }
    let mut points = BTreeMap::new();
    let mut radii = BTreeMap::new();
    let mut ellipses = BTreeMap::new();
    for e in &sketch.entities {
        if let G::Ellipse {
            major,
            minor,
            angle,
            ..
        } = &e.geometry
        {
            let scalar = |measure: EllipseMeasure,
                          written: Option<&crate::value::ValueExpr>,
                          dim: Dimension|
             -> Result<f64, SketchSolveFailure> {
                match sketch.solved.scalars.get(&SolvedKey::Ellipse {
                    entity: e.id.clone(),
                    measure,
                }) {
                    Some(v) => Ok(*v),
                    None => match written {
                        Some(v) => eval.eval_as(v, env, dim).map_err(|e| fail(e.to_string())),
                        None => Ok(0.0),
                    },
                }
            };
            ellipses.insert(
                e.id.clone(),
                SolvedEllipse {
                    major: scalar(EllipseMeasure::Major, Some(major), Dimension::LENGTH)?,
                    minor: scalar(EllipseMeasure::Minor, Some(minor), Dimension::LENGTH)?,
                    angle: scalar(EllipseMeasure::Angle, angle.as_ref(), Dimension::ANGLE)?,
                },
            );
        }
        let roles: Vec<PointRole> = match &e.geometry {
            G::Circle { radius, .. } => {
                let r = sketch
                    .solved
                    .scalars
                    .get(&SolvedKey::Radius {
                        entity: e.id.clone(),
                    })
                    .copied()
                    .map(Ok)
                    .unwrap_or_else(|| {
                        eval.eval_as(radius, env, Dimension::LENGTH)
                            .map_err(|e| fail(e.to_string()))
                    })?;
                radii.insert(e.id.clone(), r);
                vec![PointRole::Center]
            }
            g => g.points().into_iter().map(|(r, _)| r).collect(),
        };
        for role in roles {
            let p = match sketch.solved.points.get(&SolvedKey::Point {
                entity: e.id.clone(),
                role,
            }) {
                Some(p) => *p,
                None => point(&by_id, &e.id, role, eval, env, 0)?,
            };
            points.insert((e.id.clone(), role), p);
        }
    }
    Ok((points, radii, ellipses))
}

/// Each text's capital height, stroke width and angle, evaluated (they aren't solved).
fn text_sizes(
    sketch: &Sketch,
    eval: &Evaluator<'_>,
    env: &ValueEnv,
) -> Result<BTreeMap<SketchEntityId, SolvedText>, SketchSolveFailure> {
    let mut out = BTreeMap::new();
    for e in &sketch.entities {
        if let G::Text {
            height,
            angle,
            stroke,
            ..
        } = &e.geometry
        {
            let value = |v: &crate::value::ValueExpr, dim: Dimension| {
                eval.eval_as(v, env, dim).map_err(|e| fail(e.to_string()))
            };
            let height = value(height, Dimension::LENGTH)?;
            out.insert(
                e.id.clone(),
                SolvedText {
                    height,
                    stroke: match stroke {
                        Some(w) => value(w, Dimension::LENGTH)?,
                        None => 0.15 * height,
                    },
                    angle: match angle {
                        Some(a) => value(a, Dimension::ANGLE)?,
                        None => 0.0,
                    },
                },
            );
        }
    }
    Ok(out)
}

fn cache_of(
    points: &Points,
    radii: &BTreeMap<SketchEntityId, f64>,
    ellipses: &Ellipses,
) -> SolvedCache {
    SolvedCache {
        points: points
            .iter()
            .map(|((e, r), p)| {
                (
                    SolvedKey::Point {
                        entity: e.clone(),
                        role: *r,
                    },
                    *p,
                )
            })
            .collect(),
        scalars: radii
            .iter()
            .map(|(e, r)| (SolvedKey::Radius { entity: e.clone() }, *r))
            .chain(ellipses.iter().flat_map(|(e, s)| {
                EllipseMeasure::ALL.map(|measure| {
                    (
                        SolvedKey::Ellipse {
                            entity: e.clone(),
                            measure,
                        },
                        s.get(measure),
                    )
                })
            }))
            .collect(),
    }
}

/// A solve that shrinks a line, or a circle's or arc's radius, to nothing is a conflict.
///
/// A zero-length line meets any direction within the solver's tolerance, so relations that
/// clash (an angle between a horizontal and a vertical line) would otherwise "solve" by
/// collapsing the profile, and the sketch would read as under-defined. The failure names the
/// latest constraint, in statement order, on a collapsed entity: the relation that clashes with
/// the ones before it, as the solver reports the later of two redundant constraints.
fn collapsed(
    sketch: &Sketch,
    start: &BTreeMap<(SketchEntityId, PointRole), [f64; 2]>,
    radii0: &BTreeMap<SketchEntityId, f64>,
    points: &BTreeMap<(SketchEntityId, PointRole), [f64; 2]>,
    radii: &BTreeMap<SketchEntityId, f64>,
) -> Option<SketchSolveFailure> {
    let scale = start
        .values()
        .flat_map(|p| [p[0].abs(), p[1].abs()])
        .fold(1e-3f64, f64::max);
    let tiny = 1e-6 * scale;
    let gap = |m: &BTreeMap<(SketchEntityId, PointRole), [f64; 2]>,
               e: &SketchEntityId,
               a: PointRole,
               b: PointRole| {
        let (p, q) = (m.get(&(e.clone(), a))?, m.get(&(e.clone(), b))?);
        Some((p[0] - q[0]).hypot(p[1] - q[1]))
    };
    let shrank = |before: Option<f64>, after: Option<f64>| matches!((before, after), (Some(b), Some(a)) if b > tiny && a <= tiny);
    let gone: Vec<&SketchEntityId> = sketch
        .entities
        .iter()
        .filter(|e| match &e.geometry {
            G::Line { .. } => shrank(
                gap(start, &e.id, PointRole::Start, PointRole::End),
                gap(points, &e.id, PointRole::Start, PointRole::End),
            ),
            G::Arc { .. } => shrank(
                gap(start, &e.id, PointRole::Center, PointRole::Start),
                gap(points, &e.id, PointRole::Center, PointRole::Start),
            ),
            G::Circle { .. } => shrank(radii0.get(&e.id).copied(), radii.get(&e.id).copied()),
            _ => false,
        })
        .map(|e| &e.id)
        .collect();
    if gone.is_empty() {
        return None;
    }
    let names = |c: &crate::model::sketch::SketchConstraint| {
        let text = serde_json::to_string(&c.kind).unwrap_or_default();
        gone.iter()
            .any(|id| text.contains(&format!("\"entity\":\"{}\"", id)))
    };
    let last = sketch.constraints.iter().rposition(names)?;
    let shrunk: Vec<String> = gone.iter().map(|id| id.to_string()).collect();
    Some(SketchSolveFailure {
        message: format!(
            "sketch constraints conflict: constraint {} would shrink {} to nothing",
            last + 1,
            shrunk.join(", ")
        ),
        constraints: vec![last],
    })
}

/// The sketch as it last solved: the `solved { }` cache where it has a value, else the written
/// coordinates. A sketch whose constraints conflict is shown this way, so adding a clashing
/// relation leaves the drawn geometry where it was.
pub fn last_solved(
    sketch: &Sketch,
    eval: &Evaluator<'_>,
    env: &ValueEnv,
) -> Result<SolvedSketch, SketchSolveFailure> {
    let (points, radii, ellipses) = starting_points(sketch, eval, env)?;
    let cache = cache_of(&points, &radii, &ellipses);
    Ok(SolvedSketch {
        points,
        radii,
        ellipses,
        texts: text_sizes(sketch, eval, env)?,
        status: SketchSolveStatus::Explicit,
        entity_dof: BTreeMap::new(),
        dof: None,
        redundant: Vec::new(),
        conflicting: Vec::new(),
        cache,
    })
}

/// Takes the written coordinates; checks nothing.
#[derive(Clone, Debug, Default)]
pub struct ExplicitSketchSolver;

impl SketchSolver for ExplicitSketchSolver {
    fn id(&self) -> String {
        "explicit/1".into()
    }

    fn solve(
        &self,
        sketch: &Sketch,
        eval: &Evaluator<'_>,
        env: &ValueEnv,
    ) -> Result<SolvedSketch, SketchSolveFailure> {
        // Written coordinates win over the cache: this solver solves nothing.
        let mut plain = sketch.clone();
        plain.solved = SolvedCache::default();
        let (points, radii, ellipses) = starting_points(&plain, eval, env)?;
        let cache = cache_of(&points, &radii, &ellipses);
        Ok(SolvedSketch {
            points,
            radii,
            ellipses,
            texts: text_sizes(sketch, eval, env)?,
            status: SketchSolveStatus::Explicit,
            entity_dof: BTreeMap::new(),
            dof: None,
            redundant: Vec::new(),
            conflicting: Vec::new(),
            cache,
        })
    }
}

/// `runmat-constraint` behind the seam.
#[derive(Clone, Debug, Default)]
pub struct ConstraintSketchSolver;

/// The failure message of a solve that found no solution and named no conflict set.
const NOT_CONVERGED: &str = "sketch solve did not converge";

impl SketchSolver for ConstraintSketchSolver {
    fn id(&self) -> String {
        format!("runmat-constraint/{}", env!("CARGO_PKG_VERSION"))
    }

    /// A solve that doesn't converge is a conflict when one constraint clashes with the rest:
    /// the latest constraint, in statement order, whose removal lets the others solve is named
    /// (an angle of 5° between a horizontal and a vertical line, added last, is that constraint).
    fn solve(
        &self,
        sketch: &Sketch,
        eval: &Evaluator<'_>,
        env: &ValueEnv,
    ) -> Result<SolvedSketch, SketchSolveFailure> {
        let failure = match self.solve_once(sketch, eval, env) {
            Err(f) if f.constraints.is_empty() && f.message == NOT_CONVERGED => f,
            other => return other,
        };
        for i in (0..sketch.constraints.len()).rev() {
            let mut without = sketch.clone();
            without.constraints.remove(i);
            if self.solve_once(&without, eval, env).is_ok() {
                return Err(SketchSolveFailure {
                    message: format!(
                        "sketch constraints conflict: constraint {} clashes with the others",
                        i + 1
                    ),
                    constraints: vec![i],
                });
            }
        }
        Err(failure)
    }
}

impl ConstraintSketchSolver {
    fn solve_once(
        &self,
        sketch: &Sketch,
        eval: &Evaluator<'_>,
        env: &ValueEnv,
    ) -> Result<SolvedSketch, SketchSolveFailure> {
        use runmat_constraint::{
            solve, Constraint as C, ConstraintId, EntityId, SolveOptions, Status, System,
        };
        let (start, radii0, ellipses0) = starting_points(sketch, eval, env)?;
        let mut sys = System::new();
        let build = |e: runmat_constraint::BuildError| fail(format!("sketch build: {:?}", e));

        // One solver point per distinct authored point; `Of` references share the target's.
        let by_id: BTreeMap<&SketchEntityId, &G> = sketch
            .entities
            .iter()
            .map(|e| (&e.id, &e.geometry))
            .collect();
        let mut point_ids: BTreeMap<(SketchEntityId, PointRole), EntityId> = BTreeMap::new();
        fn canonical(
            by_id: &BTreeMap<&SketchEntityId, &G>,
            id: &SketchEntityId,
            role: PointRole,
            depth: u32,
        ) -> (SketchEntityId, PointRole) {
            if depth > 64 {
                return (id.clone(), role);
            }
            let e = by_id.get(id).and_then(|g| g.point(role));
            match e {
                Some(PointExpr::Of { entity, role }) => canonical(by_id, entity, *role, depth + 1),
                _ => (id.clone(), role),
            }
        }
        let mut get_point = |sys: &mut System, id: &SketchEntityId, role: PointRole| -> EntityId {
            let key = canonical(&by_id, id, role, 0);
            if let Some(p) = point_ids.get(&key) {
                let p = *p;
                point_ids.insert((id.clone(), role), p);
                return p;
            }
            let at = start.get(&key).copied().unwrap_or([0.0, 0.0]);
            let p = sys.point2(at[0], at[1]);
            point_ids.insert(key, p);
            point_ids.insert((id.clone(), role), p);
            p
        };
        let mut curves: BTreeMap<SketchEntityId, EntityId> = BTreeMap::new();
        let mut is_round: BTreeMap<SketchEntityId, bool> = BTreeMap::new();
        let mut is_elliptic: BTreeMap<SketchEntityId, bool> = BTreeMap::new();
        for e in &sketch.entities {
            let id = match &e.geometry {
                G::Point { .. } => get_point(&mut sys, &e.id, PointRole::At),
                G::Line { .. } => {
                    let a = get_point(&mut sys, &e.id, PointRole::Start);
                    let b = get_point(&mut sys, &e.id, PointRole::End);
                    sys.line(a, b).map_err(build)?
                }
                G::Arc { .. } => {
                    let c = get_point(&mut sys, &e.id, PointRole::Center);
                    let a = get_point(&mut sys, &e.id, PointRole::Start);
                    let b = get_point(&mut sys, &e.id, PointRole::End);
                    is_round.insert(e.id.clone(), true);
                    sys.arc(c, a, b).map_err(build)?
                }
                G::Circle { .. } => {
                    let c = get_point(&mut sys, &e.id, PointRole::Center);
                    is_round.insert(e.id.clone(), true);
                    sys.circle(c, radii0.get(&e.id).copied().unwrap_or(1.0))
                        .map_err(build)?
                }
                // Each through-point is a free point; the spline itself is named by its start.
                G::Spline { points, closed, .. } => {
                    let mut first = None;
                    for role in G::spline_roles(points.len(), *closed) {
                        let p = get_point(&mut sys, &e.id, role);
                        first.get_or_insert(p);
                    }
                    first.expect("a spline has points")
                }
                // The text moves as one: its anchor is a free point and names it.
                G::Text { .. } => get_point(&mut sys, &e.id, PointRole::At),
                G::Ellipse { start: ends, .. } => {
                    let c = get_point(&mut sys, &e.id, PointRole::Center);
                    let s = ellipses0.get(&e.id).copied().unwrap_or_default();
                    is_elliptic.insert(e.id.clone(), true);
                    if ends.is_some() {
                        let a = get_point(&mut sys, &e.id, PointRole::Start);
                        let b = get_point(&mut sys, &e.id, PointRole::End);
                        sys.elliptical_arc(c, s.major, s.minor, s.angle, a, b)
                            .map_err(build)?
                    } else {
                        sys.ellipse(c, s.major, s.minor, s.angle).map_err(build)?
                    }
                }
            };
            if e.construction && !matches!(e.geometry, G::Spline { .. } | G::Text { .. }) {
                sys.set_construction(id, true);
            }
            curves.insert(e.id.clone(), id);
        }
        let target = |t: &SketchTarget,
                      point_ids: &BTreeMap<(SketchEntityId, PointRole), EntityId>|
         -> Result<EntityId, SketchSolveFailure> {
            match t {
                SketchTarget::Entity { entity } => curves
                    .get(entity)
                    .copied()
                    .ok_or_else(|| fail(format!("unknown entity `{}`", entity))),
                SketchTarget::Point { entity, role } => point_ids
                    .get(&(entity.clone(), *role))
                    .copied()
                    .ok_or_else(|| fail(format!("unknown point `{}.{:?}`", entity, role))),
            }
        };
        let len = |v: &crate::value::ValueExpr| {
            eval.eval_as(v, env, Dimension::LENGTH)
                .map_err(|e| fail(e.to_string()))
        };
        let mut ours: BTreeMap<ConstraintId, usize> = BTreeMap::new();
        for (i, c) in sketch.constraints.iter().enumerate() {
            let t = |x: &SketchTarget| target(x, &point_ids);
            let round = |x: &SketchTarget| matches!(x, SketchTarget::Entity { entity } if is_round.get(entity).copied().unwrap_or(false));
            let elliptic = |x: &SketchTarget| matches!(x, SketchTarget::Entity { entity } if is_elliptic.get(entity).copied().unwrap_or(false));
            // An ellipse's centre point, for relations that act on centres.
            let center = |x: &SketchTarget| -> Result<EntityId, SketchSolveFailure> {
                match x {
                    SketchTarget::Entity { entity } => point_ids
                        .get(&(entity.clone(), PointRole::Center))
                        .copied()
                        .ok_or_else(|| fail(format!("`{}` has no centre", entity))),
                    other => t(other),
                }
            };
            // The major axis's angle variable of an ellipse.
            let rotation =
                |x: &SketchTarget| -> Result<runmat_constraint::VarId, SketchSolveFailure> {
                    let id = t(x)?;
                    Ok(sys.entity_vars(id)[4])
                };
            let cc = match &c.kind {
                // A point coincident with a curve lies on it; two points coincide.
                K::Coincident { a, b } => match (a, b) {
                    (SketchTarget::Point { .. }, SketchTarget::Entity { .. }) => C::PointOnCurve {
                        point: t(a)?,
                        curve: t(b)?,
                    },
                    (SketchTarget::Entity { .. }, SketchTarget::Point { .. }) => C::PointOnCurve {
                        point: t(b)?,
                        curve: t(a)?,
                    },
                    _ => C::Coincident(t(a)?, t(b)?),
                },
                // An ellipse is horizontal or vertical along its major axis.
                K::Horizontal { line } if elliptic(line) => C::VarValue {
                    var: rotation(line)?,
                    value: 0.0,
                },
                K::Vertical { line } if elliptic(line) => C::VarValue {
                    var: rotation(line)?,
                    value: std::f64::consts::FRAC_PI_2,
                },
                K::Horizontal { line } => C::Horizontal(t(line)?),
                K::Vertical { line } => C::Vertical(t(line)?),
                K::Parallel { a, b } => C::Parallel(t(a)?, t(b)?),
                K::Perpendicular { a, b } => C::Perpendicular(t(a)?, t(b)?),
                // Curves that meet at an end are tangent there (a line running into an arc,
                // as a slot is drawn): tangency of their directions at that end. Tangency by
                // distance alone is degenerate at a point already on both curves, and the
                // solver would read it as redundant and leave the ends free to slide.
                K::Tangent { a, b } => match shared_end(a, b, &start) {
                    Some((a_end, b_end)) => C::TangentAtEnd {
                        a: t(a)?,
                        a_end,
                        b: t(b)?,
                        b_end,
                    },
                    None => C::Tangent(t(a)?, t(b)?),
                },
                K::Equal { a, b } => {
                    if round(a) || elliptic(a) {
                        C::EqualRadius(t(a)?, t(b)?)
                    } else {
                        C::EqualLength(t(a)?, t(b)?)
                    }
                }
                K::Fix { target: x } => C::Fix(t(x)?),
                K::Midpoint { point, line } => C::Midpoint {
                    point: t(point)?,
                    line: t(line)?,
                },
                // Centres coincide when either curve is an ellipse.
                K::Concentric { a, b } if elliptic(a) || elliptic(b) => {
                    C::Coincident(center(a)?, center(b)?)
                }
                K::Concentric { a, b } => C::Concentric(t(a)?, t(b)?),
                K::Coradial { a, b } => C::Coradial(t(a)?, t(b)?),
                K::Collinear { a, b } => C::Collinear(t(a)?, t(b)?),
                K::Symmetric { a, b, axis } => C::Symmetric {
                    a: t(a)?,
                    b: t(b)?,
                    axis: t(axis)?,
                },
                K::Distance { a, b, value } => C::Distance {
                    a: t(a)?,
                    b: t(b)?,
                    value: len(value)?,
                },
                K::Length { line, value } => C::Length {
                    line: t(line)?,
                    value: len(value)?,
                },
                K::Radius { curve, value } => C::Radius {
                    curve: t(curve)?,
                    value: len(value)?,
                },
                K::Diameter { curve, value } => C::Radius {
                    curve: t(curve)?,
                    value: len(value)? / 2.0,
                },
                K::MajorRadius { curve, value } => C::EllipseDimension {
                    curve: t(curve)?,
                    measure: runmat_constraint::EllipseMeasure::SemiMajor,
                    value: len(value)?,
                },
                K::MinorRadius { curve, value } => C::EllipseDimension {
                    curve: t(curve)?,
                    measure: runmat_constraint::EllipseMeasure::SemiMinor,
                    value: len(value)?,
                },
                K::Angle { a, b, value } => C::Angle {
                    a: t(a)?,
                    b: t(b)?,
                    value: eval
                        .eval_as(value, env, Dimension::ANGLE)
                        .map_err(|e| fail(e.to_string()))?,
                },
                K::Limit {
                    dimension,
                    min,
                    max,
                } => {
                    let dim = if matches!(**dimension, K::Angle { .. }) {
                        Dimension::ANGLE
                    } else {
                        Dimension::LENGTH
                    };
                    let range = |v: &crate::value::ValueExpr| {
                        eval.eval_as(v, env, dim).map_err(|e| fail(e.to_string()))
                    };
                    let (lo, hi) = (range(min)?, range(max)?);
                    let inner = match &**dimension {
                        K::Distance { a, b, .. } => C::Distance {
                            a: t(a)?,
                            b: t(b)?,
                            value: lo,
                        },
                        K::Length { line, .. } => C::Length {
                            line: t(line)?,
                            value: lo,
                        },
                        K::Radius { curve, .. } => C::Radius {
                            curve: t(curve)?,
                            value: lo,
                        },
                        K::MajorRadius { curve, .. } => C::EllipseDimension {
                            curve: t(curve)?,
                            measure: runmat_constraint::EllipseMeasure::SemiMajor,
                            value: lo,
                        },
                        K::MinorRadius { curve, .. } => C::EllipseDimension {
                            curve: t(curve)?,
                            measure: runmat_constraint::EllipseMeasure::SemiMinor,
                            value: lo,
                        },
                        K::Angle { a, b, .. } => C::Angle {
                            a: t(a)?,
                            b: t(b)?,
                            value: lo,
                        },
                        _ => {
                            return Err(fail(
                                "a range limit applies to a distance, length, radius or angle",
                            ))
                        }
                    };
                    C::limit(inner, lo, hi)
                }
            };
            let id = sys.constrain(cc).map_err(build)?;
            ours.insert(id, i);
        }

        let report = solve(&sys, &SolveOptions::default());
        let map_ids = |ids: Vec<ConstraintId>| -> Vec<usize> {
            let mut v: Vec<usize> = ids.iter().filter_map(|c| ours.get(c).copied()).collect();
            v.sort();
            v.dedup();
            v
        };
        match report.status {
            Status::Conflicting => {
                return Err(SketchSolveFailure {
                    message: "sketch constraints conflict".into(),
                    constraints: map_ids(report.conflict_set()),
                })
            }
            Status::NotConverged => return Err(fail(NOT_CONVERGED)),
            _ => {}
        }
        let mut points = BTreeMap::new();
        for ((e, r), p) in &point_ids {
            let vars = sys.entity_vars(*p);
            points.insert(
                (e.clone(), *r),
                [report.value(vars[0]), report.value(vars[1])],
            );
        }
        let mut radii = BTreeMap::new();
        for e in &sketch.entities {
            if let G::Circle { .. } = e.geometry {
                let vars = sys.entity_vars(curves[&e.id]);
                radii.insert(
                    e.id.clone(),
                    report.value(*vars.last().expect("circle has a radius")),
                );
            }
        }
        let mut ellipses = BTreeMap::new();
        for e in &sketch.entities {
            if let G::Ellipse { .. } = e.geometry {
                let vars = sys.entity_vars(curves[&e.id]);
                ellipses.insert(
                    e.id.clone(),
                    SolvedEllipse {
                        major: report.value(vars[2]),
                        minor: report.value(vars[3]),
                        angle: report.value(vars[4]),
                    },
                );
            }
        }
        if let Some(failure) = collapsed(sketch, &start, &radii0, &points, &radii) {
            return Err(failure);
        }
        let entity_dof = curves
            .iter()
            .filter_map(|(e, id)| report.entity_dof(*id).map(|d| (e.clone(), d as u32)))
            .collect();
        let status = match report.status {
            Status::WellDefined => SketchSolveStatus::WellDefined,
            Status::UnderDefined => SketchSolveStatus::UnderDefined,
            _ => SketchSolveStatus::OverDefined,
        };
        let cache = cache_of(&points, &radii, &ellipses);
        Ok(SolvedSketch {
            points,
            radii,
            ellipses,
            texts: text_sizes(sketch, eval, env)?,
            status,
            entity_dof,
            dof: Some(report.dof as u32),
            redundant: map_ids(report.redundant_ids()),
            conflicting: Vec::new(),
            cache,
        })
    }
}
