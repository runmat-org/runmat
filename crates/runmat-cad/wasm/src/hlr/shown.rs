//! Where a view shows an assembly's component, for a balloon's leader to end on.
//!
//! The component's box in the view is divided into a grid. Each grid point is seen by the viewer
//! through every triangle of the model: the component shows there when none of the model's other
//! faces is nearer. The points that show, thinned to the one deepest inside the shown area of
//! each block, go to the sheet, which picks the one its leader ends on. The component's box alone
//! doesn't say this: the corner of a swept wing's box is in the air, and a part inside a case is
//! behind its wall.

use super::{dot, floats, sub, transform, Axes, P3};
use serde::Serialize;
use serde_json::Value;
use std::collections::BTreeMap;

/// Grid points along each side of a component's box.
const CELLS: usize = 96;
/// Grid points along each side of a block that sends one point.
const BLOCK: usize = 8;
/// How far (mm) another face must be in front to hide a point: faces that touch don't.
const TOUCH: f64 = 1e-3;

/// The points of one component a leader may end on.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct Shown {
    /// `[u, v, depth inside]`: a point in view millimetres, and how far it is from the border of
    /// the area that shows.
    pub points: Vec<[f64; 3]>,
    /// The view shows none of the component: the points are where it lies behind the others.
    pub hidden: bool,
}

/// One component's box in the view, and the nearest depth at each grid point: of the component
/// and of everything else.
struct Sight {
    lo: [f64; 2],
    step: [f64; 2],
    own: Vec<f64>,
    others: Vec<f64>,
}

impl Sight {
    fn new((lo, hi): ([f64; 2], [f64; 2])) -> Sight {
        Sight {
            lo,
            step: [0, 1].map(|k| (hi[k] - lo[k]) / CELLS as f64),
            own: vec![f64::MAX; CELLS * CELLS],
            others: vec![f64::MAX; CELLS * CELLS],
        }
    }

    fn at(&self, x: usize, y: usize) -> [f64; 2] {
        [
            self.lo[0] + (x as f64 + 0.5) * self.step[0],
            self.lo[1] + (y as f64 + 0.5) * self.step[1],
        ]
    }

    /// The grid points `from..to` along `axis` between `lo` and `hi`.
    fn span(&self, axis: usize, lo: f64, hi: f64) -> std::ops::Range<usize> {
        if self.step[axis] <= 0.0 {
            return 0..0;
        }
        let i = |x: f64| (x - self.lo[axis]) / self.step[axis] - 0.5;
        let from = i(lo).ceil().max(0.0) as usize;
        let to = (i(hi).floor() + 1.0).clamp(0.0, CELLS as f64) as usize;
        from.min(CELLS)..to
    }

    /// Draws a triangle given as (u, v, depth) corners.
    fn draw(&mut self, t: [P3; 3], own: bool) {
        let [a, b, c] = t;
        let area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
        if area.abs() < 1e-12 {
            return;
        }
        let ends = |k: usize| (a[k].min(b[k]).min(c[k]), a[k].max(b[k]).max(c[k]));
        let ((u0, u1), (v0, v1)) = (ends(0), ends(1));
        let columns = self.span(0, u0, u1);
        for y in self.span(1, v0, v1) {
            for x in columns.clone() {
                let p = self.at(x, y);
                let s = ((p[0] - a[0]) * (c[1] - a[1]) - (p[1] - a[1]) * (c[0] - a[0])) / area;
                let r = ((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])) / area;
                if s < -1e-9 || r < -1e-9 || s + r > 1.0 + 1e-9 {
                    continue;
                }
                let depth = a[2] + s * (b[2] - a[2]) + r * (c[2] - a[2]);
                let near = if own { &mut self.own } else { &mut self.others };
                let cell = &mut near[y * CELLS + x];
                *cell = cell.min(depth);
            }
        }
    }

    /// The points to send: where the component shows, else where it is.
    fn shown(&self) -> Shown {
        let covered = |i: usize| self.own[i] < f64::MAX;
        let mut area: Vec<bool> = (0..CELLS * CELLS)
            .map(|i| covered(i) && self.own[i] <= self.others[i] + TOUCH)
            .collect();
        let hidden = !area.iter().any(|x| *x);
        if hidden {
            area = (0..CELLS * CELLS).map(covered).collect();
        }
        let inside = self.inside(&area);
        let mut points = Vec::new();
        for by in (0..CELLS).step_by(BLOCK) {
            for bx in (0..CELLS).step_by(BLOCK) {
                let mut best: Option<(f64, [f64; 2])> = None;
                for y in by..by + BLOCK {
                    for x in bx..bx + BLOCK {
                        let i = y * CELLS + x;
                        if area[i] && best.is_none_or(|(d, _)| inside[i] > d) {
                            best = Some((inside[i], self.at(x, y)));
                        }
                    }
                }
                if let Some((d, p)) = best {
                    points.push([p[0], p[1], d]);
                }
            }
        }
        Shown { points, hidden }
    }

    /// Each point's distance (mm) from the nearest point outside `area`, by two passes over the
    /// grid.
    fn inside(&self, area: &[bool]) -> Vec<f64> {
        let [dx, dy] = self.step;
        let dd = dx.hypot(dy);
        let mut d: Vec<f64> = area
            .iter()
            .map(|a| if *a { f64::MAX } else { 0.0 })
            .collect();
        let n = CELLS as isize;
        let mut pass = |order: &mut dyn Iterator<Item = (isize, isize)>, sign: isize| {
            for (x, y) in order {
                let i = (y * n + x) as usize;
                if d[i] == 0.0 {
                    continue;
                }
                for (ox, oy, step) in [(1, 0, dx), (0, 1, dy), (1, 1, dd), (-1, 1, dd)] {
                    let (px, py) = (x - sign * ox, y - sign * oy);
                    // Outside the box is outside the component.
                    let before = if (0..n).contains(&px) && (0..n).contains(&py) {
                        d[(py * n + px) as usize]
                    } else {
                        0.0
                    };
                    d[i] = d[i].min(before + step);
                }
            }
        };
        pass(&mut (0..n).flat_map(|y| (0..n).map(move |x| (x, y))), 1);
        pass(
            &mut (0..n).rev().flat_map(|y| (0..n).rev().map(move |x| (x, y))),
            -1,
        );
        d
    }
}

/// `t` cut to the far side of `depth` (a section's cutting plane), as up to two triangles.
fn beyond(t: [P3; 3], depth: Option<f64>) -> Vec<[P3; 3]> {
    let Some(at) = depth else {
        return vec![t];
    };
    if t.iter().all(|p| p[2] >= at) {
        return vec![t];
    }
    let mut kept: Vec<P3> = Vec::new();
    for k in 0..3 {
        let (a, b) = (t[k], t[(k + 1) % 3]);
        if a[2] >= at {
            kept.push(a);
        }
        if (a[2] >= at) != (b[2] >= at) {
            let s = (at - a[2]) / (b[2] - a[2]);
            let d = sub(b, a);
            kept.push([0, 1, 2].map(|i| a[i] + d[i] * s));
        }
    }
    (1..kept.len().saturating_sub(1))
        .map(|k| [kept[0], kept[k], kept[k + 1]])
        .collect()
}

/// Whether the occurrence at `path` is the component `named`, or under it.
fn is_under(path: &str, named: &str) -> bool {
    path == named
        || path
            .strip_prefix(named)
            .is_some_and(|rest| rest.starts_with('/'))
}

/// How the view poses the assembly: the occurrences an exploded state moves, each with its
/// transform there, and those the view leaves out (with everything under them).
pub struct Pose<'a> {
    pub moved: &'a BTreeMap<String, Value>,
    pub excluded: &'a [String],
}

/// Where a view of the assembly `display` under `axes` shows each component in `paths` (a part's
/// or a sub-assembly's occurrence path). `cut`: a section's cutting plane as a depth along the
/// view (mm); it shows what lies beyond. A path that names nothing with geometry is left out.
pub fn shown(
    display: &Value,
    axes: &Axes,
    cut: Option<f64>,
    paths: &[String],
    pose: &Pose<'_>,
) -> BTreeMap<String, Shown> {
    let data = &display["data"];
    let path_of = |o: &Value| o["path"].as_str().unwrap_or_default().to_owned();
    let occurrences: Vec<&Value> = data["occurrences"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|o| !pose.excluded.iter().any(|x| is_under(&path_of(o), x)))
        .collect();
    let placed = |o: &Value| floats(pose.moved.get(&path_of(o)).unwrap_or(&o["transform"]));
    let prototype =
        |o: &Value| -> Option<&Value> { data["prototypes"].get(o["prototype"].as_u64()? as usize) };
    let project = |t: &[f64], p: P3| -> P3 {
        let w = transform(t, p).map(|x| x * 1000.0);
        [dot(w, axes.u), dot(w, axes.v), dot(w, axes.depth)]
    };
    let triangles = |o: &Value, draw: &mut dyn FnMut([P3; 3])| {
        let Some(proto) = prototype(o).filter(|p| p["shape"] == "mesh") else {
            return;
        };
        let t = placed(o);
        for body in proto["part"]["bodies"].as_array().into_iter().flatten() {
            for face in body["faces"].as_array().into_iter().flatten() {
                let at: Vec<P3> = floats(&face["positions"])
                    .chunks_exact(3)
                    .map(|p| project(&t, [p[0], p[1], p[2]]))
                    .collect();
                for c in floats(&face["triangles"]).chunks_exact(3) {
                    let corner = |k: usize| at.get(c[k] as usize).copied();
                    let (Some(a), Some(b), Some(c)) = (corner(0), corner(1), corner(2)) else {
                        continue;
                    };
                    beyond([a, b, c], cut).into_iter().for_each(&mut *draw);
                }
            }
        }
    };
    type Reach = ([f64; 2], [f64; 2]);
    let grow = |b: &mut Reach, p: P3| {
        for (k, at) in p.into_iter().take(2).enumerate() {
            b.0[k] = b.0[k].min(at);
            b.1[k] = b.1[k].max(at);
        }
    };
    let nothing: Reach = ([f64::MAX; 2], [f64::MIN; 2]);

    let mut sights: Vec<(&String, Sight)> = Vec::new();
    let mut out = BTreeMap::new();
    for path in paths {
        let mut reach = nothing;
        // A component drawn as a box has edges and no faces: a leader ends on an edge.
        let mut edges: Vec<[f64; 3]> = Vec::new();
        for o in occurrences.iter().filter(|o| is_under(&path_of(o), path)) {
            triangles(o, &mut |t| t.iter().for_each(|p| grow(&mut reach, *p)));
            let Some(proto) = prototype(o).filter(|p| p["shape"] == "box") else {
                continue;
            };
            let ends = [
                floats(&proto["bounds"]["min"]),
                floats(&proto["bounds"]["max"]),
            ];
            if ends.iter().any(|e| e.len() < 3) {
                continue;
            }
            let t = placed(o);
            for along in 0..3 {
                for corner in 0..4usize {
                    let mut p = [0.0; 3];
                    p[along] = (ends[0][along] + ends[1][along]) / 2.0;
                    p[(along + 1) % 3] = ends[corner & 1][(along + 1) % 3];
                    p[(along + 2) % 3] = ends[corner >> 1][(along + 2) % 3];
                    let q = project(&t, p);
                    edges.push([q[0], q[1], 0.0]);
                }
            }
        }
        if reach.0[0] < reach.1[0] && reach.0[1] < reach.1[1] {
            sights.push((path, Sight::new(reach)));
        } else if !edges.is_empty() {
            out.insert(
                path.clone(),
                Shown {
                    points: edges,
                    hidden: false,
                },
            );
        }
    }
    if sights.is_empty() {
        return out;
    }
    for o in &occurrences {
        let path = path_of(o);
        // The occurrence's box in the view: one that covers no component asked for is skipped.
        let mut reach = nothing;
        if let Some(bounds) = prototype(o).map(|p| &p["part"]["bounds"]) {
            let (lo, hi) = (floats(&bounds["min"]), floats(&bounds["max"]));
            if lo.len() == 3 && hi.len() == 3 {
                let t = placed(o);
                for k in 0..8 {
                    let p = [0, 1, 2].map(|a| if (k >> a) & 1 == 1 { hi[a] } else { lo[a] });
                    grow(&mut reach, project(&t, p));
                }
            }
        }
        let known = reach.0[0] <= reach.1[0];
        let mut over: Vec<(bool, &mut Sight)> = sights
            .iter_mut()
            .filter(|(_, s)| {
                !known
                    || (0..2).all(|k| {
                        reach.0[k] <= s.lo[k] + s.step[k] * CELLS as f64 && reach.1[k] >= s.lo[k]
                    })
            })
            .map(|(named, s)| (is_under(&path, named), s))
            .collect();
        if over.is_empty() {
            continue;
        }
        triangles(o, &mut |t| {
            for (own, sight) in &mut over {
                sight.draw(t, *own);
            }
        });
    }
    for (path, sight) in sights {
        let shown = sight.shown();
        // A component thinner than the grid in every place covers no grid point.
        if !shown.points.is_empty() {
            out.insert(path.clone(), shown);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hlr::axes;
    use serde_json::json;

    /// Rectangles `[x0, z0, x1, z1]` (mm) in the plane y = `y`, as one part seen from the front.
    fn part(y: f64, rects: &[[f64; 4]]) -> Value {
        let m = |v: f64| v / 1000.0;
        let faces: Vec<Value> = rects
            .iter()
            .map(|[x0, z0, x1, z1]| {
                let p = [[x0, z0], [x1, z0], [x1, z1], [x0, z1]].map(|[x, z]| [m(*x), m(y), m(*z)]);
                json!({ "positions": p.concat(), "triangles": [0, 1, 2, 0, 2, 3] })
            })
            .collect();
        let end = |k: usize, pick: fn(f64, f64) -> f64| {
            m(rects
                .iter()
                .map(|r| pick(r[k], r[k + 2]))
                .reduce(pick)
                .unwrap())
        };
        json!({ "shape": "mesh", "part": {
            "bounds": { "min": [end(0, f64::min), m(y), end(1, f64::min)], "max": [end(0, f64::max), m(y), end(1, f64::max)] },
            "bodies": [{ "faces": faces }],
        } })
    }

    fn assembly(parts: &[(&str, Value)]) -> Value {
        let still = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
        json!({ "kind": "assembly", "data": {
            "prototypes": parts.iter().map(|p| p.1.clone()).collect::<Vec<_>>(),
            "occurrences": parts.iter().enumerate().map(|(i, p)| json!({ "path": p.0, "prototype": i, "transform": still })).collect::<Vec<_>>(),
        } })
    }

    fn seen(display: &Value, cut: Option<f64>, moved: &BTreeMap<String, Value>) -> Shown {
        let pose = Pose {
            moved,
            excluded: &[],
        };
        let paths = ["arm".to_owned()];
        shown(display, &axes("front"), cut, &paths, &pose)
            .remove("arm")
            .expect("the arm has geometry")
    }

    /// An L: its box is 40 x 40, and the box's upper right quarter and more is empty.
    fn arm() -> Value {
        part(0.0, &[[0.0, 0.0, 40.0, 10.0], [0.0, 10.0, 10.0, 40.0]])
    }

    #[test]
    fn points_lie_on_the_part_and_not_in_its_box() {
        let arm = seen(&assembly(&[("arm", arm())]), None, &BTreeMap::new());
        assert!(!arm.hidden);
        assert!(arm.points.len() > 20, "{}", arm.points.len());
        for [u, v, inside] in &arm.points {
            assert!(*u < 10.0 || *v < 10.0, "({u}, {v}) is off the part");
            assert!(
                *inside > 0.0 && *inside < 7.5,
                "{inside} mm inside a 10 mm leg"
            );
        }
    }

    #[test]
    fn a_part_in_front_hides_what_it_covers() {
        // The view looks along +y: a cover at y = -5 is in front.
        let cover = |x1: f64| part(-5.0, &[[-1.0, -1.0, x1, 41.0]]);
        let half = assembly(&[("arm", arm()), ("cover", cover(20.0))]);
        let half = seen(&half, None, &BTreeMap::new());
        assert!(!half.hidden);
        assert!(half.points.iter().all(|p| p[0] > 20.0), "{:?}", half.points);

        let whole = assembly(&[("arm", arm()), ("cover", cover(41.0))]);
        let covered = seen(&whole, None, &BTreeMap::new());
        assert!(covered.hidden && !covered.points.is_empty());
        // A section behind the cover, and an exploded state that takes it away, show the arm.
        assert!(!seen(&whole, Some(-1.0), &BTreeMap::new()).hidden);
        let away = json!([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.1, 0.0, 0.0]);
        assert!(!seen(&whole, None, &[("cover".to_owned(), away)].into()).hidden);
    }

    #[test]
    fn a_sub_assembly_shows_where_the_parts_under_it_do() {
        let display = assembly(&[
            ("arm/tip", part(0.0, &[[30.0, 0.0, 40.0, 10.0]])),
            ("arm_2", part(0.0, &[[0.0, 0.0, 10.0, 10.0]])),
        ]);
        let arm = seen(&display, None, &BTreeMap::new());
        assert!(arm.points.iter().all(|p| p[0] > 30.0), "{:?}", arm.points);
    }
}
