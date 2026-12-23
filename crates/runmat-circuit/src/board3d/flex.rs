//! The 3D view of a board with regions or flex statements, flat or folded.
//!
//! Every shape is drawn on the flat pattern, cut at the edges of the cells of [`LocalBoard`]
//! and carried to the pose, so artwork stays on the board round a bend. A curved strip is drawn
//! in slices of at most [`SLICE`] degrees; the slices are display only, and the exact solid
//! doesn't read them.

use super::*;
use crate::flex::pose::Place;
use crate::flex::FlexModel;
use crate::geom::poly::PolySet;
use crate::layout::{Layer, Track, Via};

/// The body a piece of artwork joins, and its color.
type Paint = (&'static str, [f64; 4]);

/// The most a strip turns in one drawn slice, degrees.
const SLICE: f64 = 5.0;

/// The corners of a flat trapezoid, in order round it.
type Quad = [(f64, f64); 4];

/// `set` cut into trapezoids between lines at right angles to `dir` (a unit vector), and at
/// each of `cuts` (distances along `dir`, mm).
pub(super) fn trapezoids(set: &PolySet, dir: (f64, f64), cuts: &[f64]) -> Vec<Quad> {
    // Along `dir`, then across it.
    let turn = |p: (f64, f64)| (p.0 * dir.0 + p.1 * dir.1, p.1 * dir.0 - p.0 * dir.1);
    let back = |s: f64, w: f64| (s * dir.0 - w * dir.1, s * dir.1 + w * dir.0);
    let rings: Vec<Vec<(f64, f64)>> = set
        .rings()
        .iter()
        .map(|r| ring_mm(r).into_iter().map(turn).collect())
        .collect();
    let edges: Vec<((f64, f64), (f64, f64))> = rings
        .iter()
        .flat_map(|r| (0..r.len()).map(move |i| (r[i], r[(i + 1) % r.len()])))
        .map(|(a, b)| if a.0 <= b.0 { (a, b) } else { (b, a) })
        .collect();
    let mut at: Vec<f64> = rings.iter().flatten().map(|p| p.0).collect();
    let (lo, hi) = at
        .iter()
        .fold((f64::MAX, f64::MIN), |(l, h), s| (l.min(*s), h.max(*s)));
    at.extend(cuts.iter().filter(|c| **c > lo && **c < hi));
    at.sort_by(f64::total_cmp);
    at.dedup_by(|a, b| (*a - *b).abs() < 1e-7);
    let mut out = Vec::new();
    for w in at.windows(2) {
        let (s0, s1) = (w[0], w[1]);
        let mid = (s0 + s1) / 2.0;
        let across = |(a, b): &((f64, f64), (f64, f64)), s: f64| {
            a.1 + (b.1 - a.1) * ((s - a.0) / (b.0 - a.0)).clamp(0.0, 1.0)
        };
        let mut hit: Vec<_> = edges
            .iter()
            .filter(|(a, b)| a.0 < mid && b.0 > mid)
            .collect();
        hit.sort_by(|a, b| across(a, mid).total_cmp(&across(b, mid)));
        for pair in hit.chunks_exact(2) {
            let (l, r) = (pair[0], pair[1]);
            out.push([
                back(s0, across(l, s0)),
                back(s1, across(l, s1)),
                back(s1, across(r, s1)),
                back(s0, across(r, s0)),
            ]);
        }
    }
    out
}

/// What the board's own surface is referenced by on a place: `bend:lift` on a bend, `board:0` on
/// a rigid part. A folding check colors the part it names.
pub fn part_id(board: &Board, place: Place) -> String {
    match place {
        Place::Island(k) => format!("board:{k}"),
        Place::Strip { bend, .. } => format!("bend:{}", board.flex.bends[bend].name),
    }
}

struct View<'a> {
    local: LocalBoard<'a>,
    /// Per bend: the direction across its line and the slice boundaries along it (mm).
    slices: Vec<((f64, f64), Vec<f64>)>,
}

impl View<'_> {
    fn grid(&self, place: Place) -> ((f64, f64), &[f64]) {
        match place {
            Place::Island(_) => ((0.0, 1.0), &[]),
            Place::Strip { bend, .. } => {
                let (dir, cuts) = &self.slices[bend];
                (*dir, cuts)
            }
        }
    }
    fn vertex(&self, mesh: &mut Mesh, place: Place, p: (f64, f64), z: f64) -> u32 {
        let q = self.local.apply(place, [p.0, p.1, z]);
        mesh.vertex(q[0], q[1], q[2])
    }
    /// A flat shape of one place at height `z`, facing out.
    fn sheet(&self, mesh: &mut Mesh, place: Place, shape: &PolySet, z: f64, down: bool) {
        let (dir, cuts) = self.grid(place);
        for q in trapezoids(shape, dir, cuts) {
            let v = q.map(|p| self.vertex(mesh, place, p, z));
            let flip = (signed_area(&q) < 0.0) != down;
            mesh.tri(v[0], v[1], v[2], flip);
            mesh.tri(v[0], v[2], v[3], flip);
        }
    }
    /// The edges of a shape from `z0` up to `z1`.
    fn walls(&self, mesh: &mut Mesh, place: Place, shape: &PolySet, z0: f64, z1: f64) {
        let (dir, cuts) = self.grid(place);
        for p in &shape.polys {
            for (hole, ring) in p.rings().enumerate() {
                let ring = ring_mm(ring);
                let flip = (signed_area(&ring) < 0.0) != (hole > 0);
                for i in 0..ring.len() {
                    let (a, b) = (ring[i], ring[(i + 1) % ring.len()]);
                    let along = |p: (f64, f64)| p.0 * dir.0 + p.1 * dir.1;
                    let (sa, sb) = (along(a), along(b));
                    let mut at: Vec<f64> = cuts
                        .iter()
                        .map(|c| (c - sa) / (sb - sa))
                        .filter(|t| t.is_finite() && *t > 1e-6 && *t < 1.0 - 1e-6)
                        .collect();
                    at.extend([0.0, 1.0]);
                    at.sort_by(f64::total_cmp);
                    let point = |t: f64| (a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t);
                    for w in at.windows(2) {
                        let (p, q) = (point(w[0]), point(w[1]));
                        let v = [(p, z0), (q, z0), (q, z1), (p, z1)]
                            .map(|(p, z)| self.vertex(mesh, place, p, z));
                        mesh.tri(v[0], v[1], v[2], flip);
                        mesh.tri(v[0], v[2], v[3], flip);
                    }
                }
            }
        }
    }
    /// Artwork `lift` above the outer face of `side`: `pick` names the body and colour it
    /// takes on each cell, or leaves the cell out.
    fn art(
        &self,
        m: &mut Model,
        shape: &PolySet,
        side: Side,
        lift: f64,
        pick: &dyn Fn(&Cell) -> Option<Paint>,
    ) {
        let up = side == Side::Top;
        let bb = shape.bbox();
        for c in &self.local.cells {
            if !bb.intersects(&c.outline.bbox()) {
                continue;
            }
            let Some((name, color)) = pick(c) else {
                continue;
            };
            let part = shape.intersection(&c.outline);
            if !part.is_empty() {
                let z = if up { c.z1 + lift } else { c.z0 - lift };
                self.sheet(m.mesh(name, color), c.place, &part, z, !up);
            }
        }
    }
}

pub(super) fn filled(prims: &[Prim]) -> PolySet {
    PolySet::from_rings(prims.iter().flat_map(|p| p.outline(0, TOL)).collect())
}

fn under(film: bool, regional: bool) -> (&'static str, [f64; 4]) {
    if film || !regional {
        ("Copper under coverlay", colors::COPPER_UNDER_COVERLAY)
    } else {
        ("Copper", colors::COPPER_UNDER_MASK)
    }
}

pub(super) fn model(board: &Board, request: &PoseRequest) -> Result<BoardModel, String> {
    let flex = FlexModel::of(board);
    let local = LocalBoard::of(board, &flex, request)?;
    let slices = flex
        .folds
        .strips
        .iter()
        .zip(&board.flex.bends)
        .enumerate()
        .map(|(k, (s, b))| {
            let Some(s) = s else {
                return ((0.0, 1.0), Vec::new());
            };
            let n = (local.pose.angle(k).abs() / SLICE).ceil().max(1.0) as usize;
            let (l, a) = (s.length * 1e-6, mm2(b.a));
            let mid = a.0 * s.across.0 + a.1 * s.across.1;
            let cuts = (1..n).map(|i| mid + l * (i as f64 / n as f64 - 0.5));
            (s.across, cuts.collect())
        })
        .collect();
    let v = View { local, slices };
    let mut m = Model {
        meshes: BTreeMap::new(),
        owner: String::new(),
    };
    let areas = &flex.construction.areas;
    for c in &v.local.cells {
        let flexible = areas[c.area].stackup.flexible;
        m.owner = part_id(board, c.place);
        for (k, z) in [(0, c.z1), (1, c.z0)] {
            let (name, color) = if c.film[k] {
                ("Coverlay", colors::COVERLAY)
            } else if flexible {
                ("Base film", colors::POLYIMIDE)
            } else {
                ("Solder mask", colors::MASK)
            };
            v.sheet(m.mesh(name, color), c.place, &c.outline, z, k == 1);
        }
        let (name, color) = if flexible {
            ("Flex edge", colors::POLYIMIDE)
        } else {
            ("Board edge", colors::SUBSTRATE)
        };
        v.walls(m.mesh(name, color), c.place, &c.outline, c.z0, c.z1);
    }
    m.owner.clear();
    for b in &v.local.backings {
        let s = &board.flex.stiffeners[b.stiffener];
        m.owner = ItemRef::stiffener(s).to_string();
        let (name, color) = match (b.adhesive, s.plate.as_ref()) {
            (true, _) | (_, None) => ("Adhesive", colors::ADHESIVE),
            (_, Some(p)) if p.material.conductivity > 0.0 => ("Metal stiffeners", colors::METAL),
            _ => ("Stiffeners", colors::SUBSTRATE),
        };
        let mesh = m.mesh(name, color);
        v.sheet(mesh, b.place, &b.outline, b.z1, false);
        v.sheet(mesh, b.place, &b.outline, b.z0, true);
        v.walls(mesh, b.place, &b.outline, b.z0, b.z1);
    }
    m.owner.clear();
    copper(board, &v, &mut m);
    silkscreen(board, &v, &mut m);
    components(board, &v, &mut m);
    let bodies = m.bodies();
    let mut bounds = Bounds3d {
        min: [f64::MAX; 3],
        max: [f64::MIN; 3],
    };
    for p in bodies
        .iter()
        .flat_map(|b| &b.faces)
        .flat_map(|f| f.positions.chunks_exact(3))
    {
        for (k, &v) in p.iter().enumerate() {
            bounds.min[k] = bounds.min[k].min(v);
            bounds.max[k] = bounds.max[k].max(v);
        }
    }
    Ok(BoardModel { bodies, bounds })
}

fn copper(board: &Board, v: &View, m: &mut Model) {
    let on = |c: &Cell, side: Side, has: &dyn Fn(CopperIndex) -> bool| {
        v.local.open_foil(c, side).is_some_and(has)
    };
    let film = |c: &Cell, side: Side| c.film[usize::from(side == Side::Bottom)];
    let flexible = |c: &Cell| v.local.flex.construction.areas[c.area].stackup.flexible;
    let sides = [Side::Top, Side::Bottom];
    let draw_track = |m: &mut Model, t: &Track| {
        let shape = filled(&t.prims());
        for side in sides {
            v.art(m, &shape, side, MASK_T * 0.5, &|c| {
                on(c, side, &|l| l == t.layer).then(|| under(film(c, side), !flexible(c)))
            });
        }
    };
    let draw_via = |m: &mut Model, x: &Via| {
        let ring = filled(&[Prim::circle(x.at, x.diameter / 2)]);
        let hole = filled(&[Prim::circle(x.at, x.drill / 2)]);
        for side in sides {
            let there = |c: &Cell| on(c, side, &|l| (x.from..=x.to).contains(&l));
            v.art(m, &ring, side, MASK_T * 0.6, &|c| {
                there(c).then(|| under(film(c, side), !flexible(c)))
            });
            v.art(m, &hole, side, MASK_T * 0.7, &|c| {
                there(c).then_some(("Drills", colors::DRILL))
            });
        }
    };
    for t in board.tracks.values() {
        m.owner = net_owner(board, t.net);
        draw_track(m, t);
    }
    for x in board.vias.values() {
        m.owner = net_owner(board, x.net);
        draw_via(m, x);
    }
    let n = board.copper_count();
    for f in board.footprints.values() {
        m.owner = ItemRef::Component(f.reference.clone()).to_string();
        for p in f.pads(n) {
            let land = filled(std::slice::from_ref(&p.prim));
            let hole = p.drill.map(|d| filled(&[Prim::circle(p.center, d / 2)]));
            for side in sides {
                v.art(m, &land, side, MASK_T * 1.1, &|c| {
                    let there = on(c, side, &|l| p.layers.contains(&l));
                    there.then(|| match film(c, side) {
                        true => under(true, !flexible(c)),
                        false => ("Pads", colors::FINISH),
                    })
                });
                if let Some(hole) = &hole {
                    let drills = Some(("Drills", colors::DRILL));
                    v.art(m, hole, side, MASK_T * 1.2, &|_| drills);
                }
            }
        }
    }
    m.owner.clear();
}

fn silkscreen(board: &Board, v: &View, m: &mut Model) {
    let mut ink = |points: &[[f64; 2]], width: f64, side: Side| {
        let w = Point::from_f(width.max(0.05) * 1e6, 0.0).x;
        let at = |q: &[f64; 2]| Point::from_f(q[0] * 1e6, q[1] * 1e6);
        let prims: Vec<Prim> = match points {
            [one] => vec![Prim::circle(at(one), w / 2)],
            _ => points
                .windows(2)
                .map(|s| Prim::segment(at(&s[0]), at(&s[1]), w))
                .collect(),
        };
        let silk = Some(("Silkscreen", colors::SILK));
        v.art(m, &filled(&prims), side, MASK_T + SILK_T, &|_| silk);
    };
    let mut text = |s: &str, at: Point, size, angle, width, side: Side| {
        for line in crate::font::strokes(s, at, size, angle, side == Side::Bottom) {
            let pts: Vec<[f64; 2]> = line.iter().map(|p| [to_mm(p.x), to_mm(p.y)]).collect();
            ink(&pts, to_mm(width), side);
        }
    };
    let designators = crate::designators::designators(board);
    for f in board.footprints.values() {
        if let Some(d) = designators.get(&f.id) {
            let width = crate::font::default_thickness(d.size);
            text(&f.reference, d.at, d.size, 0.0, width, f.side);
        }
    }
    for t in board.texts.values() {
        if let Layer::Silk(side) = t.layer {
            text(&t.text, t.at, t.size, t.angle, t.thickness, side);
        }
    }
    for f in board.footprints.values() {
        for s in &crate::display::footprint(f).silkscreen {
            ink(&s.points, s.width_mm, f.side);
        }
    }
}

/// Bodies, terminals and leads: rigid, so each is drawn flat and carried by the frame of the
/// board under it.
fn components(board: &Board, v: &View, m: &mut Model) {
    let n = board.copper_count();
    for f in board.footprints.values() {
        let owner = ItemRef::Component(f.reference.clone()).to_string();
        let mut own = Model {
            meshes: BTreeMap::new(),
            owner: owner.clone(),
        };
        component(&mut own, f, n, &v.local.seat(f));
        let (r, t) = v.local.frame(v.local.footprint_place(f), mm2(f.at));
        m.owner = owner;
        for (name, (meshes, color)) in own.meshes {
            for mesh in meshes.into_values() {
                let into = m.mesh(name, color);
                let base = (into.positions.len() / 3) as u32;
                for p in mesh.positions.chunks_exact(3) {
                    let q: [f64; 3] = std::array::from_fn(|k| {
                        r[k][0] * p[0] + r[k][1] * p[1] + r[k][2] * p[2] + t[k]
                    });
                    into.positions.extend(q);
                }
                into.triangles
                    .extend(mesh.triangles.iter().map(|i| i + base));
            }
        }
    }
    m.owner.clear();
}
