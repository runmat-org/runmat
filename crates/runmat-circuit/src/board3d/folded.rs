//! A board with regions or flex statements as exact solids, flat or folded: what a fit check
//! measures and what a STEP file holds.
//!
//! Each slab of [`LocalBoard`] is one or more [`BoardPiece`]s in the folded board's frame
//! (mm). On a rigid island, or a strip that lies flat, a piece is a prism of the slab's
//! outline. Round a bend it is a sector turned about the bend's own axis, so its thickness and
//! its curvature are exact. A sector's sides run at right angles to the bend line; where the
//! board's edge crosses a bend at a slant it is followed in steps that reach at most
//! [`STEP_OUT`] past the edge and never fall short of it, so a check doesn't miss a contact.

use super::flex::trapezoids;
use super::skin::{Skin, SkinLayers};
use super::solid::hole_rings;
use super::{colors, flat_ring, LocalBoard, PlacedModel};
use crate::flex::pose::{Place, PoseRequest};
use crate::flex::FlexModel;
use crate::geom::poly::{PolySet, Ring};
use crate::item_ref::ItemRef;
use crate::layout::Board;

/// How far past a slanted edge a sector may reach, mm.
pub const STEP_OUT: f64 = 0.05;

/// The steps a slanted copper edge is followed in round a bend, mm. They lie half to each side
/// of the edge, so tracks keep their width and their spacing.
const COPPER_STEP: f64 = 0.02;

/// How a sector follows an edge that crosses a bend at a slant.
#[derive(Clone, Copy, PartialEq)]
enum Slant {
    /// Never short of the edge.
    Over,
    /// Half to each side of it.
    Across,
}

/// Shorter than this along or across a bend is rounding, mm.
const NOTHING: f64 = 1e-5;

/// A plane in the folded board's frame, mm: its normal is `x × y`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PieceFrame {
    pub origin: [f64; 3],
    pub x: [f64; 3],
    pub y: [f64; 3],
}

#[derive(Clone, Debug, PartialEq)]
pub enum PieceShape {
    /// Loops in the frame (the outer ring, then its holes), `height` along its normal.
    Prism {
        frame: PieceFrame,
        loops: Vec<Vec<(f64, f64)>>,
        height: f64,
    },
    /// A ring in the frame turned about an axis by `angle` radians, right-handed.
    Sector {
        frame: PieceFrame,
        ring: Vec<(f64, f64)>,
        point: [f64; 3],
        axis: [f64; 3],
        angle: f64,
    },
}

/// One solid of a flex board.
#[derive(Clone, Debug, PartialEq)]
pub struct BoardPiece {
    /// What it is a piece of: `board`, an outer layer of it (`copper F.Cu`, `coverlay top`,
    /// `solder mask top`), or a design reference (`stiffener:st1`, `component:U1`).
    pub reference: String,
    /// The rigid part or the bend of the board it is on.
    pub place: Place,
    pub color: [f64; 4],
    pub shape: PieceShape,
    /// The package's 3D model that stands in for a component's body, placed on the folded board.
    pub model: Option<PlacedModel>,
}

type V3 = [f64; 3];

fn add(a: V3, b: V3, k: f64) -> V3 {
    std::array::from_fn(|i| a[i] + b[i] * k)
}
fn dot(a: V3, b: V3) -> f64 {
    (0..3).map(|i| a[i] * b[i]).sum()
}
fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn turned(r: &[V3; 3], v: V3) -> V3 {
    std::array::from_fn(|i| dot(r[i], v))
}
fn moved((r, t): &([V3; 3], V3), p: V3) -> V3 {
    add(turned(r, p), *t, 1.0)
}

impl PieceFrame {
    pub fn normal(&self) -> V3 {
        cross(self.x, self.y)
    }
    fn at(&self, p: (f64, f64)) -> V3 {
        add(add(self.origin, self.x, p.0), self.y, p.1)
    }
    /// The plane `z` of the flat pattern, carried by a motion.
    fn level(m: &([V3; 3], V3), z: f64) -> PieceFrame {
        PieceFrame {
            origin: moved(m, [0.0, 0.0, z]),
            x: turned(&m.0, [1.0, 0.0, 0.0]),
            y: turned(&m.0, [0.0, 1.0, 0.0]),
        }
    }
}

impl BoardPiece {
    /// A box that holds the piece, mm.
    pub fn bounds(&self) -> (V3, V3) {
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        let mut grow = |p: V3, by: f64| {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k] - by);
                hi[k] = hi[k].max(p[k] + by);
            }
        };
        match &self.shape {
            PieceShape::Prism {
                frame,
                loops,
                height,
            } => {
                let up = frame.normal();
                for p in loops.first().into_iter().flatten() {
                    let p = frame.at(*p);
                    grow(p, 0.0);
                    grow(add(p, up, *height), 0.0);
                }
            }
            PieceShape::Sector {
                frame,
                ring,
                point,
                axis,
                angle,
            } => {
                let n = (angle.abs() / 0.1).ceil().max(1.0);
                for p in ring {
                    let from = add(frame.at(*p), *point, -1.0);
                    let on = dot(from, *axis);
                    let out = add(from, *axis, -on);
                    let side = cross(*axis, out);
                    let r = dot(out, out).sqrt();
                    // Between samples the arc bulges past the points by this much.
                    let bulge = r * (1.0 - (angle / n / 2.0).cos());
                    for i in 0..=n as usize {
                        let (s, c) = (angle * i as f64 / n).sin_cos();
                        let q = add(add(add(*point, *axis, on), out, c), side, s);
                        grow(q, bulge);
                    }
                }
            }
        }
        (lo, hi)
    }

    /// Its volume, mm³.
    pub fn volume(&self) -> f64 {
        let area = |r: &[(f64, f64)]| super::signed_area(r).abs();
        match &self.shape {
            PieceShape::Prism { loops, height, .. } => {
                let holes: f64 = loops.iter().skip(1).map(|r| area(r)).sum();
                (loops.first().map_or(0.0, |r| area(r)) - holes) * height
            }
            // The rings are rectangles, so the centroid is the corners' mean.
            PieceShape::Sector {
                frame,
                ring,
                point,
                axis,
                angle,
            } => {
                let n = ring.len() as f64;
                let mid = ring
                    .iter()
                    .fold((0.0, 0.0), |m, p| (m.0 + p.0 / n, m.1 + p.1 / n));
                let from = add(frame.at(mid), *point, -1.0);
                let out = add(from, *axis, -dot(from, *axis));
                area(ring) * dot(out, out).sqrt() * angle.abs()
            }
        }
    }
}

/// The solids of `outline` of the flat pattern on `place`, from height `z0` to `z1`.
fn shapes(
    local: &LocalBoard,
    place: Place,
    outline: &PolySet,
    (z0, z1): (f64, f64),
    slanted: Slant,
) -> Vec<PieceShape> {
    let Some((centre, rho, dir)) = local.curve(place) else {
        return outline
            .polys
            .iter()
            .map(|p| PieceShape::Prism {
                frame: PieceFrame::level(&local.frame(place, (0.0, 0.0)), z0),
                loops: p.rings().map(|r| flat_ring(r)).collect(),
                height: z1 - z0,
            })
            .collect();
    };
    let across = (-dir.1, dir.0);
    let coords = |p: (f64, f64)| (p.0 * dir.0 + p.1 * dir.1, p.0 * across.0 + p.1 * across.1);
    // Stretches along the bend's turn, with the board's sides at both ends of each.
    let mut runs: Vec<[(f64, f64); 4]> = Vec::new();
    for q in trapezoids(outline, dir, &[]) {
        let q = q.map(coords);
        if q[1].0 - q[0].0 < NOTHING {
            continue;
        }
        let same = |a: (f64, f64), b: (f64, f64)| {
            (a.0 - b.0).abs() < 2.0 * NOTHING && (a.1 - b.1).abs() < NOTHING
        };
        let square = |r: &[(f64, f64); 4]| {
            (r[0].1 - r[1].1).abs() < NOTHING && (r[2].1 - r[3].1).abs() < NOTHING
        };
        let before = runs
            .iter_mut()
            .find(|r| square(r) && square(&q) && same(r[1], q[0]) && same(r[2], q[3]));
        match before {
            Some(r) => (r[1], r[2]) = (q[1], q[2]),
            None => runs.push(q),
        }
    }
    let mut out = Vec::new();
    for [l0, l1, r1, r0] in runs {
        let slant = (l1.1 - l0.1).abs().max((r1.1 - r0.1).abs());
        let n = if slant < NOTHING {
            1
        } else {
            let step = match slanted {
                Slant::Over => STEP_OUT,
                Slant::Across => COPPER_STEP,
            };
            (slant / step).ceil() as usize
        };
        for i in 0..n {
            let (a, b) = (i as f64 / n as f64, (i + 1) as f64 / n as f64);
            let mix = |p: (f64, f64), q: (f64, f64), t: f64| p.1 + (q.1 - p.1) * t;
            let (w0, w1) = match slanted {
                Slant::Over => (
                    mix(l0, l1, a).min(mix(l0, l1, b)),
                    mix(r0, r1, a).max(mix(r0, r1, b)),
                ),
                Slant::Across => (mix(l0, l1, (a + b) / 2.0), mix(r0, r1, (a + b) / 2.0)),
            };
            if w1 - w0 < NOTHING {
                continue;
            }
            let s = l0.0 + (l1.0 - l0.0) * a;
            let from = (s * dir.0, s * dir.1);
            let m = local.frame(place, from);
            let angle = (l1.0 - l0.0) * (b - a) / rho;
            // The section across the bend: `x` along the bend line, `y` up.
            out.push(PieceShape::Sector {
                frame: PieceFrame {
                    origin: moved(&m, [from.0, from.1, 0.0]),
                    x: turned(&m.0, [across.0, across.1, 0.0]),
                    y: turned(&m.0, [0.0, 0.0, 1.0]),
                },
                ring: vec![(w0, z0), (w1, z0), (w1, z1), (w0, z1)],
                point: moved(&m, [from.0, from.1, centre]),
                // Turns the direction along the strip toward the board's up side.
                axis: turned(&m.0, [dir.1, -dir.0, 0.0]),
                angle,
            });
        }
    }
    out
}

/// The board in `pose` as exact solids, or why it can't fold into it. Its drilled footprint
/// holes are cut; vias are left in, as [`super::board_solid`] leaves them.
pub fn folded_solid(board: &Board, pose: &PoseRequest) -> Result<Vec<BoardPiece>, String> {
    let flex = FlexModel::of(board);
    let local = LocalBoard::of(board, &flex, pose)?;
    Ok(pieces(&local, &|_| true))
}

/// [`folded_solid`] with outer layers as pieces of their own: `copper <foil>`, `coverlay <side>`
/// and `solder mask <side>`, each at its height in the stack. What is left of a slab is `board`.
pub fn folded_layers(
    board: &Board,
    pose: &PoseRequest,
    layers: SkinLayers,
) -> Result<Vec<BoardPiece>, String> {
    let flex = FlexModel::of(board);
    let local = LocalBoard::of(board, &flex, pose)?;
    let skin = Skin::of(&local, layers);
    Ok(pieces_with(&local, &|_| true, &skin))
}

/// The solids of the places `on` picks.
pub(super) fn pieces(local: &LocalBoard, on: &dyn Fn(Place) -> bool) -> Vec<BoardPiece> {
    pieces_with(local, on, &Skin::of(local, SkinLayers::default()))
}

fn pieces_with(local: &LocalBoard, on: &dyn Fn(Place) -> bool, skin: &Skin) -> Vec<BoardPiece> {
    let (board, flex) = (local.board, local.flex);
    let holes: Vec<Ring> = hole_rings(board);
    let holes = (!holes.is_empty()).then(|| PolySet::from_rings(holes));
    let drilled = |p: &PolySet| match &holes {
        Some(h) if h.bbox().intersects(&p.bbox()) => p.difference(h),
        _ => p.clone(),
    };
    let mut out = Vec::new();
    let mut push = |reference: &str, place, color, shapes: Vec<PieceShape>| {
        out.extend(shapes.into_iter().map(|shape| BoardPiece {
            reference: reference.to_owned(),
            place,
            color,
            shape,
            model: None,
        }));
    };
    for c in local.cells.iter().filter(|c| on(c.place)) {
        let flexible = flex.construction.areas[c.area].stackup.flexible;
        let color = if flexible {
            colors::POLYIMIDE
        } else {
            colors::SUBSTRATE
        };
        for s in skin.slabs(local, c, color) {
            let slanted = match s.reference.starts_with("copper ") {
                true => Slant::Across,
                false => Slant::Over,
            };
            push(
                &s.reference,
                c.place,
                s.color,
                shapes(local, c.place, &drilled(&s.outline), (s.z0, s.z1), slanted),
            );
        }
    }
    for b in local.backings.iter().filter(|b| on(b.place)) {
        let s = &board.flex.stiffeners[b.stiffener];
        let color = match &s.plate {
            Some(p) if !b.adhesive && p.material.conductivity > 0.0 => colors::METAL,
            Some(_) if !b.adhesive => colors::SUBSTRATE,
            _ => colors::ADHESIVE,
        };
        let outline = drilled(&b.outline);
        push(
            &ItemRef::stiffener(s).to_string(),
            b.place,
            color,
            shapes(local, b.place, &outline, (b.z0, b.z1), Slant::Over),
        );
    }
    for (body, place, m) in local.bodies() {
        if !on(place) {
            continue;
        }
        out.push(BoardPiece {
            reference: body.reference,
            place,
            color: body.color,
            shape: PieceShape::Prism {
                frame: PieceFrame::level(&m, body.z0),
                loops: vec![body.ring],
                height: body.z1 - body.z0,
            },
            model: body.model.map(|p| PlacedModel {
                rotation: std::array::from_fn(|i| {
                    std::array::from_fn(|j| (0..3).map(|k| m.0[i][k] * p.rotation[k][j]).sum())
                }),
                translation: moved(&m, p.translation),
                ..p
            }),
        });
    }
    out
}
