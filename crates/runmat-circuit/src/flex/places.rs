//! The parts of the board that rules tell apart: `:in-region(tail)` and `:in-bend(fold)`.
//!
//! Each construction area is one place, cut further by the bends that cross it. Places never
//! overlap and together cover the board, so every point has one set of rules. A piece of
//! copper that passes through several places takes each place's rules for the copper there.

use super::construction::{polygon_set, Construction};
use super::cover::Covering;
use super::fold::Folds;
use crate::geom::poly::{PolySet, Ring};
use crate::geom::shape::Prim;
use crate::geom::{Point, Rect, ARC_TOL};
use crate::layout::{Board, Zone};

#[derive(Clone, Debug)]
pub struct Place {
    /// The region's name, or the primary stackup's on the rest of the board.
    pub region: String,
    /// The bends whose curved strip covers it.
    pub bends: Vec<String>,
    pub area: PolySet,
    bbox: Rect,
    shape: Prim,
}

#[derive(Clone, Debug, Default)]
pub struct Places {
    pub places: Vec<Place>,
}

impl Places {
    pub fn of(board: &Board, c: &Construction) -> Places {
        let folds = Folds::of(board, c, &Covering::of(board, c, &[]));
        let mut out: Vec<(String, Vec<String>, PolySet)> = c
            .areas
            .iter()
            .map(|a| (a.name.clone(), Vec::new(), a.outline.clone()))
            .collect();
        for (b, s) in board.flex.bends.iter().zip(&folds.strips) {
            let Some(s) = s else { continue };
            let mut next = Vec::new();
            for (region, bends, area) in out {
                let within = area.intersection(&s.area);
                if within.is_empty() {
                    next.push((region, bends, area));
                    continue;
                }
                let rest = area.difference(&s.area);
                let mut inner = bends.clone();
                inner.push(b.name.clone());
                next.push((region.clone(), inner, within));
                if !rest.is_empty() {
                    next.push((region, bends, rest));
                }
            }
            out = next;
        }
        Places {
            places: out
                .into_iter()
                .map(|(region, bends, area)| Place {
                    region,
                    bends,
                    bbox: area.bbox(),
                    shape: Prim::polygon(area.rings()),
                    area,
                })
                .collect(),
        }
    }

    /// The places `prims` have copper in.
    pub fn touched(&self, prims: &[Prim]) -> Vec<usize> {
        self.pick(|p| prims.iter().any(|x| overlaps(x, &p.shape, &p.area)))
    }
    /// The places a pour's outline reaches into.
    pub fn of_zone(&self, z: &Zone) -> Vec<usize> {
        let outline = polygon_set(&z.outline);
        self.pick(|p| !p.area.intersection(&outline).is_empty())
    }
    /// The places within a box.
    pub fn near(&self, r: &Rect) -> Vec<usize> {
        self.pick(|p| p.bbox.intersects(r))
    }
    /// The place at a point; on a seam, the first.
    pub fn at(&self, at: Point) -> Option<usize> {
        self.places
            .iter()
            .position(|p| p.bbox.contains(at) && p.area.contains(at) != Some(false))
    }
    fn pick(&self, f: impl Fn(&Place) -> bool) -> Vec<usize> {
        (0..self.places.len())
            .filter(|k| f(&self.places[*k]))
            .collect()
    }

    /// The segment `a`–`b` cut where it crosses from one place to another.
    pub fn pieces(&self, a: Point, b: Point) -> Vec<(usize, Point, Point)> {
        let (d, whole) = ((b - a).to_f(), Rect::from_points([a, b]));
        let mut cuts = vec![0.0, 1.0];
        for p in self.places.iter().filter(|p| p.bbox.intersects(&whole)) {
            for ring in p.area.rings() {
                for (k, &c) in ring.iter().enumerate() {
                    let e = (ring[(k + 1) % ring.len()] - c).to_f();
                    let cross = d.0 * e.1 - d.1 * e.0;
                    if cross == 0.0 {
                        continue;
                    }
                    let w = (c - a).to_f();
                    let (t, u) = (
                        (w.0 * e.1 - w.1 * e.0) / cross,
                        (w.0 * d.1 - w.1 * d.0) / cross,
                    );
                    if t > 0.0 && t < 1.0 && (0.0..=1.0).contains(&u) {
                        cuts.push(t);
                    }
                }
            }
        }
        cuts.sort_by(f64::total_cmp);
        let at = |t: f64| Point::from_f(a.x as f64 + d.0 * t, a.y as f64 + d.1 * t);
        cuts.windows(2)
            .filter(|w| w[1] > w[0])
            .filter_map(|w| Some((self.at(at((w[0] + w[1]) / 2.0))?, at(w[0]), at(w[1]))))
            .collect()
    }

    /// The part of `prim` in place `k`; the primitive itself when all of it is there.
    pub fn part(&self, k: usize, prim: &Prim) -> Option<Prim> {
        let whole = PolySet::from_rings(prim.outline(0, ARC_TOL));
        let part = whole.intersection(&self.places[k].area);
        if part.is_empty() {
            None
        } else if whole.difference(&self.places[k].area).is_empty() {
            Some(prim.clone())
        } else {
            Some(Prim::polygon(part.rings()))
        }
    }
}

/// Whether `prim` has area in common with `area` (whose rings `shape` holds). Touching isn't
/// overlapping. Round primitives are measured exactly; a polygon by its common area.
pub fn overlaps(prim: &Prim, shape: &Prim, area: &PolySet) -> bool {
    if !prim.bbox().intersects(&shape.bbox()) {
        return false;
    }
    let gap = prim.gap(shape).round() as i64;
    match prim.radius {
        0 => gap <= 0 && !common(prim, area).is_empty(),
        _ => gap < 0,
    }
}

/// The part of `prim` in `area`, without slivers of coordinate rounding.
pub fn common(prim: &Prim, area: &PolySet) -> PolySet {
    let rings: Vec<Ring> = prim.outline(0, ARC_TOL);
    let part = PolySet::from_rings(rings).intersection(area);
    PolySet {
        polys: part
            .polys
            .into_iter()
            .filter(|p| {
                let one = PolySet {
                    polys: vec![p.clone()],
                };
                super::construction::wider_than(&one, 2)
            })
            .collect(),
    }
}
