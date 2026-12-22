//! Coverlay, stiffener and tape checks.
//!
//! | Code | Checks |
//! |---|---|
//! | `coverlay-web` | film between two windows narrower than `coverlay_web` |
//! | `coverlay-corner` | a window corner tighter than `coverlay_radius` |
//! | `coverlay-exposure` | a land with less bare width or length than its window asks, after the film shifts and its adhesive flows |
//! | `land-covered` | a land wholly under coverlay |
//! | `coverlay-overlap` | film that stops short of `coverlay_overlap` into rigid material |
//! | `stiffener-outline` | a stiffener off the board, or nearer its edge than `stiffener_to_edge` |
//! | `stiffener-clash` | a stiffener or tape on a land, a part or another stiffener |
//! | `stiffener-hole` | a stiffener too near a hole drilled for a lead |
//! | `stiffener-setback` | a plated hole in flex too near a stiffener's edge |
//! | `finished-thickness` | a finished thickness outside what the connector grips |

use super::flex::{corner_radii, FlexCheck, Shape};
use super::*;
use crate::flex::construction::{board_area, inside, polygon_set, wider_than, SEAM_TOL};
use crate::flex::cover::{buildups, lands, on_face, Opening, SIDES};
use crate::flex::limits;
use crate::flex::Subject;
use crate::geom::poly::{deflate, inflate, PolySet, Ring};
use crate::geom::{to_mm, ARC_TOL};
use crate::layout::Side;

fn side_word(side: Side) -> &'static str {
    match side {
        Side::Top => "top",
        Side::Bottom => "bottom",
    }
}

/// `set` moved by `d`.
fn shifted(set: &PolySet, d: Point) -> PolySet {
    let rings: Vec<Ring> = set
        .rings()
        .into_iter()
        .map(|r| r.into_iter().map(|p| p + d).collect())
        .collect();
    PolySet::from_rings(rings)
}

/// The width of the widest part of `set`: twice the radius of the largest circle in it.
fn width(set: &PolySet) -> Coord {
    if set.is_empty() {
        return 0;
    }
    let b = set.bbox();
    let (mut lo, mut hi) = (0, (b.width().min(b.height()) / 2 + 1).max(1));
    while hi - lo > 1 {
        let mid = (lo + hi) / 2;
        if deflate(set, mid, ARC_TOL).is_empty() {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    2 * lo
}

/// The direction of a land's longest edge.
fn long_side(land: &PolySet) -> (f64, f64) {
    let edges = land.rings().into_iter().flat_map(|r| {
        let n = r.len();
        (0..n).map(move |i| (r[(i + 1) % n] - r[i]).to_f())
    });
    let (x, y) = edges
        .max_by(|a, b| a.0.hypot(a.1).total_cmp(&b.0.hypot(b.1)))
        .unwrap_or((1.0, 0.0));
    let l = x.hypot(y).max(1.0);
    (x / l, y / l)
}

/// How far `set` reaches along a direction.
fn extent(set: &PolySet, (x, y): (f64, f64)) -> Coord {
    let along = set.rings().into_iter().flatten().map(|p| {
        let (px, py) = p.to_f();
        px * x + py * y
    });
    let (lo, hi) = along.fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| {
        (lo.min(v), hi.max(v))
    });
    if lo <= hi {
        (hi - lo).round() as Coord
    } else {
        0
    }
}

impl FlexCheck<'_> {
    pub(super) fn coverlay(&mut self) {
        for side in SIDES {
            self.windows(side);
            self.exposure(side);
            self.covered_lands(side);
            self.overlap(side);
        }
    }

    fn windows(&mut self, side: Side) {
        let model = self.model;
        let openings = model.cover.openings(side);
        let web = self.limit(limits::COVERLAY_WEB);
        let shapes: Vec<Shape> = openings.iter().map(|o| Shape::of(o.area.clone())).collect();
        for (i, a) in shapes.iter().enumerate() {
            for (j, b) in shapes.iter().enumerate().skip(i + 1) {
                let box_ = a.set.bbox().inflate(web.length());
                if a.is_empty() || b.is_empty() || !box_.intersects(&b.set.bbox()) {
                    continue;
                }
                let gap = a.gap(&b.prim);
                // Windows that meet are one opening.
                if gap > 0.0 && short_of(gap, web.length()) {
                    let items = vec![
                        BItem::Flex(Subject::Coverlay(openings[i].coverlay)),
                        BItem::Flex(Subject::Coverlay(openings[j].coverlay)),
                    ];
                    let m = format!("{:.3} mm of coverlay between two windows", gap * 1e-6);
                    let at = a.prim.closest(&b.prim).0;
                    self.against("coverlay-web", items, at, (gap, &web), m);
                }
            }
        }
        let tool = self.limit(limits::COVERLAY_RADIUS);
        if tool.length() <= 0 {
            return;
        }
        for (k, v) in (0u32..).zip(&self.board.flex.coverlays) {
            if v.side != side {
                continue;
            }
            for ring in v
                .windows
                .iter()
                .flat_map(|w| polygon_set(&w.outline).rings())
            {
                for c in corner_radii(&ring, true) {
                    let (at, r) = (c.at, c.radius);
                    if short_of(r + c.slack, tool.length()) {
                        let m = format!("window corner of {:.3} mm radius", r * 1e-6);
                        let items = vec![BItem::Flex(Subject::Coverlay(k))];
                        self.against("coverlay-corner", items, at, (r, &tool), m);
                    }
                }
            }
        }
    }

    /// Each land under a window that asks for bare width, with the film shifted each way and
    /// the adhesive flowed in.
    fn exposure(&mut self, side: Side) {
        let model = self.model;
        let shift = self.limit(limits::COVERLAY_REGISTRATION);
        let flow = self.limit(limits::COVERLAY_FLOW);
        let r = shift.length();
        let d = (r as f64 * std::f64::consts::FRAC_1_SQRT_2) as Coord;
        let ways = [
            (0, 0),
            (r, 0),
            (-r, 0),
            (0, r),
            (0, -r),
            (d, d),
            (d, -d),
            (-d, d),
            (-d, -d),
        ];
        let pads = lands(self.board);
        let asks = |o: &&Opening| o.exposure > 0 || o.exposure_length > 0;
        for o in model.cover.openings(side).iter().filter(asks) {
            let open = deflate(&o.area, flow.length(), ARC_TOL);
            for p in &pads {
                let face = self.area_at(p.center).is_some_and(|a| on_face(a, p, side));
                let land = PolySet::from_rings(p.prim.outline(0, ARC_TOL));
                if !face || land.intersection(&o.area).is_empty() {
                    continue;
                }
                let along = long_side(&land);
                let (mut wide, mut long) = (Coord::MAX, Coord::MAX);
                for (x, y) in ways {
                    let bare = shifted(&open, Point::new(x, y)).intersection(&land);
                    wide = wide.min(width(&bare));
                    long = long.min(extent(&bare, along));
                }
                // A width is twice a whole radius, so it reads up to 2 nm small.
                let short = [
                    ("exposure", "width", wide + 2, o.exposure),
                    ("exposure_length", "length", long + 2, o.exposure_length),
                ];
                for (key, what, least, asked) in short {
                    if least >= asked {
                        continue;
                    }
                    let limit = limits::Limit {
                        value: asked as f64,
                        rule: format!(
                            "coverlay.{}.{key}",
                            self.board.flex.coverlays[o.coverlay as usize].name
                        ),
                        source: SourceKey::default(),
                        severity: Severity::Error,
                    };
                    let items = vec![
                        BItem::Pad(p.footprint, p.index as u32),
                        BItem::Flex(Subject::Coverlay(o.coverlay)),
                    ];
                    let m = format!(
                        "a bare {what} of {:.3} mm with the film {} mm off and {} mm of adhesive flow; the window asks for {} mm",
                        to_mm(least),
                        to_mm(shift.length()),
                        to_mm(flow.length()),
                        to_mm(asked)
                    );
                    self.against(
                        "coverlay-exposure",
                        items,
                        p.center,
                        (least as f64, &limit),
                        m,
                    );
                }
            }
        }
    }

    fn covered_lands(&mut self, side: Side) {
        let model = self.model;
        let film = model.cover.film(side);
        if film.is_empty() {
            return;
        }
        let mut covered = Vec::new();
        for p in lands(self.board) {
            let Some(area) = self.area_at(p.center) else {
                continue;
            };
            if area.stackup.cover(side).is_empty() || !on_face(area, &p, side) {
                continue;
            }
            let land = PolySet::from_rings(p.prim.outline(0, ARC_TOL));
            if !wider_than(&land.difference(&film), 2) {
                covered.push(p);
            }
        }
        // A board that hasn't drawn its coverlay yet gets one finding, not one per land.
        let drawn = self.board.flex.coverlays.iter().any(|v| v.side == side);
        if let (false, Some(first)) = (drawn, covered.first()) {
            self.out.put(DrcFinding {
                code: "land-covered".into(),
                severity: Severity::Warning,
                items: vec![BItem::Edge],
                layer: None,
                at: first.center,
                actual: None,
                required: None,
                rule: "coverlay".into(),
                source: SourceKey::default(),
                message: format!(
                    "{} lands are under the {} coverlay; draw its windows with a `coverlay` statement",
                    covered.len(),
                    side_word(side)
                ),
            });
            return;
        }
        for p in covered {
            self.out.put(DrcFinding {
                code: "land-covered".into(),
                severity: Severity::Error,
                items: vec![BItem::Pad(p.footprint, p.index as u32)],
                layer: None,
                at: p.center,
                actual: None,
                required: None,
                rule: "coverlay".into(),
                source: SourceKey::default(),
                message: format!(
                    "the {} coverlay has no window over this land",
                    side_word(side)
                ),
            });
        }
    }

    /// Drawn coverlay laps onto the rigid material beside the flex.
    fn overlap(&mut self, side: Side) {
        let model = self.model;
        let limit = self.limit(limits::COVERLAY_OVERLAP);
        let Some(k) = self
            .board
            .flex
            .coverlays
            .iter()
            .position(|v| v.side == side)
        else {
            return;
        };
        if limit.length() <= 0 {
            return;
        }
        let areas = &model.construction.areas;
        let part = |covered: bool| -> PolySet {
            PolySet::from_rings(
                areas
                    .iter()
                    .filter(|a| a.stackup.cover(side).is_empty() != covered)
                    .filter(|a| covered || !a.stackup.flexible)
                    .flat_map(|a| a.outline.rings())
                    .collect(),
            )
        };
        let (flex, rigid) = (part(true), part(false));
        let reach = inflate(&flex.rings(), limit.length(), ARC_TOL).intersection(&rigid);
        let short = reach.difference(model.cover.extent(side));
        if !wider_than(&short, 2) {
            return;
        }
        // The seam's nearest rigid point without film is where the overlap ends.
        let gap = Shape::of(rigid.difference(model.cover.extent(side)))
            .gap(&Prim::polygon(flex.rings()))
            .min(limit.value);
        let m = format!(
            "the {} coverlay reaches {:.3} mm into rigid material",
            side_word(side),
            gap * 1e-6
        );
        let items = vec![BItem::Flex(Subject::Coverlay(k as u32))];
        self.against("coverlay-overlap", items, inside(&short), (gap, &limit), m);
    }

    pub(super) fn stiffeners(&mut self) {
        let board = self.board;
        let whole = board_area(board);
        let shapes: Vec<Shape> = board
            .flex
            .stiffeners
            .iter()
            .map(|s| Shape::of(s.area()))
            .collect();
        let pads = lands(board);
        for (k, s) in board.flex.stiffeners.iter().enumerate() {
            let me = BItem::Flex(Subject::Stiffener(k as u32));
            let own = &shapes[k];
            self.stiffener_edge(&s.name, me, own, &whole);
            self.stiffener_clashes(k, &shapes);
            self.stiffener_holes(k, own);
            let Some(f) = s.finished else { continue };
            for b in buildups(board, &self.model.construction, &self.model.cover, &pads, s) {
                let (low, high) = (f.thickness - f.tolerance, f.thickness + f.tolerance);
                let (actual, bound) = if b.max - high > low - b.min {
                    (b.max, high)
                } else {
                    (b.min, low)
                };
                if b.min >= low && b.max <= high {
                    continue;
                }
                let limit = limits::Limit {
                    value: bound as f64,
                    rule: format!("{}.finished", s.name),
                    source: SourceKey::default(),
                    severity: Severity::Error,
                };
                let m = format!(
                    "finished {:.4} mm over `{}` ({:.4} to {:.4} mm with tolerance); it must be {} ± {} mm",
                    to_mm(b.nominal),
                    s.name,
                    to_mm(b.min),
                    to_mm(b.max),
                    to_mm(f.thickness),
                    to_mm(f.tolerance)
                );
                let at = inside(&own.set);
                self.against(
                    "finished-thickness",
                    vec![me],
                    at,
                    (actual as f64, &limit),
                    m,
                );
            }
        }
    }

    fn stiffener_edge(&mut self, name: &str, me: BItem, own: &Shape, whole: &PolySet) {
        let limit = self.limit(limits::STIFFENER_TO_EDGE);
        let bound = if limit.length() > 0 {
            deflate(whole, limit.length(), ARC_TOL)
        } else {
            whole.clone()
        };
        let past = own.set.difference(&bound);
        if own.is_empty() || wider_than(&past, SEAM_TOL) {
            let off = own.set.difference(whole);
            let gap = if own.is_empty() || !off.is_empty() {
                0.0
            } else {
                Prim::polygon(own.set.rings())
                    .gap(&Prim::polygon(outside(whole)))
                    .max(0.0)
            };
            let at = if past.is_empty() {
                whole.bbox().center()
            } else {
                inside(&past)
            };
            let limit = limits::Limit {
                severity: Severity::Error,
                ..limit
            };
            let m = if own.is_empty() {
                format!("`{name}` encloses no area")
            } else if off.is_empty() {
                format!("`{name}` is {:.3} mm from the board edge", gap * 1e-6)
            } else {
                format!("`{name}` reaches past the board edge")
            };
            self.against("stiffener-outline", vec![me], at, (gap, &limit), m);
        }
    }

    fn stiffener_clashes(&mut self, k: usize, shapes: &[Shape]) {
        let board = self.board;
        let s = &board.flex.stiffeners[k];
        let own = &shapes[k];
        let me = BItem::Flex(Subject::Stiffener(k as u32));
        let mut hits: Vec<(BItem, Point, String)> = Vec::new();
        for p in lands(board) {
            let face = self
                .area_at(p.center)
                .is_some_and(|a| on_face(a, &p, s.side));
            if face && own.overlaps(&p.prim) {
                let item = BItem::Pad(p.footprint, p.index as u32);
                hits.push((item, p.center, "covers a land".into()));
            }
        }
        for f in board.footprints.values().filter(|f| f.side == s.side) {
            let rings = f.courtyard();
            if !rings.is_empty() && own.overlaps(&Prim::polygon(rings)) {
                let m = format!("is under {}", f.reference);
                hits.push((BItem::Footprint(f.id), f.at, m));
            }
        }
        for (j, other) in board.flex.stiffeners.iter().enumerate().skip(k + 1) {
            if other.side == s.side && own.overlaps(&shapes[j].prim) {
                let at = inside(&own.set.intersection(&shapes[j].set));
                let m = format!("overlaps `{}` on the same side", other.name);
                hits.push((BItem::Flex(Subject::Stiffener(j as u32)), at, m));
            }
        }
        for (item, at, what) in hits {
            self.out.put(DrcFinding {
                code: "stiffener-clash".into(),
                severity: Severity::Error,
                items: key_items(vec![me, item]),
                layer: None,
                at,
                actual: None,
                required: None,
                rule: "construction".into(),
                source: SourceKey::default(),
                message: format!("`{}` {what}", s.name),
            });
        }
    }

    fn stiffener_holes(&mut self, k: usize, own: &Shape) {
        let s = &self.board.flex.stiffeners[k];
        let me = BItem::Flex(Subject::Stiffener(k as u32));
        let relief = self.limit(limits::STIFFENER_HOLE);
        let setback = self.limit(limits::STIFFENER_SETBACK);
        let over = PolySet::from_rings(vec![s.outline.outer.clone()]);
        let flex = self.model.construction.flexible();
        for (item, hole) in self.holes() {
            let at = hole.anchor();
            let gap = own.gap(&hole);
            // A lead needs a hole through the stiffener; a via doesn't.
            let lead = matches!(item, BItem::Pad(..));
            if lead && over.contains(at) != Some(false) {
                if short_of(gap, relief.length()) || own.overlaps(&hole) {
                    let m = format!(
                        "`{}` comes within {:.3} mm of a hole through the board",
                        s.name,
                        gap * 1e-6
                    );
                    self.against("stiffener-hole", vec![item, me], at, (gap, &relief), m);
                }
                continue;
            }
            if s.plate.is_none() || flex.contains(at) == Some(false) {
                continue;
            }
            let edge = own
                .set
                .rings()
                .iter()
                .flat_map(|r| {
                    let n = r.len();
                    (0..n).map(move |i| Prim::segment(r[i], r[(i + 1) % n], 0))
                })
                .map(|e| e.gap(&hole))
                .fold(f64::INFINITY, f64::min)
                .max(0.0);
            if short_of(edge, setback.length()) {
                let m = format!("hole {:.3} mm from the edge of `{}`", edge * 1e-6, s.name);
                self.against("stiffener-setback", vec![item, me], at, (edge, &setback), m);
            }
        }
    }
}

/// The plane around a set, far enough out to measure a distance to its edge from inside.
fn outside(set: &PolySet) -> Vec<Ring> {
    let around = crate::geom::poly::rect_ring(set.bbox().inflate(crate::geom::mm(1.0)));
    PolySet::from_rings(vec![around]).difference(set).rings()
}
