//! Local cross-sections of a flex board: what each construction is made of along a line through
//! the bends, and along lines through any region or stiffener that one misses.
//!
//! Heights are stretched so a film of a few micrometres shows. Each layer is drawn over the whole
//! of its construction, so a foil shows where it can be, before etching.

use super::super::flex::{adhesive, area_name};
use super::sheet::{fan, scale, thick, Edge};
use super::{text_width, Drawing, PEN, TEXT, THIN};
use crate::flex::construction::inside;
use crate::flex::FlexModel;
use crate::geom::poly::PolySet;
use crate::geom::{mm, Coord, Point, Rect};
use crate::layout::{Board, Side};

type Spans = Vec<(f64, f64)>;

/// A line the board is cut along: a point of it and its direction.
struct Cut {
    at: (f64, f64),
    dir: (f64, f64),
}

impl Cut {
    fn new(at: Point, dir: (f64, f64)) -> Cut {
        let back = dir.0 < -1e-9 || (dir.0.abs() <= 1e-9 && dir.1 < 0.0);
        let dir = if back { (-dir.0, -dir.1) } else { dir };
        // Off the nanometre grid, so the cut never runs along an edge.
        let (x, y) = at.to_f();
        let off = 370.5;
        Cut {
            at: (x - dir.1 * off, y + dir.0 * off),
            dir,
        }
    }
    fn point(&self, t: f64) -> Point {
        Point::from_f(self.at.0 + self.dir.0 * t, self.at.1 + self.dir.1 * t)
    }
    /// The parts of the cut inside `set`.
    fn spans(&self, set: &PolySet) -> Spans {
        let side = |p: Point| {
            let (x, y) = p.to_f();
            (y - self.at.1) * self.dir.0 - (x - self.at.0) * self.dir.1
        };
        let along = |p: Point| {
            let (x, y) = p.to_f();
            (x - self.at.0) * self.dir.0 + (y - self.at.1) * self.dir.1
        };
        let mut ts = Vec::new();
        for r in set.rings() {
            for (k, a) in r.iter().enumerate() {
                let b = r[(k + 1) % r.len()];
                let (sa, sb) = (side(*a), side(b));
                if (sa < 0.0) != (sb < 0.0) {
                    ts.push(along(*a) + (along(b) - along(*a)) * sa / (sa - sb));
                }
            }
        }
        ts.sort_by(f64::total_cmp);
        let pairs = ts.chunks_exact(2).map(|c| (c[0], c[1]));
        pairs.filter(|(a, b)| b - a > 1.0).collect()
    }
}

fn overlap(a: &Spans, b: &Spans) -> Spans {
    let mut out = Vec::new();
    for (a0, a1) in a {
        for (b0, b1) in b {
            let (lo, hi) = (a0.max(*b0), a1.min(*b1));
            if hi - lo > 1.0 {
                out.push((lo, hi));
            }
        }
    }
    out
}

fn outside(a: &Spans, b: &Spans) -> Spans {
    let mut out = a.clone();
    for (b0, b1) in b {
        out = out
            .into_iter()
            .flat_map(|(a0, a1)| [(a0, a1.min(*b0)), (a0.max(*b1), a1)])
            .filter(|(lo, hi)| hi - lo > 1.0)
            .collect();
    }
    out
}

/// The cuts that between them cross every bend, every piece of a region and every stiffener.
fn cuts(board: &Board, flex: &FlexModel) -> Vec<Cut> {
    let mut out: Vec<Cut> = Vec::new();
    for (b, s) in board.flex.bends.iter().zip(&flex.folds.strips) {
        let Some(s) = s else { continue };
        let mid = Point::new(b.a.x / 2 + b.b.x / 2, b.a.y / 2 + b.b.y / 2);
        let cut = Cut::new(mid, s.across);
        let done = out.iter().any(|c| {
            (c.dir.0 * cut.dir.1 - c.dir.1 * cut.dir.0).abs() < 1e-3 && !c.spans(&s.area).is_empty()
        });
        if !done {
            out.push(cut);
        }
    }
    let pieces = flex.construction.areas.iter().flat_map(|a| {
        a.outline.polys.iter().map(|p| PolySet {
            polys: vec![p.clone()],
        })
    });
    for set in pieces.chain(board.flex.stiffeners.iter().map(|s| s.area())) {
        if set.is_empty() || out.iter().any(|c| !c.spans(&set).is_empty()) {
            continue;
        }
        let bb = set.bbox();
        let wide = bb.width() >= bb.height();
        let dir = if wide { (1.0, 0.0) } else { (0.0, 1.0) };
        out.push(Cut::new(inside(&set), dir));
    }
    out
}

/// A layer over part of the cut: where it is along the cut, and its depth below the main
/// stackup's top face.
struct Bar {
    span: (f64, f64),
    top: Coord,
    bottom: Coord,
    copper: bool,
}

/// A construction or stiffener along the cut, with its name and thickness.
type Named = ((f64, f64), String);

/// What the cut passes through, and the name and thickness of each construction and stiffener.
fn bars(board: &Board, flex: &FlexModel, cut: &Cut) -> (Vec<Bar>, Vec<Named>) {
    let areas = &flex.construction.areas;
    let on: Vec<Spans> = areas.iter().map(|a| cut.spans(&a.outline)).collect();
    let film = [Side::Top, Side::Bottom].map(|s| cut.spans(&flex.cover.film(s)));
    let mut out = Vec::new();
    let mut names = Vec::new();
    for (a, spans) in areas.iter().zip(&on) {
        let covers = [Side::Top, Side::Bottom].map(|s| a.stackup.cover(s));
        let mut z = a.depth;
        for (k, l) in a.stackup.layers.iter().enumerate() {
            let (top, bottom) = (z, z + l.thickness);
            z = bottom;
            let side = covers.iter().position(|c| c.contains(&k));
            let mut here = match side {
                Some(s) => overlap(spans, &film[s]),
                None => spans.clone(),
            };
            if let Some(s) = side {
                // The film runs on under the rigid material beside it.
                for (other, theirs) in areas.iter().zip(&on) {
                    let own = [Side::Top, Side::Bottom][s];
                    if other.stackup.cover(own).is_empty() {
                        let lap = overlap(theirs, &film[s]).into_iter().filter(|(lo, hi)| {
                            let meets = |t: f64| {
                                spans
                                    .iter()
                                    .any(|(a, b)| (a - t).abs() < 2.0 || (b - t).abs() < 2.0)
                            };
                            meets(*lo) || meets(*hi)
                        });
                        here.extend(lap);
                    }
                }
            }
            out.extend(here.into_iter().map(|span| Bar {
                span,
                top,
                bottom,
                copper: l.is_copper(),
            }));
        }
        for s in spans {
            let full = flex.cover.section_with(a, true, true).thickness;
            names.push((*s, format!("{} {}", area_name(a), thick(full))));
        }
    }
    for s in &board.flex.stiffeners {
        let face = usize::from(s.side == Side::Bottom);
        let plate_spans = cut.spans(&s.area());
        let glue_spans = cut.spans(&adhesive(s));
        let plate = s.plate.as_ref().map_or(0, |p| p.thickness);
        for (a, spans) in areas.iter().zip(&on) {
            let under = overlap(&plate_spans, spans);
            let parts = [
                (overlap(&under, &film[face]), true),
                (outside(&under, &film[face]), false),
            ];
            for (parts, covered) in parts {
                let sec = flex.cover.section_with(a, covered, covered);
                // Outward from the face: the adhesive, then the plate.
                let at = |from: Coord, to: Coord| match s.side {
                    Side::Top => (sec.top - to, sec.top - from),
                    Side::Bottom => (sec.bottom() + from, sec.bottom() + to),
                };
                let glue = s.attach.thickness;
                for (spans, (top, bottom)) in [
                    (overlap(&parts, &glue_spans), at(0, glue)),
                    (parts, at(glue, glue + plate)),
                ] {
                    if bottom > top {
                        out.extend(spans.into_iter().map(|span| Bar {
                            span,
                            top,
                            bottom,
                            copper: false,
                        }));
                    }
                }
            }
        }
        let what = if s.plate.is_some() {
            "stiffener"
        } else {
            "tape"
        };
        names.extend(
            plate_spans
                .into_iter()
                .map(|span| (span, format!("{what} {} {}", s.name, thick(s.added().0)))),
        );
    }
    (out, names)
}

fn letter(k: usize) -> String {
    let c = char::from(b'A' + (k % 26) as u8);
    if k < 26 {
        c.to_string()
    } else {
        format!("{c}{}", k / 26)
    }
}

/// Marks each cut on the plan and draws its section below everything drawn so far.
pub(super) fn sections(d: &mut Drawing, board: &Board, flex: &FlexModel) {
    let bb = board.outline.bbox();
    for (k, cut) in cuts(board, flex).iter().enumerate() {
        let name = letter(k);
        let (bars, names) = bars(board, flex, cut);
        let ends = |f: fn(f64, f64) -> f64, pick: fn(&Bar) -> f64, from: f64| {
            bars.iter().map(pick).fold(from, f)
        };
        let from = ends(f64::min, |b| b.span.0, f64::INFINITY);
        let to = ends(f64::max, |b| b.span.1, f64::NEG_INFINITY);
        if bars.is_empty() {
            continue;
        }
        // On the plan: the cut's ends past the board, with its letter.
        for (t, out) in [(from, -1.0), (to, 1.0)] {
            let tip = cut.point(t + out * mm(1.4) as f64);
            d.line(vec![cut.point(t), tip], PEN);
            let (ux, uy) = (cut.dir.0 * out, cut.dir.1 * out);
            let c = cut.point(t + out * mm(2.2) as f64);
            let w = text_width(&name, TEXT);
            d.text(
                Point::new(
                    c.x - w / 2 + (ux * 0.2e6) as Coord,
                    c.y - TEXT / 2 + (uy * 0.2e6) as Coord,
                ),
                TEXT,
                name.clone(),
            );
        }
        let top = bars.iter().map(|b| b.top).min().unwrap_or(0);
        let bottom = bars.iter().map(|b| b.bottom).max().unwrap_or(0);
        let h = scale(&[1, 2, 4, 5, 10], to - from, 120.0e6);
        let v = scale(
            &[5, 10, 20, 40, 50, 100, 200],
            (bottom - top) as f64,
            16.0e6,
        );
        let head = d.extent().min.y - mm(8.0);
        d.text(
            Point::new(bb.min.x, head),
            TEXT,
            format!("SECTION {name}-{name}  {h}:1 along, {v}:1 in height. Copper is filled and shown before etching."),
        );
        let origin = Point::new(bb.min.x, head - mm(3.0));
        let x = |t: f64| origin.x + ((t - from) * h as f64).round() as Coord;
        let y = |depth: Coord| origin.y - (depth - top) * v;
        for b in &bars {
            let r = Rect::new(
                Point::new(x(b.span.0), y(b.bottom)),
                Point::new(x(b.span.1), y(b.top)),
            );
            d.rect(r, THIN);
            if b.copper {
                let mut at = r.min.y + THIN;
                while at < r.max.y {
                    d.line(vec![Point::new(r.min.x, at), Point::new(r.max.x, at)], PEN);
                    at += PEN;
                }
            }
        }
        // Each name points at the lowest bar in the middle of its span.
        let items = names
            .into_iter()
            .map(|((a, b), text)| {
                let mid = (a + b) / 2.0;
                let low = bars
                    .iter()
                    .filter(|b| b.span.0 <= mid && mid <= b.span.1)
                    .map(|b| b.bottom)
                    .max()
                    .unwrap_or(bottom);
                (Point::new(x(mid), y(low)), text)
            })
            .collect();
        fan(d, items, Edge::Below(y(bottom) - mm(1.0)));
    }
}
