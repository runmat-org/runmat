//! Bend checks: how tight each bend is, and what is in it.
//!
//! A bend curves a strip of the flat board ([`crate::flex::fold`]). A bend that travels
//! curves a strip wider by its travel. Holes, lands, parts, slots and stiffeners stay out of
//! the strip by a process setback, and by the bend's own `keepout` when that is wider.
//!
//! The radius check multiplies the finished thickness by a ratio for the bend's duty and
//! copper layer count. The thickness includes plating, adhesive and coverlay, each at the
//! thick end of its tolerance.
//!
//! | Code | Checks |
//! |---|---|
//! | `bend-shape`, `bend-span`, `bend-overlap` | a bend with no line, radius or angle, one that doesn't cross the board, two that curve the same strip |
//! | `fold-fixed`, `fold-order`, `fold-state`, `fold-loop` | folding with no fixed part, a wrong order, an impossible pose, a loop that folding would tear |
//! | `bend-in-rigid`, `bend-to-transition` | a bend in rigid material or too near it |
//! | `bend-radius` | an inside radius under the ratio for the duty, thickness and layer count |
//! | `bend-duty` | a bend that doesn't say how often it moves |
//! | `bend-qualification` | a bend no ratio covers: many layers in motion, loose leaves, a crease |
//! | `bend-foil` | a bend flexed in service on electrodeposited copper or across the grain |
//! | `via-in-bend`, `hole-in-bend`, `land-in-bend`, `part-in-bend` | a via, hole, land or part in or near a bend |
//! | `cutout-in-bend` | a slot or cutout that ends in or near a bend |
//! | `outline-in-bend` | the board's width changing inside a bend |
//! | `stiffener-in-bend` | a stiffener or tape edge in or near a bend |
//! | `coverlay-in-bend` | bare copper or a coverlay edge inside a bend |
//! | `track-in-bend` | a track that turns or changes width inside a bend |

use super::flex::{FlexCheck, Shape};
use super::*;
use crate::flex::construction::{board_area, inside, wider_than, SEAM_TOL};
use crate::flex::cover::SIDES;
use crate::flex::fold::{band, Strip};
use crate::flex::limits::{self, Limit};
use crate::flex::{Bend, Duty, Subject};
use crate::geom::poly::PolySet;
use crate::geom::to_mm;

/// The turn a track may take inside a bend before it counts as a corner, degrees.
const STRAIGHT: f64 = 5.0;

impl FlexCheck<'_> {
    pub(super) fn bends(&mut self) {
        let board = self.board;
        let model = self.model;
        for (k, b) in (0u32..).zip(&board.flex.bends) {
            let Some(strip) = &model.folds.strips[k as usize] else {
                continue;
            };
            self.radius(k, b, strip);
            self.strip_contents(k, b, strip);
        }
    }

    fn bend_note(&mut self, k: u32, b: &Bend, code: &str, message: String) {
        self.out.put(DrcFinding {
            code: code.into(),
            severity: Severity::Warning,
            items: vec![BItem::Flex(Subject::Bend(k))],
            layer: None,
            at: line_middle(b),
            actual: None,
            required: None,
            rule: "bend screening".into(),
            source: SourceKey::default(),
            message,
        });
    }

    fn radius(&mut self, k: u32, b: &Bend, strip: &Strip) {
        let c = &self.model.construction;
        let repeated = matches!(b.duty, Some(Duty::Repeated(_)));
        if b.duty.is_none() {
            let m = format!(
                "bend `{}` doesn't say how often it moves; write `duty = install` or `duty = repeated`. It is checked as a bend made once",
                b.name
            );
            self.bend_note(k, b, "bend-duty", m);
        }
        // The leaf that needs the largest radius governs.
        let mut governing: Option<(f64, Limit, usize, crate::geom::Coord, String)> = None;
        let mut notes = Vec::new();
        for (a, section) in &strip.sections {
            let area = &c.areas[*a];
            let layers = &area.stackup.layers;
            let leaves: Vec<_> = area
                .stackup
                .leaves()
                .into_iter()
                .map(|l| l.start.max(section.layers.start)..l.end.min(section.layers.end))
                .filter(|l| l.start < l.end)
                .collect();
            if leaves.len() > 1 {
                notes.push((
                    "bend-qualification",
                    format!(
                        "bend `{}` folds {} loose leaves of `{}`; review their lengths and how they slide",
                        b.name,
                        leaves.len(),
                        area.stackup.name
                    ),
                ));
            }
            for leaf in leaves {
                let own = &layers[leaf];
                let t: crate::geom::Coord = own.iter().map(|l| l.thickness + l.tolerance).sum();
                let n = own.iter().filter(|l| l.is_copper()).count();
                let key = match (repeated, n) {
                    (false, 0 | 1) => limits::INSTALL_ONE,
                    (false, 2) => limits::INSTALL_TWO,
                    (false, _) => limits::INSTALL_MULTI,
                    (true, 0 | 1) => limits::REPEATED_ONE,
                    (true, 2) => limits::REPEATED_TWO,
                    (true, _) => limits::REPEATED_MULTI,
                };
                let mut ratio = self.limit(key);
                if ratio.value <= 0.0 {
                    if b.exception.is_none() {
                        notes.push((
                            "bend-qualification",
                            format!(
                                "bend `{}` flexes {n} copper layers in service; no ratio covers that, so the construction needs its own test evidence",
                                b.name
                            ),
                        ));
                    }
                    ratio = self.limit(limits::INSTALL_MULTI);
                }
                let need = ratio.value * t as f64;
                if governing.as_ref().is_none_or(|g| need > g.0) {
                    governing = Some((need, ratio, n, t, area.stackup.name.clone()));
                }
                if repeated {
                    notes.extend(foil_notes(b, strip, own));
                }
            }
        }
        for (code, m) in notes {
            self.bend_note(k, b, code, m);
        }
        let Some((need, ratio, layers, t, stack)) = governing else {
            return;
        };
        if b.radius < t {
            let m = format!(
                "bend `{}` has an inside radius of {} mm on a board {} mm thick: a crease, which no ratio covers",
                b.name,
                to_mm(b.radius),
                to_mm(t)
            );
            self.bend_note(k, b, "bend-qualification", m);
        }
        let mut limit = Limit {
            value: need,
            ..ratio.clone()
        };
        if let Some(e) = &b.exception {
            if (e.radius as f64) < need {
                limit = Limit {
                    value: e.radius as f64,
                    rule: format!("bend.{}.exception", b.name),
                    source: SourceKey::default(),
                    severity: Severity::Error,
                };
            }
        }
        if short_of(b.radius as f64, limit.value.ceil() as crate::geom::Coord) {
            let m = format!(
                "inside radius {} mm, needs {} mm: {}× the {} mm finished thickness of `{stack}` ({layers} copper {}, {})",
                to_mm(b.radius),
                to_mm(limit.value.ceil() as crate::geom::Coord),
                ratio.value,
                to_mm(t),
                if layers == 1 { "layer" } else { "layers" },
                if repeated {
                    "flexed in service"
                } else {
                    "bent once"
                }
            );
            let items = vec![BItem::Flex(Subject::Bend(k))];
            let at = line_middle(b);
            self.against("bend-radius", items, at, (b.radius as f64, &limit), m);
        }
    }

    fn strip_contents(&mut self, k: u32, b: &Bend, strip: &Strip) {
        let bend = BItem::Flex(Subject::Bend(k));
        let whole = board_area(self.board);
        let travel = match &b.duty {
            Some(Duty::Repeated(m)) => m.travel,
            _ => 0,
        };
        let half = (strip.length + travel as f64) / 2.0;
        let within = |half: f64| {
            Shape::of(PolySet::from_rings(vec![band(b, -half, half)]).intersection(&whole))
        };
        let curved = within(half);
        if curved.is_empty() {
            return;
        }
        // The authored keepout is a wall of its own; the setback runs from the curve's edge.
        let kept = (b.keepout > 0).then(|| within(b.keepout as f64));
        let keepout = Limit {
            value: b.keepout as f64,
            rule: format!("bend.{}.keepout", b.name),
            source: SourceKey::default(),
            severity: Severity::Error,
        };
        let setback = self.limit(limits::BEND_SETBACK);
        let mut near = Vec::new();
        for (item, prim) in self.obstacles() {
            let (code, what) = match item {
                BItem::Via(_) => ("via-in-bend", "via"),
                BItem::Footprint(_) => ("part-in-bend", "part"),
                BItem::Pad(f, p)
                    if self.board.footprints[&f].package.pads[p as usize]
                        .drill
                        .is_some() =>
                {
                    ("hole-in-bend", "hole")
                }
                _ => ("land-in-bend", "land"),
            };
            near.push((code, what, item, prim));
        }
        for (code, what, item, prim) in near {
            let gap = curved.gap(&prim);
            let at = prim.anchor();
            if curved.overlaps(&prim) || short_of(gap, setback.length()) {
                let m = format!(
                    "{what} {:.3} mm from the curve of bend `{}`",
                    gap * 1e-6,
                    b.name
                );
                self.against(code, vec![item, bend], at, (gap, &setback), m);
            } else if kept.as_ref().is_some_and(|k| k.overlaps(&prim)) {
                let m = format!("{what} inside the keepout of bend `{}`", b.name);
                self.against(code, vec![item, bend], at, (0.0, &keepout), m);
            }
        }
        self.cutouts(b, bend, half, &curved, &setback);
        self.strip_outline(b, bend, half, &curved, &whole);
        self.strip_tracks(b, bend, &curved);
        // Stiffeners and tape.
        let clear = self.limit(limits::STIFFENER_TO_BEND);
        for (i, s) in (0u32..).zip(&self.board.flex.stiffeners) {
            let own = Shape::of(s.area());
            let gap = own.gap(&curved.prim);
            let items = vec![BItem::Flex(Subject::Stiffener(i)), bend];
            if short_of(gap, clear.length()) || own.overlaps(&curved.prim) {
                let m = format!(
                    "`{}` is {:.3} mm from the curve of bend `{}`",
                    s.name,
                    gap * 1e-6,
                    b.name
                );
                let at = own.prim.closest(&curved.prim).0;
                self.against("stiffener-in-bend", items, at, (gap, &clear), m);
            }
        }
        self.strip_coverlay(b, bend, &curved);
        // Rigid material.
        let rigid = Shape::of(self.model.construction.rigid());
        let clear = self.limit(limits::BEND_TO_TRANSITION);
        if rigid.overlaps(&curved.prim) {
            let part = rigid.set.intersection(&curved.set);
            let stack = self.area_at(inside(&part)).map(|a| a.stackup.name.clone());
            self.out.put(DrcFinding {
                code: "bend-in-rigid".into(),
                severity: Severity::Error,
                items: vec![bend],
                layer: None,
                at: inside(&part),
                actual: None,
                required: None,
                rule: "construction".into(),
                source: SourceKey::default(),
                message: format!(
                    "bend `{}` curves `{}`, a stackup that isn't marked `flexible = true`",
                    b.name,
                    stack.unwrap_or_default()
                ),
            });
        } else if !rigid.is_empty() {
            let gap = rigid.gap(&curved.prim);
            if short_of(gap, clear.length()) {
                let m = format!(
                    "the curve of bend `{}` ends {:.3} mm from rigid material",
                    b.name,
                    gap * 1e-6
                );
                let at = curved.prim.closest(&rigid.prim).0;
                self.against("bend-to-transition", vec![bend], at, (gap, &clear), m);
            }
        }
    }

    /// A slot that runs right through a bend splits the flex into legs. One that ends in it
    /// starts a tear.
    fn cutouts(&mut self, b: &Bend, bend: BItem, half: f64, curved: &Shape, setback: &Limit) {
        for hole in &self.board.outline.holes {
            let cut = Prim::polygon(PolySet::from_rings(vec![hole.clone()]).rings());
            if !short_of(line_gap(b, half, &cut), setback.length()) {
                continue;
            }
            let across: Vec<f64> = hole.iter().map(|p| offset(b, *p)).collect();
            let low = across.iter().copied().fold(f64::INFINITY, f64::min);
            let high = across.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            // How far each end is beyond the curve; negative inside it.
            let ends = if high < -half {
                -half - high
            } else if low > half {
                low - half
            } else {
                (-half - low).min(high - half)
            };
            if short_of(ends, setback.length()) {
                let gap = ends.max(0.0);
                let m = format!(
                    "a cutout ends {:.3} mm from the curve of bend `{}`; run it right through the bend or stop it short",
                    gap * 1e-6,
                    b.name
                );
                let at = cut.closest(&curved.prim).0;
                let items = vec![BItem::Edge, bend];
                self.against("cutout-in-bend", items, at, (gap, setback), m);
            }
        }
    }

    /// The board's edge runs straight through a bend, so its width stays the same.
    fn strip_outline(&mut self, b: &Bend, bend: BItem, half: f64, curved: &Shape, whole: &PolySet) {
        for ring in whole.polys.iter().map(|p| &p.outer) {
            let n = ring.len();
            for k in 0..n {
                let (p, at, q) = (ring[(k + n - 1) % n], ring[k], ring[(k + 1) % n]);
                let inside =
                    offset(b, at).abs() < half - 1.0 && curved.set.contains(at) != Some(false);
                if inside && turn(at - p, q - at) > STRAIGHT {
                    self.out.put(DrcFinding {
                        code: "outline-in-bend".into(),
                        severity: Severity::Warning,
                        items: vec![BItem::Edge, bend],
                        layer: None,
                        at,
                        actual: None,
                        required: None,
                        rule: "bend screening".into(),
                        source: SourceKey::default(),
                        message: format!("the board's edge turns inside bend `{}`", b.name),
                    });
                }
            }
        }
    }

    fn strip_tracks(&mut self, b: &Bend, bend: BItem, curved: &Shape) {
        let bb = curved.set.bbox();
        let ends: Vec<_> = self
            .board
            .tracks
            .values()
            .filter(|t| t.prims().iter().any(|p| p.bbox().intersects(&bb)))
            .flat_map(|t| {
                let (p, q) = t.endpoints();
                [(t, p, q), (t, q, p)]
            })
            .filter(|(_, p, _)| curved.set.contains(*p) == Some(true))
            .collect();
        let mut found = Vec::new();
        for (i, (t, at, from)) in ends.iter().enumerate() {
            for (u, _, to) in ends[i + 1..]
                .iter()
                .filter(|(u, p, _)| p == at && u.net == t.net && u.layer == t.layer && u.id != t.id)
            {
                let what = if t.width != u.width {
                    "changes width"
                } else if turn(*at - *from, *to - *at) > STRAIGHT {
                    "turns"
                } else {
                    continue;
                };
                found.push(DrcFinding {
                    code: "track-in-bend".into(),
                    severity: Severity::Warning,
                    items: key_items(vec![BItem::Track(t.id), BItem::Track(u.id), bend]),
                    layer: Some(t.layer),
                    at: *at,
                    actual: None,
                    required: None,
                    rule: "bend screening".into(),
                    source: SourceKey::default(),
                    message: format!("a track {what} inside bend `{}`", b.name),
                });
            }
        }
        for f in found {
            self.out.put(f);
        }
    }

    /// The film covers a bend whole: an edge or a window in it concentrates the strain.
    fn strip_coverlay(&mut self, b: &Bend, bend: BItem, curved: &Shape) {
        let model = self.model;
        for side in SIDES {
            let covered: Vec<_> = model
                .construction
                .areas
                .iter()
                .filter(|a| !a.stackup.cover(side).is_empty())
                .flat_map(|a| a.outline.rings())
                .collect();
            let bare = PolySet::from_rings(covered)
                .intersection(&curved.set)
                .difference(&model.cover.film(side));
            if wider_than(&bare, SEAM_TOL) {
                self.out.put(DrcFinding {
                    code: "coverlay-in-bend".into(),
                    severity: Severity::Error,
                    items: vec![bend],
                    layer: None,
                    at: inside(&bare),
                    actual: None,
                    required: None,
                    rule: "bend screening".into(),
                    source: SourceKey::default(),
                    message: format!(
                        "the {} coverlay is open or ends inside bend `{}`",
                        if side == crate::layout::Side::Top {
                            "top"
                        } else {
                            "bottom"
                        },
                        b.name
                    ),
                });
            }
        }
    }
}

/// What a bend flexed in service asks of its foils.
fn foil_notes(
    b: &Bend,
    strip: &Strip,
    layers: &[crate::layout::StackLayer],
) -> Vec<(&'static str, String)> {
    let mut out = Vec::new();
    for l in layers.iter().filter(|l| l.is_copper()) {
        if l.foil.process == Some(crate::layout::FoilProcess::Electrodeposited) {
            out.push((
                "bend-foil",
                format!(
                    "bend `{}` flexes in service on electrodeposited foil `{}`; rolled annealed foil lasts longer",
                    b.name, l.name
                ),
            ));
        } else if let Some(g) = l.foil.grain {
            let (x, y) = strip.across;
            let off = (y.atan2(x).to_degrees() - g).rem_euclid(180.0);
            if off.min(180.0 - off) > 45.0 {
                out.push((
                    "bend-foil",
                    format!(
                        "the grain of foil `{}` runs along the line of bend `{}`; run it across the line",
                        l.name, b.name
                    ),
                ));
            }
        }
    }
    out
}

fn line_middle(b: &Bend) -> Point {
    Point::new(b.a.x / 2 + b.b.x / 2, b.a.y / 2 + b.b.y / 2)
}

/// Signed distance of `p` from the bend's line.
fn offset(b: &Bend, p: Point) -> f64 {
    let (d, v) = ((b.b - b.a).to_f(), (p - b.a).to_f());
    (d.0 * v.1 - d.1 * v.0) / d.0.hypot(d.1)
}

/// The gap from `p` to the bend's whole curved band, cutouts included.
fn line_gap(b: &Bend, half: f64, p: &Prim) -> f64 {
    Prim::polygon(vec![band(b, -half, half)]).gap(p).max(0.0)
}

/// Degrees between two directions.
fn turn(u: Point, v: Point) -> f64 {
    let (u, v) = (u.to_f(), v.to_f());
    (u.0 * v.1 - u.1 * v.0)
        .atan2(u.0 * v.0 + u.1 * v.1)
        .to_degrees()
        .abs()
}
