//! The fold drawing: how a flex board folds from its flat blank, and where everything ends up.
//!
//! Every folded view and installed dimension comes from [`Pose`], which the 3D view and the STEP
//! export also use. X and Y are from the datum, the lower left corner of the flat blank's extent.
//! Z is up from the top face of the board at the point that stays still.

use super::blank::{side_word, NONE};
use super::sheet::{chain_line, datum, deg, edges, fan, len, notes, scale, size_dimensions, thick};
use super::sheet::{Edge, SheetText};
use super::{outline, table, Drawing, PEN, TEXT, THIN};
use crate::flex::construction::inside;
use crate::flex::fold::state_angle;
use crate::flex::pose::{Place, Pose, PoseRequest};
use crate::flex::{Duty, FixedAt, FlexModel, FoldKind};
use crate::geom::poly::PolySet;
use crate::geom::{mm, to_mm, Coord, Point, Rect};
use crate::layout::{Board, Side};
use std::collections::BTreeMap;

type V3 = [f64; 3];

/// Steps a quarter turn is drawn in, at least.
const ARC_STEPS: f64 = 48.0;

/// Most footprints the position table lists; past it, one for each island.
const MOST_PARTS: usize = 12;

struct Sheet<'a> {
    board: &'a Board,
    flex: &'a FlexModel,
    /// The point that stays still, and the height of the top face there.
    fixed: Point,
    zero: V3,
}

/// The fold drawing of a board with bends.
pub fn fold_drawing(board: &Board, sheet: &SheetText) -> Option<Drawing> {
    if board.flex.bends.is_empty() {
        return None;
    }
    let flex = FlexModel::of(board);
    let mut d = Drawing {
        title: sheet.title(&board.name, "fold drawing"),
        marks: Vec::new(),
    };
    let s = Sheet::of(board, &flex);
    s.draw(&mut d, sheet);
    Some(d)
}

/// The state the board is installed in: the first service state, else every bend at its full
/// angle.
fn installed(board: &Board) -> PoseRequest {
    match board
        .flex
        .states
        .iter()
        .find(|s| s.kind == FoldKind::Service)
    {
        Some(s) => PoseRequest::State {
            name: s.name.clone(),
        },
        None => PoseRequest::Folded,
    }
}

fn state_name(r: &PoseRequest) -> &str {
    match r {
        PoseRequest::State { name } => name,
        _ => "folded",
    }
}

fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// The face a bend folds toward.
fn direction(angle: f64) -> &'static str {
    if angle >= 0.0 {
        "top"
    } else {
        "bottom"
    }
}

impl<'a> Sheet<'a> {
    fn of(board: &'a Board, flex: &'a FlexModel) -> Sheet<'a> {
        let fixed = match board.flex.folding.as_ref().map(|f| &f.fixed) {
            Some(FixedAt::Point(p)) => *p,
            Some(FixedAt::Footprint(name)) => board
                .footprints
                .values()
                .find(|f| f.reference == *name)
                .map_or(board.outline.bbox().min, |f| f.at),
            None => match flex.folds.islands.first() {
                Some(i) => inside(i),
                None => board.outline.bbox().min,
            },
        };
        let low = board.outline.bbox().min;
        let mut s = Sheet {
            board,
            flex,
            fixed,
            zero: [low.x as f64, low.y as f64, 0.0],
        };
        s.zero[2] = s.face(fixed, Side::Top);
        s
    }

    /// The height of the board's face at a point of the flat pattern, up from the main
    /// stackup's top face.
    fn face(&self, p: Point, side: Side) -> f64 {
        let Some(area) = self.flex.construction.area_at(p) else {
            return 0.0;
        };
        let film = |s| self.flex.cover.film(s).contains(p) == Some(true);
        let sec = self
            .flex
            .cover
            .section_with(area, film(Side::Top), film(Side::Bottom));
        match side {
            Side::Top => -sec.top as f64,
            Side::Bottom => -sec.bottom() as f64,
        }
    }

    fn pose(&self, request: &PoseRequest) -> Result<Pose<'a>, String> {
        Pose::of(self.board, &self.flex.folds, request)
    }

    /// The edges of the folded board and its stiffeners, from the drawing's datums.
    fn edges(&self, pose: &Pose) -> Vec<Vec<V3>> {
        let mut out = Vec::new();
        let areas = &self.flex.construction.areas;
        for (place, set) in pose.places() {
            for a in areas {
                let here = set.intersection(&a.outline);
                if here.is_empty() {
                    continue;
                }
                let sec = self.flex.cover.section(a, &here);
                self.prism(pose, place, &here, [-sec.top, -sec.bottom()], &mut out);
                for s in &self.board.flex.stiffeners {
                    let under = s.area().intersection(&here);
                    if under.is_empty() {
                        continue;
                    }
                    let sec = self.flex.cover.section(a, &under);
                    let far = match s.side {
                        Side::Top => -sec.top + s.added().0,
                        Side::Bottom => -sec.bottom() - s.added().0,
                    };
                    let near = match s.side {
                        Side::Top => -sec.top,
                        Side::Bottom => -sec.bottom(),
                    };
                    self.prism(pose, place, &under, [near, far], &mut out);
                }
            }
        }
        out
    }

    fn prism(
        &self,
        pose: &Pose,
        place: Place,
        set: &PolySet,
        faces: [Coord; 2],
        out: &mut Vec<Vec<V3>>,
    ) {
        // Along a curved strip an edge is followed in short steps.
        let steps = |a: Point, b: Point| match place {
            Place::Strip { bend, .. } => {
                let s = self.flex.folds.strips[bend].as_ref();
                s.map_or(1, |s| {
                    let ((ax, ay), (bx, by)) = (a.to_f(), b.to_f());
                    let run = ((bx - ax) * s.across.0 + (by - ay) * s.across.1).abs();
                    let turn = pose.angle(bend).abs().max(1.0) / 90.0;
                    (run / s.length * turn * ARC_STEPS).ceil().max(1.0) as usize
                })
            }
            Place::Island(_) => 1,
        };
        let at = |p: (f64, f64), z: Coord| {
            let q = pose.apply(place, [p.0, p.1, z as f64]);
            std::array::from_fn(|k| q[k] - self.zero[k])
        };
        for ring in set.rings() {
            for z in faces {
                let mut line = Vec::new();
                for (k, a) in ring.iter().enumerate() {
                    let b = ring[(k + 1) % ring.len()];
                    let n = steps(*a, b);
                    let ((ax, ay), (bx, by)) = (a.to_f(), b.to_f());
                    line.extend((0..n).map(|i| {
                        let t = i as f64 / n as f64;
                        at((ax + (bx - ax) * t, ay + (by - ay) * t), z)
                    }));
                }
                line.extend(line.first().copied());
                out.push(line);
            }
            out.extend(ring.iter().map(|p| faces.map(|z| at(p.to_f(), z)).to_vec()));
        }
    }

    /// Draws a view with its lower left corner at `corner`; `right` and `up` are the board
    /// directions it shows. Returns where it is.
    fn view(
        d: &mut Drawing,
        lines: &[Vec<V3>],
        (right, up): (V3, V3),
        by: i64,
        corner: impl Fn(Coord) -> Point,
    ) -> Rect {
        let flat: Vec<Vec<Point>> = lines
            .iter()
            .map(|l| {
                let mut l: Vec<Point> = l
                    .iter()
                    .map(|p| Point::from_f(dot(*p, right) * by as f64, dot(*p, up) * by as f64))
                    .collect();
                l.dedup();
                l
            })
            .filter(|l| l.len() > 1)
            .collect();
        let bb = Rect::from_points(flat.iter().flatten().copied());
        let to = corner(bb.height());
        let shift = |p: Point| Point::new(p.x - bb.min.x + to.x, p.y - bb.min.y + to.y);
        // An edge seen end on, or two that fall on one line, are drawn once.
        let mut seen = std::collections::BTreeSet::new();
        for l in flat {
            let l: Vec<Point> = l.into_iter().map(shift).collect();
            if seen.insert(l.iter().map(|p| (p.x, p.y)).collect::<Vec<_>>()) {
                d.line(l, THIN);
            }
        }
        Rect::new(shift(bb.min), shift(bb.max))
    }

    fn draw(&self, d: &mut Drawing, sheet: &SheetText) {
        let board = self.board;
        let bb = board.outline.bbox();
        self.flat_view(d);
        let target = installed(board);
        let mut failed = None;
        if let Err(why) = self.folded_views(d, &target) {
            failed = Some(why);
        }
        let left = d.extent().max.x + mm(10.0);
        d.text(
            Point::new(left, bb.max.y + mm(6.0)),
            mm(2.0),
            sheet.heading(&board.name, "FOLD DRAWING"),
        );
        let gap = mm(6.0);
        let mut y = self.operations(d, Point::new(left, bb.max.y)) - gap;
        y = self.duties(d, Point::new(left, y)) - gap;
        y = self.states(d, &target, Point::new(left, y)) - gap;
        if let Ok(pose) = self.pose(&target) {
            y = self.positions(d, &pose, state_name(&target), Point::new(left, y)) - gap;
        }
        self.notes(d, sheet, &target, failed, Point::new(left, y + mm(1.0)));
    }

    /// The flat blank with the part that stays, the bend lines and the strips they curve.
    fn flat_view(&self, d: &mut Drawing) {
        let (board, flex) = (self.board, self.flex);
        let bb = board.outline.bbox();
        outline(d, board);
        for s in &board.flex.stiffeners {
            edges(d, &s.area(), THIN);
        }
        let mut callouts = Vec::new();
        for (k, b) in board.flex.bends.iter().enumerate() {
            chain_line(d, b.a, b.b, PEN);
            if let Some(s) = &flex.folds.strips[k] {
                edges(d, &s.area, THIN);
            }
            let step = super::super::flex::bend_step(flex, k)
                .map_or(String::new(), |s| format!(", step {s}"));
            let quarter = |a: Coord, b: Coord| a + (b - a) / 4;
            callouts.push((
                Point::new(quarter(b.a.x, b.b.x), quarter(b.a.y, b.b.y)),
                format!("bend {}{step}", b.name),
            ));
        }
        if let Some(i) = flex.folds.fixed {
            edges(d, &flex.folds.islands[i], PEN);
            callouts.push((self.fixed, "stays still".into()));
        }
        size_dimensions(
            d,
            bb,
            &format!("{:.2}", to_mm(bb.width())),
            &format!("{:.2}", to_mm(bb.height())),
            &callouts.iter().map(|(p, _)| p.x).collect::<Vec<_>>(),
        );
        datum(d, bb);
        fan(d, callouts, Edge::Below(bb.min.y - mm(9.0)));
        let y = d.extent().min.y - mm(3.0);
        d.text(
            Point::new(bb.min.x, y),
            TEXT,
            "FLAT, seen from the top face, 1:1",
        );
    }

    /// The board after each step, seen along the step's first bend line, then installed from
    /// above and from the side.
    fn folded_views(&self, d: &mut Drawing, target: &PoseRequest) -> Result<(), String> {
        let board = self.board;
        let x0 = board.outline.bbox().min.x;
        let to = match target {
            PoseRequest::State { name } => Some(name.clone()),
            _ => None,
        };
        // The direction across a step's first bend, to the right as far as it can be.
        let across = |k: usize| -> V3 {
            let (x, y) = self.flex.folds.strips[k]
                .as_ref()
                .map_or((1.0, 0.0), |s| s.across);
            let back = x < -1e-9 || (x.abs() <= 1e-9 && y < 0.0);
            let s = if back { -1.0 } else { 1.0 };
            [x * s, y * s, 0.0]
        };
        let up = [0.0, 0.0, 1.0];
        let end = self.edges(&self.pose(target)?);
        let size = |r: V3, u: V3| {
            let run = |v: V3| {
                let on = end.iter().flatten().map(|p| dot(*p, v));
                let (lo, hi) = on.fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), x| {
                    (l.min(x), h.max(x))
                });
                hi - lo
            };
            (run(r), run(u))
        };
        let steps = &self.flex.folds.steps;
        let first = steps.iter().flatten().next().copied().unwrap_or(0);
        let long = size([1.0, 0.0, 0.0], across(first));
        let by = scale(&[1, 2, 4, 5], long.0.max(long.1), 100.0e6);
        for (n, step) in steps.iter().enumerate() {
            let Some(&k) = step.first() else { continue };
            let lines = self.edges(&self.pose(&PoseRequest::Step {
                done: n + 1,
                part: 0.0,
                to: to.clone(),
            })?);
            let top = d.extent().min.y - mm(8.0);
            let r = Self::view(d, &lines, (across(k), up), by, |h| Point::new(x0, top - h));
            let what: Vec<String> = step
                .iter()
                .map(|k| {
                    let a = self.target_angle(target, *k);
                    format!(
                        "{} {} deg toward {}",
                        board.flex.bends[*k].name,
                        deg(a.abs()),
                        direction(a)
                    )
                })
                .collect();
            d.text(
                Point::new(x0, r.min.y - mm(3.0)),
                TEXT,
                format!(
                    "AFTER STEP {}{}: {}. Seen along the bend, {by}:1",
                    n + 1,
                    self.step_name(n)
                        .map_or(String::new(), |s| format!(", {s}")),
                    what.join(", ")
                ),
            );
        }
        let name = state_name(target);
        for (axes, seen) in [
            (([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]), "from above"),
            ((across(first), up), "along the first bend"),
        ] {
            let top = d.extent().min.y - mm(8.0);
            let r = Self::view(d, &end, axes, by, |h| Point::new(x0, top - h));
            let (w, h) = size(axes.0, axes.1);
            size_dimensions(
                d,
                r,
                &len(w.round() as Coord),
                &len(h.round() as Coord),
                &[],
            );
            d.text(
                Point::new(x0, r.min.y - mm(11.0)),
                TEXT,
                format!("INSTALLED, state {name}, {seen}, {by}:1"),
            );
        }
        Ok(())
    }

    fn step_name(&self, n: usize) -> Option<&str> {
        let folding = self.board.flex.folding.as_ref()?;
        folding.steps.get(n)?.name.as_deref()
    }

    fn target_angle(&self, target: &PoseRequest, k: usize) -> f64 {
        let b = &self.board.flex.bends[k];
        let state = match target {
            PoseRequest::State { name } => self.board.flex.states.iter().find(|s| s.name == *name),
            _ => None,
        };
        state.map_or(b.angle, |s| state_angle(b, s))
    }

    fn at_datum(&self, p: Point) -> String {
        format!(
            "{} {}",
            len(p.x - self.zero[0] as Coord),
            len(p.y - self.zero[1] as Coord)
        )
    }

    /// One row for each fold, in order.
    fn operations(&self, d: &mut Drawing, at: Point) -> Coord {
        let steps = &self.flex.folds.steps;
        let mut order: Vec<(Option<usize>, usize)> = steps
            .iter()
            .enumerate()
            .flat_map(|(n, s)| s.iter().map(move |k| (Some(n), *k)))
            .collect();
        for k in 0..self.board.flex.bends.len() {
            if !order.iter().any(|(_, o)| *o == k) {
                order.push((None, k));
            }
        }
        let rows: Vec<Vec<String>> = order
            .into_iter()
            .map(|(n, k)| {
                let b = &self.board.flex.bends[k];
                let strip = self.flex.folds.strips[k].as_ref();
                let of = |f: &dyn Fn(&crate::flex::fold::Strip) -> String| {
                    strip.map_or(NONE.to_owned(), f)
                };
                vec![
                    n.map_or(NONE.into(), |n| (n + 1).to_string()),
                    n.and_then(|n| self.step_name(n)).unwrap_or(NONE).into(),
                    b.name.clone(),
                    self.at_datum(b.a),
                    self.at_datum(b.b),
                    direction(b.angle).into(),
                    deg(b.angle.abs()),
                    len(b.radius),
                    of(&|s| thick(s.thickness)),
                    of(&|s| {
                        format!(
                            "{}{}",
                            thick(s.neutral.round() as Coord),
                            if b.neutral.is_some() { "" } else { " (half)" }
                        )
                    }),
                    of(&|s| len(s.length.round() as Coord)),
                    of(&|s| format!("{:.1}", b.radius as f64 / s.thickness.max(1) as f64)),
                ]
            })
            .collect();
        table(
            d,
            at,
            "FOLD OPERATIONS, IN ORDER (mm, deg)",
            &[
                "Step",
                "Operation",
                "Bend",
                "Axis from X Y",
                "Axis to X Y",
                "Folds toward",
                "Angle",
                "Inside radius",
                "Thickness",
                "Neutral depth",
                "Developed length",
                "Radius/thickness",
            ],
            &rows,
            0,
        )
    }

    /// How often each bend moves in service.
    fn duties(&self, d: &mut Drawing, at: Point) -> Coord {
        let rows: Vec<Vec<String>> = self
            .board
            .flex
            .bends
            .iter()
            .map(|b| {
                let mut row = vec![b.name.clone()];
                row.extend(match &b.duty {
                    None => [NONE; 5].map(str::to_owned),
                    Some(Duty::Install) => {
                        ["bent once, to install", "1", NONE, NONE, NONE].map(str::to_owned)
                    }
                    Some(Duty::Repeated(m)) => [
                        "flexed in service".into(),
                        m.cycles.to_string(),
                        format!("{} to {}", deg(m.from), deg(m.to)),
                        match m.travel {
                            0 => NONE.into(),
                            t => len(t),
                        },
                        m.temperature.map_or(NONE.into(), |(lo, hi)| {
                            format!("{} to {}", deg(lo), deg(hi))
                        }),
                    ],
                });
                row.push(b.exception.as_ref().map_or(NONE.into(), |e| {
                    format!("{} mm, {}", len(e.radius), e.reference)
                }));
                row
            })
            .collect();
        table(
            d,
            at,
            "DUTY OF EACH BEND",
            &[
                "Bend",
                "Duty",
                "Cycles",
                "Range deg",
                "Travel mm",
                "Temperature C",
                "Agreed radius",
            ],
            &rows,
            0,
        )
    }

    /// The angles and overall size in each fold state.
    fn states(&self, d: &mut Drawing, target: &PoseRequest, at: Point) -> Coord {
        let board = self.board;
        let mut all: Vec<(String, &str, PoseRequest)> = board
            .flex
            .states
            .iter()
            .map(|s| {
                let name = s.name.clone();
                (name.clone(), s.kind.word(), PoseRequest::State { name })
            })
            .collect();
        if !matches!(target, PoseRequest::State { .. }) {
            all.push(("folded".into(), "full angles", target.clone()));
        }
        let rows: Vec<Vec<String>> = all
            .into_iter()
            .map(|(name, kind, request)| {
                let angles: Vec<String> = (0..board.flex.bends.len())
                    .map(|k| {
                        let b = &board.flex.bends[k];
                        format!("{} {}", b.name, deg(self.target_angle(&request, k)))
                    })
                    .collect();
                let mut row = vec![name, kind.to_owned(), angles.join(", ")];
                match self.pose(&request) {
                    Ok(pose) => {
                        let lines = self.edges(&pose);
                        row.extend((0..3).map(|k| {
                            let on = lines.iter().flatten().map(|p| p[k]);
                            let (lo, hi) = on
                                .fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), x| {
                                    (l.min(x), h.max(x))
                                });
                            len((hi - lo).round() as Coord)
                        }));
                    }
                    Err(_) => row.extend([NONE; 3].map(str::to_owned)),
                }
                row
            })
            .collect();
        table(
            d,
            at,
            "FOLD STATES, AND THE SIZE OF THE BOARD IN EACH (mm, deg)",
            &["State", "Kind", "Bend angles", "X size", "Y size", "Z size"],
            &rows,
            0,
        )
    }

    /// Where parts and stiffeners are on the flat blank and when installed.
    fn positions(&self, d: &mut Drawing, pose: &Pose, state: &str, at: Point) -> Coord {
        let board = self.board;
        let island = |p: Point| match pose.place_at(p) {
            Some(Place::Island(k)) => k,
            _ => usize::MAX,
        };
        let mut parts: Vec<_> = board.footprints.values().collect();
        if parts.len() > MOST_PARTS {
            // The one that stays, and the one with the most pads on each island.
            let fixed = match board.flex.folding.as_ref().map(|f| &f.fixed) {
                Some(FixedAt::Footprint(name)) => name.as_str(),
                _ => "",
            };
            let copper = board.copper_count();
            let mut best: BTreeMap<usize, (usize, &str)> = BTreeMap::new();
            for f in &parts {
                let n = f.pads(copper).len();
                let e = best.entry(island(f.at)).or_insert((n, &f.reference));
                if n > e.0 {
                    *e = (n, &f.reference);
                }
            }
            parts.retain(|f| f.reference == fixed || best.values().any(|(_, r)| *r == f.reference));
        }
        let mut points: Vec<(String, Point, Side)> = parts
            .into_iter()
            .map(|f| (f.reference.clone(), f.at, f.side))
            .collect();
        points.sort();
        points.extend(board.flex.stiffeners.iter().map(|s| {
            let set = s.area();
            let c = set.bbox().center();
            let at = if set.contains(c) == Some(true) {
                c
            } else {
                inside(&set)
            };
            (format!("board under {}", s.name), at, s.side)
        }));
        let rows: Vec<Vec<String>> = points
            .into_iter()
            .filter_map(|(name, p, side)| {
                let place = pose.place_at(p)?;
                let (x, y) = p.to_f();
                let q = pose.apply(place, [x, y, self.face(p, side)]);
                let r = pose.motion(place, (x, y)).r;
                let out = if side == Side::Top { 1.0 } else { -1.0 };
                let number = |v: f64| len((v / 1e3).round() as Coord * 1000);
                // Adding zero turns a negative zero into zero.
                let normal = |k: usize| format!("{:.3}", (r[k][2] * out * 1e3).round() / 1e3 + 0.0);
                let mut row = vec![name, side_word(side).to_owned(), self.at_datum(p)];
                row.extend((0..3).map(|k| number(q[k] - self.zero[k])));
                row.push((0..3).map(normal).collect::<Vec<_>>().join(" "));
                Some(row)
            })
            .collect();
        table(
            d,
            at,
            &format!("INSTALLED POSITIONS, STATE {state} (mm)"),
            &[
                "Point",
                "Face",
                "Flat X Y",
                "X",
                "Y",
                "Z",
                "Face points to X Y Z",
            ],
            &rows,
            0,
        )
    }

    fn notes(
        &self,
        d: &mut Drawing,
        sheet: &SheetText,
        target: &PoseRequest,
        failed: Option<String>,
        at: Point,
    ) {
        let board = self.board;
        let flex = &board.flex;
        let mut lines = Vec::new();
        if let Some(why) = failed {
            lines.push(format!("No folded view: {why}"));
        }
        let held = match flex.folding.as_ref().map(|f| &f.fixed) {
            Some(FixedAt::Footprint(name)) => format!("the part of the board under {name}"),
            Some(FixedAt::Point(p)) => format!("the part of the board at {}", self.at_datum(*p)),
            None => "nothing the layout names".into(),
        };
        lines.push(format!("Hold {held} still through every step"));
        for (n, step) in self.flex.folds.steps.iter().enumerate() {
            for k in step {
                let b = &flex.bends[*k];
                let a = self.target_angle(target, *k);
                let name = self
                    .step_name(n)
                    .map_or(String::new(), |s| format!(" ({s})"));
                lines.push(format!(
                    "Step {}{name}: fold {} {} deg toward the {} face, {} mm inside radius",
                    n + 1,
                    b.name,
                    deg(a.abs()),
                    direction(a),
                    len(b.radius)
                ));
            }
        }
        lines.push(
            "X and Y are from the datum, the lower left corner of the flat blank; Z is up from the top face of the board at the part held still"
                .into(),
        );
        lines.push(
            "Sizes and positions are of the board and its stiffeners, without components".into(),
        );
        lines.push(
            "Developed length is the angle in radians times the inside radius plus the neutral depth"
                .into(),
        );
        lines.push(format!(
            "Stackups, the flat blank and the connector gauges are on {}-fab-drawing",
            board.name
        ));
        lines.push("Dimensions in millimeters. A dash means the layout states no value".into());
        let mut y = notes(d, at, "NOTES", &lines);
        if !sheet.notes.is_empty() {
            y = notes(
                d,
                Point::new(at.x, y - mm(5.0)),
                "NOTES FROM THE LAYOUT",
                sheet.notes,
            );
        }
        let mut assumed = vec![
            "Each bend is a circular arc centered on its axis, and the parts between bends stay flat"
                .to_owned(),
            "Angles and radii are those of the installed board; the forming tool allows for springback"
                .to_owned(),
        ];
        if flex.bends.iter().any(|b| b.neutral.is_none()) {
            assumed.push("A neutral depth marked (half) is half the thickness, because the layout states none".into());
        }
        notes(
            d,
            Point::new(at.x, y - mm(5.0)),
            "RUNMAT ASSUMPTIONS, UNLESS A NOTE FROM THE LAYOUT SAYS OTHERWISE",
            &assumed,
        );
    }
}
