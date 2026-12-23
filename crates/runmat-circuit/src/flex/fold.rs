//! Folding: strips, islands and their rigid motion.
//!
//! A bend of angle `θ` and inside radius `R` develops to a **strip** of the flat pattern
//! `|θ| · (R + n)` long, centred on its line, where `n` is the depth of the neutral surface
//! from the inside face. The neutral surface keeps its length, so the strip is the same at
//! every angle and the board outside the strips never stretches.
//!
//! The strips divide the board into rigid **islands**. The island under [`Folding::fixed`]
//! stays; every other island moves with the bends between them. [`Folds::pose`] gives each
//! island's motion for any set of angles.

use super::construction::{board_area, inside, wider_than, Construction};
use super::cover::{Covering, Section};
use super::{Bend, Duty, FixedAt, FoldKind, FoldState, Issue, Subject};
use crate::geom::poly::{edge_band, PolySet, Ring};
use crate::geom::{to_mm, Coord, Point};
use crate::layout::{Board, FoldStep};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

/// A rotation then a translation, in nanometres. X and y are the flat pattern's; z points up
/// from the primary stackup's top face.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Motion3 {
    pub r: [[f64; 3]; 3],
    pub t: [f64; 3],
}

impl Motion3 {
    pub const STILL: Motion3 = Motion3 {
        r: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        t: [0.0; 3],
    };
    pub fn rotate(&self, v: [f64; 3]) -> [f64; 3] {
        std::array::from_fn(|i| (0..3).map(|j| self.r[i][j] * v[j]).sum())
    }
    pub fn apply(&self, p: [f64; 3]) -> [f64; 3] {
        let v = self.rotate(p);
        std::array::from_fn(|i| v[i] + self.t[i])
    }
    /// `self` after `inner`.
    pub fn after(&self, inner: &Motion3) -> Motion3 {
        let r = std::array::from_fn(|i| {
            std::array::from_fn(|j| (0..3).map(|k| self.r[i][k] * inner.r[k][j]).sum())
        });
        Motion3 {
            r,
            t: self.apply(inner.t),
        }
    }
}

/// The part of the flat pattern a bend curves.
#[derive(Clone, Debug)]
pub struct Strip {
    /// Developed length across the bend line, nm.
    pub length: f64,
    /// Finished thickness, and the same at the thick end of tolerance.
    pub thickness: Coord,
    pub max_thickness: Coord,
    /// Depth of the neutral surface from the inside face.
    pub neutral: f64,
    /// Height of the neutral surface above the primary stackup's top face.
    pub(super) height: f64,
    /// The strip clipped to the board.
    pub area: PolySet,
    /// The areas of the construction it crosses, with the layers there.
    pub sections: Vec<(usize, Section)>,
    /// Unit vector across the line, pointing left of `a → b`.
    pub across: (f64, f64),
    /// A point of the bend line.
    on_line: (f64, f64),
}

impl Strip {
    /// Half the developed length, rounded up to the nanometre.
    pub fn half(&self) -> Coord {
        (self.length / 2.0).ceil() as Coord
    }
}

/// One connected piece of a strip and the islands it joins.
#[derive(Clone, Copy, Debug)]
struct Joint {
    bend: usize,
    /// The piece's place in the strip's area.
    piece: usize,
    /// The island on the right of `a → b`, and the one on the left.
    right: usize,
    left: usize,
}

/// How a board folds.
#[derive(Clone, Debug)]
pub struct Folds {
    /// Per bend; `None` for a bend with no line, radius or angle.
    pub strips: Vec<Option<Strip>>,
    /// The rigid pieces between the strips.
    pub islands: Vec<PolySet>,
    /// The island that stays, when folding names one.
    pub fixed: Option<usize>,
    /// The bends of each step, in order.
    pub steps: Vec<Vec<usize>>,
    pub issues: Vec<Issue>,
    /// Per island: the joint it hangs from and the island on the other side of it.
    parent: Vec<Option<(Joint, usize)>>,
    /// Islands from the fixed one outward.
    order: Vec<usize>,
}

/// Contact narrower than this doesn't join an island to a strip.
const MIN_CONTACT: Coord = 10_000;

/// How far past its ends a bend line is taken to run, nm.
const END_REACH: f64 = 1_000.0;

fn midpoint(b: &Bend) -> Point {
    Point::new(b.a.x / 2 + b.b.x / 2, b.a.y / 2 + b.b.y / 2)
}

/// The band between `from` and `to` across the line of `b` (signed distances, left positive).
pub fn band(b: &Bend, from: f64, to: f64) -> Ring {
    let (dx, dy) = ((b.b - b.a).x as f64, (b.b - b.a).y as f64);
    let l = dx.hypot(dy);
    let mid = (from + to) / 2.0;
    let shift = Point::from_f(-dy / l * mid, dx / l * mid);
    // A line drawn to the board edge reaches past it, so rounding leaves no thread of board.
    let past = Point::from_f(dx / l * END_REACH, dy / l * END_REACH);
    edge_band(
        b.a + shift - past,
        b.b + shift + past,
        ((to - from) / 2.0).ceil() as Coord,
    )
}

fn strip(board: &Board, c: &Construction, cover: &Covering, whole: &PolySet, b: &Bend) -> Strip {
    let theta = b.angle.abs().to_radians();
    let up = b.angle > 0.0;
    let measure = |half: f64| {
        let area = PolySet::from_rings(vec![band(b, -half, half)]).intersection(whole);
        let mut top = Coord::MAX;
        let mut bottom = Coord::MIN;
        let mut max_thickness = 0;
        let mut sections = Vec::new();
        for (k, a) in c.areas.iter().enumerate() {
            if a.outline.intersection(&area).is_empty() {
                continue;
            }
            let s = cover.section(a, &area);
            top = top.min(s.top);
            bottom = bottom.max(s.bottom());
            max_thickness = max_thickness.max(s.max_thickness);
            sections.push((k, s));
        }
        if sections.is_empty() {
            (top, bottom) = (0, board.stackup.thickness());
            max_thickness = board.stackup.max_thickness();
        }
        (area, top, bottom, max_thickness, sections)
    };
    // The construction the bend crosses sets its length, and its length what it crosses.
    let (_, top, bottom, ..) = measure((theta * b.radius as f64 / 2.0).max(1.0));
    let depth = |t: Coord| b.neutral.map_or(t as f64 / 2.0, |n| n as f64);
    let length = theta * (b.radius as f64 + depth(bottom - top));
    let (area, top, bottom, max_thickness, sections) = measure(length / 2.0);
    let neutral = depth(bottom - top);
    let (dx, dy) = ((b.b - b.a).x as f64, (b.b - b.a).y as f64);
    let l = dx.hypot(dy);
    Strip {
        length: theta * (b.radius as f64 + neutral),
        thickness: bottom - top,
        max_thickness,
        neutral,
        height: if up {
            -(top as f64 + neutral)
        } else {
            -(bottom as f64 - neutral)
        },
        area,
        sections,
        across: (-dy / l, dx / l),
        on_line: b.a.to_f(),
    }
}

impl Folds {
    pub fn of(board: &Board, c: &Construction, cover: &Covering) -> Folds {
        let bends = &board.flex.bends;
        let whole = board_area(board);
        let mut issues = Vec::new();
        let strips: Vec<Option<Strip>> = bends
            .iter()
            .enumerate()
            .map(|(k, b)| {
                let at = midpoint(b);
                let mut wrong = |m: String| {
                    issues.push(Issue::error("bend-shape", Subject::Bend(k as u32), at, m));
                };
                if b.a == b.b {
                    wrong(format!("bend `{}` has a line of zero length", b.name));
                } else if b.radius <= 0 {
                    wrong(format!("bend `{}` needs an inside radius above zero", b.name));
                } else if !(b.angle != 0.0 && b.angle.abs() <= 180.0) {
                    wrong(format!(
                        "bend `{}` has an angle of {}°; a bend is up to 180° either way and not zero",
                        b.name, b.angle
                    ));
                } else if b.neutral.is_some_and(|n| n < 0) {
                    wrong(format!("bend `{}` has a negative neutral depth", b.name));
                } else {
                    return Some(strip(board, c, cover, &whole, b));
                }
                None
            })
            .collect();
        for (i, a) in strips.iter().enumerate() {
            for (j, b) in strips.iter().enumerate().skip(i + 1) {
                let (Some(a), Some(b)) = (a, b) else { continue };
                let both = a.area.intersection(&b.area);
                if wider_than(&both, super::construction::SEAM_TOL) {
                    issues.push(Issue::error(
                        "bend-overlap",
                        Subject::Bend(j as u32),
                        inside(&both),
                        format!(
                            "bends `{}` and `{}` curve the same part of the board; `{}` takes {} mm across its line and `{}` {} mm",
                            bends[i].name,
                            bends[j].name,
                            bends[i].name,
                            to_mm(a.length.round() as Coord),
                            bends[j].name,
                            to_mm(b.length.round() as Coord)
                        ),
                    ));
                }
            }
        }
        let cut = PolySet::from_rings(
            strips
                .iter()
                .zip(bends)
                .filter_map(|(s, b)| {
                    let h = s.as_ref()?.length / 2.0;
                    Some(band(b, -h, h))
                })
                .collect(),
        );
        let islands: Vec<PolySet> = whole
            .difference(&cut)
            .polys
            .into_iter()
            .map(|p| PolySet { polys: vec![p] })
            .filter(|i| wider_than(i, MIN_CONTACT / 10))
            .collect();
        let joints = joints(bends, &strips, &islands, &mut issues);
        let mut out = Folds {
            parent: vec![None; islands.len()],
            steps: steps(board, &mut issues),
            strips,
            islands,
            fixed: None,
            order: Vec::new(),
            issues,
        };
        out.hang(board, &joints);
        out.check_states(board);
        out
    }

    /// Finds the fixed island and hangs the others from it.
    fn hang(&mut self, board: &Board, joints: &[Joint]) {
        if board.flex.bends.is_empty() {
            return;
        }
        let Some(folding) = &board.flex.folding else {
            self.issues.push(
                Issue::error(
                    "fold-fixed",
                    Subject::Bend(0),
                    midpoint(&board.flex.bends[0]),
                    "the board has bends, but nothing says which part stays still; add `folding = { fixed = <footprint> }`".into(),
                )
                .warning(),
            );
            return;
        };
        let at = match &folding.fixed {
            FixedAt::Point(p) => *p,
            FixedAt::Footprint(r) => match board.footprint_by_ref(r) {
                Some(f) => f.at,
                None => {
                    self.issues.push(Issue::error(
                        "fold-fixed",
                        Subject::Folding,
                        midpoint(&board.flex.bends[0]),
                        format!("the fixed footprint `{r}` is not on the board"),
                    ));
                    return;
                }
            },
        };
        let Some(fixed) = self
            .islands
            .iter()
            .position(|i| i.contains(at) != Some(false))
        else {
            self.issues.push(Issue::error(
                "fold-fixed",
                Subject::Folding,
                at,
                "the fixed point is off the board or inside a bend; name a part of the board that stays flat".into(),
            ));
            return;
        };
        self.fixed = Some(fixed);
        let mut seen = BTreeSet::from([fixed]);
        let mut queue = VecDeque::from([fixed]);
        let mut closing = Vec::new();
        while let Some(i) = queue.pop_front() {
            self.order.push(i);
            for j in joints {
                let next = if j.right == i {
                    j.left
                } else if j.left == i {
                    j.right
                } else {
                    continue;
                };
                if seen.insert(next) {
                    self.parent[next] = Some((*j, i));
                    queue.push_back(next);
                } else if self.parent[i].is_none_or(|(_, p)| p != next) {
                    closing.push((*j, i, next));
                }
            }
        }
        // An island reached two ways must land in one place whichever way it is reached.
        let full = |k: usize| board.flex.bends[k].angle;
        let pose = self.pose(&full);
        let mut told = BTreeSet::new();
        for (j, i, next) in closing {
            let (Some(from), Some(to)) = (pose[i], pose[next]) else {
                continue;
            };
            let there = from.after(&self.swing(&j, i, full(j.bend)));
            let p = inside(&self.islands[next]);
            let probe = [p.x as f64, p.y as f64, 0.0];
            let (a, b) = (there.apply(probe), to.apply(probe));
            let gap = (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f64>().sqrt();
            if gap > 1_000.0 && told.insert(j.bend) {
                self.issues.push(
                    Issue::error(
                        "fold-loop",
                        Subject::Bend(j.bend as u32),
                        p,
                        format!(
                            "the board closes a loop through bend `{}`, and folding pulls its ends {} mm apart",
                            board.flex.bends[j.bend].name,
                            to_mm(gap.round() as Coord)
                        ),
                    )
                    .measured(gap, 0.0),
                );
            }
        }
    }

    /// The motion of the island past `j`, seen from the island `from`, at `degrees`.
    fn swing(&self, j: &Joint, from: usize, degrees: f64) -> Motion3 {
        let Some(s) = &self.strips[j.bend] else {
            return Motion3::STILL;
        };
        let sign = if from == j.right { 1.0 } else { -1.0 };
        self.curl(j.bend, sign, degrees, s.length)
    }

    /// The motion of the strip of `bend` at `along` (nm) from its near edge, with the bend at
    /// `degrees` and the near island still. `sign` is 1 when the near island is on the right
    /// of `a → b`, -1 when it is on the left.
    pub fn curl(&self, bend: usize, sign: f64, degrees: f64, along: f64) -> Motion3 {
        let Some(s) = &self.strips[bend] else {
            return Motion3::STILL;
        };
        if degrees == 0.0 || along <= 0.0 {
            return Motion3::STILL;
        }
        let (ux, uy) = (s.across.0 * sign, s.across.1 * sign);
        let rho = s.length / degrees.to_radians();
        let along = along.min(s.length);
        let (sin, cos) = (along / rho).sin_cos();
        // Turns `u` toward +z.
        let r = [
            [
                1.0 + (cos - 1.0) * ux * ux,
                (cos - 1.0) * ux * uy,
                -sin * ux,
            ],
            [
                (cos - 1.0) * ux * uy,
                1.0 + (cos - 1.0) * uy * uy,
                -sin * uy,
            ],
            [sin * ux, sin * uy, cos],
        ];
        let edge = self.edge(bend, sign);
        let flat = [edge[0] + along * ux, edge[1] + along * uy, edge[2]];
        let turned = Motion3 { r, t: [0.0; 3] }.rotate(flat);
        let end = [
            edge[0] + rho * sin * ux,
            edge[1] + rho * sin * uy,
            edge[2] + rho * (1.0 - cos),
        ];
        Motion3 {
            r,
            t: std::array::from_fn(|k| end[k] - turned[k]),
        }
    }

    /// The island a piece of a strip hangs from, with the side it is on (as [`Folds::curl`]
    /// takes it). `None` when no island there is joined to the fixed one.
    pub fn near_island(&self, bend: usize, piece: usize) -> Option<(usize, f64)> {
        self.parent.iter().flatten().find_map(|(j, from)| {
            (j.bend == bend && j.piece == piece)
                .then(|| (*from, if *from == j.right { 1.0 } else { -1.0 }))
        })
    }

    /// How far across the strip of `bend` a point is from the edge on its near side, nm.
    pub fn along(&self, bend: usize, sign: f64, p: (f64, f64)) -> f64 {
        let Some(s) = &self.strips[bend] else {
            return 0.0;
        };
        let e = self.edge(bend, sign);
        ((p.0 - e[0]) * s.across.0 + (p.1 - e[1]) * s.across.1) * sign
    }

    /// A point of the neutral surface where the strip leaves the island on its near side.
    fn edge(&self, bend: usize, sign: f64) -> [f64; 3] {
        let s = self.strips[bend].as_ref().expect("a strip");
        let c = s.on_line;
        let h = s.length / 2.0 * sign;
        [c.0 - s.across.0 * h, c.1 - s.across.1 * h, s.height]
    }

    /// Each island's motion with bend `k` at `angle(k)` degrees. `None` for an island nothing
    /// joins to the fixed one, and for every island when nothing is fixed.
    pub fn pose(&self, angle: &dyn Fn(usize) -> f64) -> Vec<Option<Motion3>> {
        let mut out = vec![None; self.islands.len()];
        for &i in &self.order {
            out[i] = match self.parent[i] {
                None => Some(Motion3::STILL),
                Some((j, p)) => {
                    out[p].map(|from: Motion3| from.after(&self.swing(&j, p, angle(j.bend))))
                }
            };
        }
        out
    }

    /// Each island's motion in a named state.
    pub fn state_pose(&self, board: &Board, state: &FoldState) -> Vec<Option<Motion3>> {
        self.pose(&|k| state_angle(&board.flex.bends[k], state))
    }

    /// Each island's motion part way through folding: `done` whole steps, then `part` (0 to 1)
    /// of the next.
    pub fn step_pose(&self, board: &Board, done: usize, part: f64) -> Vec<Option<Motion3>> {
        self.pose(&|k| self.step_angle(board, k, done, part))
    }

    /// The angle of bend `k` part way through folding, as [`Folds::step_pose`] takes it.
    pub fn step_angle(&self, board: &Board, k: usize, done: usize, part: f64) -> f64 {
        board.flex.bends[k].angle * self.step_share(k, done, part)
    }

    /// How much of its turn (0 to 1) bend `k` has made part way through folding.
    pub fn step_share(&self, k: usize, done: usize, part: f64) -> f64 {
        match self.steps.iter().position(|s| s.contains(&k)) {
            Some(s) if s < done => 1.0,
            Some(s) if s == done => part.clamp(0.0, 1.0),
            _ => 0.0,
        }
    }

    /// The island at a point of the flat pattern.
    pub fn island_at(&self, p: Point) -> Option<usize> {
        self.islands
            .iter()
            .position(|i| i.contains(p) != Some(false))
    }

    fn check_states(&mut self, board: &Board) {
        for (k, s) in board.flex.states.iter().enumerate() {
            for (name, a) in &s.angles {
                let Some(b) = board.bend(name) else { continue };
                let (mut lo, mut hi) = (b.angle.min(0.0), b.angle.max(0.0));
                if let Some(Duty::Repeated(m)) = &b.duty {
                    lo = lo.min(m.from).min(m.to);
                    hi = hi.max(m.from).max(m.to);
                }
                let wrong = if s.kind == FoldKind::Flat && *a != 0.0 {
                    Some("a flat state has every bend at zero".to_owned())
                } else if *a < lo || *a > hi {
                    Some(format!("the bend moves between {lo}° and {hi}°"))
                } else {
                    None
                };
                if let Some(why) = wrong {
                    self.issues.push(Issue::error(
                        "fold-state",
                        Subject::State(k as u32),
                        midpoint(b),
                        format!("fold state `{}` puts bend `{name}` at {a}°; {why}", s.name),
                    ));
                }
            }
        }
    }
}

/// The angle a bend has in a state.
pub fn state_angle(b: &Bend, s: &FoldState) -> f64 {
    match s.angles.iter().find(|(n, _)| *n == b.name) {
        Some((_, a)) => *a,
        None if s.kind == FoldKind::Flat => 0.0,
        None => b.angle,
    }
}

/// The bends of each step. Bends no step names are reported.
fn steps(board: &Board, issues: &mut Vec<Issue>) -> Vec<Vec<usize>> {
    let bends = &board.flex.bends;
    let written: &[FoldStep] = board.flex.folding.as_ref().map_or(&[], |f| &f.steps);
    if written.is_empty() {
        return (0..bends.len()).map(|k| vec![k]).collect();
    }
    let mut seen: BTreeMap<usize, usize> = BTreeMap::new();
    let mut out = Vec::new();
    for (n, s) in written.iter().enumerate() {
        let mut step = Vec::new();
        for name in &s.bends {
            let Some(k) = bends.iter().position(|b| b.name == *name) else {
                continue; // reported by `names`
            };
            if let Some(first) = seen.insert(k, n) {
                issues.push(Issue::error(
                    "fold-order",
                    Subject::Folding,
                    midpoint(&bends[k]),
                    format!(
                        "bend `{name}` folds in step {} and again in step {}",
                        first + 1,
                        n + 1
                    ),
                ));
            } else {
                step.push(k);
            }
        }
        out.push(step);
    }
    for (k, b) in bends.iter().enumerate() {
        if !seen.contains_key(&k) {
            issues.push(Issue::error(
                "fold-order",
                Subject::Bend(k as u32),
                midpoint(b),
                format!("no folding step folds bend `{}`", b.name),
            ));
        }
    }
    out
}

/// The islands each piece of each strip joins. A piece with one island on both sides, or
/// none on one side, can't fold and is reported.
fn joints(
    bends: &[Bend],
    strips: &[Option<Strip>],
    islands: &[PolySet],
    issues: &mut Vec<Issue>,
) -> Vec<Joint> {
    let mut out = Vec::new();
    for (k, (s, b)) in strips.iter().zip(bends).enumerate() {
        let Some(s) = s else { continue };
        let h = s.length / 2.0;
        // A thin band just outside each long edge, as wide as the piece it touches.
        let beside = |piece: &PolySet, from: f64, to: f64| -> Vec<usize> {
            let near = PolySet::from_rings(vec![band(b, from, to)]);
            let reach = crate::geom::poly::inflate(&piece.rings(), 4_000, 1_000);
            let near = near.intersection(&reach);
            islands
                .iter()
                .enumerate()
                .filter(|(_, i)| {
                    let touch = i.intersection(&near).bbox();
                    !touch.is_empty()
                        && (touch.width() as f64).hypot(touch.height() as f64) > MIN_CONTACT as f64
                })
                .map(|(n, _)| n)
                .collect()
        };
        let mut fault = |at: Point, m: String| {
            issues.push(Issue::error("bend-span", Subject::Bend(k as u32), at, m));
        };
        if s.area.is_empty() {
            fault(midpoint(b), format!("bend `{}` is off the board", b.name));
        }
        for (n, p) in s.area.polys.iter().enumerate() {
            let piece = PolySet {
                polys: vec![p.clone()],
            };
            let at = inside(&piece);
            let right = beside(&piece, -h - 3_000.0, -h - 1_000.0);
            let left = beside(&piece, h + 1_000.0, h + 3_000.0);
            if right.is_empty() || left.is_empty() {
                fault(
                    at,
                    format!(
                        "bend `{}` needs {:.3} mm of board across its line, and the board ends inside it",
                        b.name,
                        s.length * 1e-6
                    ),
                );
            } else if right.iter().any(|i| left.contains(i)) {
                fault(
                    at,
                    format!(
                        "the line of bend `{}` doesn't cross the board from edge to edge, so nothing can fold",
                        b.name
                    ),
                );
            } else {
                for &r in &right {
                    for &l in &left {
                        out.push(Joint {
                            bend: k,
                            piece: n,
                            right: r,
                            left: l,
                        });
                    }
                }
            }
        }
    }
    out
}
