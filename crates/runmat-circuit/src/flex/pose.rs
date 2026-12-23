//! The board folded into a pose: where every point of the flat pattern goes.
//!
//! [`Folds`] gives each island's rigid motion. This adds the strips between them, whose points
//! run round the bend at their own distance along it, so a track, a film or a land drawn on
//! the flat pattern lands on the folded board with no gap at the bend's edges.

use super::fold::{Folds, Motion3};
use crate::elab::Severity;
use crate::geom::poly::PolySet;
use crate::geom::Point;
use crate::layout::Board;
use serde::{Deserialize, Serialize};

/// Which pose of the board is asked for.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PoseRequest {
    #[default]
    Flat,
    /// A `fold_state` of the layout, by name.
    State { name: String },
    /// Every bend at its full angle.
    Folded,
    /// Part way from flat to a pose: `done` whole folding steps, then `part` (0 to 1) of the
    /// next. Each step turns its bends to their angle in the fold state `to`, or to their full
    /// angle without one.
    Step {
        done: usize,
        part: f64,
        #[serde(default)]
        to: Option<String>,
    },
}

impl PoseRequest {
    /// The pose a name asks for: `flat`, `folded`, or one of the layout's fold states. A state
    /// the layout calls `flat` or `folded` is that state.
    pub fn named(board: &Board, name: &str) -> PoseRequest {
        let state = board.flex.states.iter().any(|s| s.name == name);
        match name {
            "" => PoseRequest::Flat,
            "flat" if !state => PoseRequest::Flat,
            "folded" if !state => PoseRequest::Folded,
            _ => PoseRequest::State { name: name.into() },
        }
    }

    /// The names [`PoseRequest::named`] takes for `board` beside `flat`: its fold states, and
    /// `folded` when it has bends.
    pub fn offered(board: &Board) -> Vec<String> {
        let mut names: Vec<String> = board.flex.states.iter().map(|s| s.name.clone()).collect();
        if !board.flex.bends.is_empty() && !names.iter().any(|n| n == "folded") {
            names.push("folded".into());
        }
        names
    }
}

/// The angle of every bend, degrees, in a pose that isn't part way.
fn target_angles(board: &Board, request: &PoseRequest) -> Result<Vec<f64>, String> {
    let bends = &board.flex.bends;
    Ok(match request {
        PoseRequest::State { name } => {
            let state = board
                .flex
                .states
                .iter()
                .find(|s| s.name == *name)
                .ok_or_else(|| format!("the layout has no fold state `{name}`"))?;
            bends
                .iter()
                .map(|b| super::fold::state_angle(b, state))
                .collect()
        }
        PoseRequest::Folded => bends.iter().map(|b| b.angle).collect(),
        PoseRequest::Flat | PoseRequest::Step { .. } => vec![0.0; bends.len()],
    })
}

/// The rigid island or the curved strip a point of the flat pattern is on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Place {
    Island(usize),
    /// One connected piece of a bend's strip.
    Strip {
        bend: usize,
        piece: usize,
    },
}

/// A board's motion in one pose.
#[derive(Clone, Debug)]
pub struct Pose<'a> {
    folds: &'a Folds,
    /// Per island.
    islands: Vec<Motion3>,
    /// Per bend, degrees.
    angles: Vec<f64>,
}

impl<'a> Pose<'a> {
    /// The pose `request` asks for, or why the board can't fold into it.
    pub fn of(board: &Board, folds: &'a Folds, request: &PoseRequest) -> Result<Pose<'a>, String> {
        let bends = &board.flex.bends;
        let angles: Vec<f64> = match request {
            PoseRequest::Flat | PoseRequest::Folded | PoseRequest::State { .. } => {
                target_angles(board, request)?
            }
            PoseRequest::Step { done, part, to } => {
                let to = match to {
                    Some(name) => PoseRequest::State { name: name.clone() },
                    None => PoseRequest::Folded,
                };
                let there = target_angles(board, &to)?;
                (0..bends.len())
                    .map(|k| there[k] * folds.step_share(k, *done, *part))
                    .collect()
            }
        };
        if angles.iter().any(|a| *a != 0.0) {
            // A board whose folding doesn't hold together has no folded shape to show.
            let fault = folds.issues.iter().find(|i| i.severity == Severity::Error);
            if let Some(i) = fault {
                return Err(i.message.clone());
            }
            if folds.fixed.is_none() {
                return Err("nothing says which part of the board stays still; add `folding = { fixed = <footprint> }`".into());
            }
        }
        let islands = folds
            .pose(&|k| angles[k])
            .into_iter()
            .map(|m| m.unwrap_or(Motion3::STILL))
            .collect();
        Ok(Pose {
            folds,
            islands,
            angles,
        })
    }

    pub fn is_flat(&self) -> bool {
        self.angles.iter().all(|a| *a == 0.0)
    }
    /// The angle of bend `k` in this pose, degrees.
    pub fn angle(&self, k: usize) -> f64 {
        self.angles[k]
    }

    /// How the strip at `place` curves: the height of its axis, the radius of its neutral
    /// surface (nm, negative when it turns down) and the direction across its bend line.
    /// `None` on an island, and on a strip that lies flat.
    pub fn curve(&self, place: Place) -> Option<(f64, f64, (f64, f64))> {
        let Place::Strip { bend, piece } = place else {
            return None;
        };
        self.folds.near_island(bend, piece)?;
        let s = self.folds.strips[bend].as_ref()?;
        let angle = self.angles[bend];
        (angle != 0.0).then(|| {
            let rho = s.length / angle.to_radians();
            (s.height + rho, rho, s.across)
        })
    }

    /// Every place of the board with the part of the flat pattern it covers.
    pub fn places(&self) -> Vec<(Place, PolySet)> {
        let islands = self
            .folds
            .islands
            .iter()
            .enumerate()
            .map(|(k, a)| (Place::Island(k), a.clone()));
        let strips = self.folds.strips.iter().enumerate().flat_map(|(bend, s)| {
            let polys = s.as_ref().map_or(&[][..], |s| &s.area.polys);
            polys.iter().enumerate().map(move |(piece, p)| {
                let area = PolySet {
                    polys: vec![p.clone()],
                };
                (Place::Strip { bend, piece }, area)
            })
        });
        islands.chain(strips).collect()
    }

    pub fn place_at(&self, p: Point) -> Option<Place> {
        if let Some(k) = self.folds.island_at(p) {
            return Some(Place::Island(k));
        }
        self.places()
            .into_iter()
            .find(|(_, a)| a.contains(p) != Some(false))
            .map(|(place, _)| place)
    }

    /// The motion of the board at `p` of the flat pattern (nm), taken as a point of `place`: the
    /// island's, or the tangent frame of the strip there.
    pub fn motion(&self, place: Place, p: (f64, f64)) -> Motion3 {
        match place {
            Place::Island(k) => self.islands[k],
            Place::Strip { bend, piece } => {
                let Some((from, sign)) = self.folds.near_island(bend, piece) else {
                    return Motion3::STILL;
                };
                let along = self.folds.along(bend, sign, p);
                self.islands[from].after(&self.folds.curl(bend, sign, self.angles[bend], along))
            }
        }
    }

    /// Where a point of the flat pattern goes, nm. Heights are up from the primary stackup's
    /// top face.
    pub fn apply(&self, place: Place, p: [f64; 3]) -> [f64; 3] {
        self.motion(place, (p[0], p[1])).apply(p)
    }
}
