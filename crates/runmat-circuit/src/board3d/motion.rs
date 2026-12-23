//! A board folding from flat to a pose, as solids: what a check over the whole motion moves.
//!
//! The rigid parts of the board keep their solids and only change place, so a check makes them
//! once. The strips that bend change shape, so they are made again for each moment.

use super::folded::pieces;
use super::{BoardPiece, LocalBoard, Rigid};
use crate::flex::pose::{Place, PoseRequest};
use crate::flex::FlexModel;
use crate::layout::Board;

/// One moment of the motion.
pub struct FoldFrame {
    /// Where each rigid part is, from its place on the flat board.
    pub islands: Vec<Rigid>,
    /// The pieces on the bends, already in place.
    pub bent: Vec<BoardPiece>,
}

/// A folding step: the bends it turns and the angle each reaches, degrees.
#[derive(Clone, Debug, PartialEq)]
pub struct FoldTurn {
    pub bends: Vec<(String, f64)>,
}

pub struct FoldMotion<'a> {
    flat: LocalBoard<'a>,
    to: Option<String>,
    pub turns: Vec<FoldTurn>,
    /// The footprints on each rigid part, or the region it is in.
    names: Vec<String>,
}

impl<'a> FoldMotion<'a> {
    /// The motion from flat to `pose` (a fold state's name, or `folded`), or why the board
    /// can't make it.
    pub fn of(board: &'a Board, flex: &'a FlexModel, pose: &str) -> Result<Self, String> {
        let still =
            || "folding starts from the flat board; name a pose with a bend in it".to_owned();
        let to = match PoseRequest::named(board, pose) {
            PoseRequest::State { name } => Some(name),
            PoseRequest::Folded => None,
            _ => return Err(still()),
        };
        let flat = LocalBoard::of(board, flex, &PoseRequest::Flat)?;
        let steps = &flex.folds.steps;
        let end = flat.posed(&PoseRequest::Step {
            done: steps.len(),
            part: 0.0,
            to: to.clone(),
        })?;
        let turns: Vec<FoldTurn> = steps
            .iter()
            .map(|s| FoldTurn {
                bends: s
                    .iter()
                    .map(|&k| (board.flex.bends[k].name.clone(), end.pose.angle(k)))
                    .collect(),
            })
            .collect();
        if turns.iter().flat_map(|t| &t.bends).all(|(_, a)| *a == 0.0) {
            return Err(still());
        }
        let mut names = vec![Vec::new(); flex.folds.islands.len()];
        for f in board.footprints.values() {
            if let Some(k) = flex.folds.island_at(f.at) {
                names[k].push(f.reference.clone());
            }
        }
        let names = names
            .into_iter()
            .zip(&flex.folds.islands)
            .map(|(mut refs, area)| {
                refs.sort_by_key(|r| (r.len(), r.clone()));
                refs.truncate(2);
                if refs.is_empty() {
                    let at = crate::flex::construction::inside(area);
                    let region = flex.construction.area_at(at).map(|a| a.name.clone());
                    region.into_iter().collect::<Vec<_>>()
                } else {
                    refs
                }
                .join(" and ")
            })
            .collect();
        Ok(FoldMotion {
            flat,
            to,
            turns,
            names,
        })
    }

    /// The pieces on the rigid parts, on the flat board.
    pub fn rigid(&self) -> Vec<BoardPiece> {
        pieces(&self.flat, &|p| matches!(p, Place::Island(_)))
    }

    /// `at` counts folding steps: 1.5 is half way through the second.
    pub fn frame(&self, at: f64) -> Result<FoldFrame, String> {
        let done = at.max(0.0).floor();
        let local = self.flat.posed(&PoseRequest::Step {
            done: done as usize,
            part: at - done,
            to: self.to.clone(),
        })?;
        Ok(FoldFrame {
            islands: (0..self.names.len())
                .map(|k| local.frame(Place::Island(k), (0.0, 0.0)))
                .collect(),
            bent: pieces(&local, &|p| matches!(p, Place::Strip { .. })),
        })
    }

    /// The rigid part that stays still.
    pub fn still(&self) -> Option<usize> {
        self.flat.flex.folds.fixed
    }

    /// What to call a place: `J1 and U2` for the rigid part under them, `bend lift` for a strip.
    pub fn name(&self, place: Place) -> String {
        match place {
            Place::Island(k) => self.names[k].clone(),
            Place::Strip { bend, .. } => format!("bend {}", self.flat.board.flex.bends[bend].name),
        }
    }

    /// What the 3D view references the board's surface on a place by.
    pub fn item(&self, place: Place) -> String {
        super::flex::part_id(self.flat.board, place)
    }

    /// The longest way across the flat board from one of its places to another, mm. A point
    /// moves at most this far for each radian a bend turns.
    pub fn reach(&self) -> f64 {
        let folds = &self.flat.flex.folds;
        let strips = folds.strips.iter().flatten().map(|s| &s.area);
        let across = |a: &crate::geom::poly::PolySet| {
            let b = a.bbox();
            (b.width() as f64).hypot(b.height() as f64) * 1e-6
        };
        folds.islands.iter().chain(strips).map(across).sum()
    }
}
