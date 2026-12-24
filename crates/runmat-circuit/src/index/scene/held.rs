//! The board's drawing as a client holds it, drawn again only where the board's rows were rebuilt.

use super::{Drawn, Poured};
use crate::index::board::BoardIndex;
use crate::layout::ItemId;
use runmat_types::plane::{scene_parts, Bounds, Item, SceneEdit, Step};
use std::collections::{BTreeSet, HashSet};
use std::ops::Range;
use std::sync::Arc;

/// A row of the board's tables whose items follow from it alone. A part draws its pads' names too,
/// and its pads are rebuilt with it.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum Row {
    Zone(u64),
    Track(u64),
    Pad(String),
    Via(u64),
    Part(String),
}

/// The rows a recompile rebuilt: pours, tracks, vias and parts by ID, parts and their pads by
/// reference. It took every other row from the board before.
#[derive(Default)]
pub struct Rebuilt {
    pub items: BTreeSet<ItemId>,
    pub parts: HashSet<String>,
}

/// The drawing last sent.
pub struct HeldScene {
    items: Vec<Arc<Item>>,
    /// Each row that draws, with its items.
    rows: Vec<(Row, Range<usize>)>,
    copper: Vec<String>,
    poured: Poured,
}

/// A stretch of the next drawing.
pub(super) enum Stretch {
    /// Items of the last drawing.
    Kept(Range<usize>),
    /// Items drawn now.
    Drawn(Range<usize>),
}

/// Which rows of the last drawing the next can take over.
pub(super) struct Reuse<'a> {
    last: &'a HeldScene,
    rebuilt: &'a Rebuilt,
    /// The row after the last one taken over.
    next: usize,
    tracks: bool,
}

impl<'a> Reuse<'a> {
    /// `None` when the copper layers are others, which every pad and via names.
    fn new(
        last: &'a HeldScene,
        rebuilt: &'a Rebuilt,
        copper: &[&str],
        poured: &Poured,
    ) -> Option<Self> {
        (last.copper == copper).then_some(Self {
            last,
            rebuilt,
            next: 0,
            // A pour can turn a track into a plane's connection.
            tracks: last.poured == *poured,
        })
    }

    /// The row's items in the last drawing, if it still draws them.
    pub fn take(&mut self, row: &Row) -> Option<Range<usize>> {
        let rebuilt = match row {
            Row::Zone(id) | Row::Via(id) => self.rebuilt.items.contains(&ItemId(*id)),
            Row::Track(id) => !self.tracks || self.rebuilt.items.contains(&ItemId(*id)),
            Row::Part(name) => self.rebuilt.parts.contains(name),
            // Named after its part: `R1.2`.
            Row::Pad(_) => false,
        };
        if rebuilt {
            return None;
        }
        // The rows between are gone or were drawn again.
        let ahead = self.last.rows[self.next..].iter();
        let skipped = ahead.take_while(|(known, _)| known != row).count();
        let (_, items) = self.last.rows.get(self.next + skipped)?;
        self.next += skipped + 1;
        Some(items.clone())
    }

    pub fn has_part(&self, reference: &str) -> bool {
        !self.rebuilt.parts.contains(reference)
    }
}

impl HeldScene {
    /// The board's drawing, and the edit that takes `last` to it. With `rebuilt`, only those rows of
    /// the board differ from the one `last` draws.
    pub fn next(
        last: Option<&Self>,
        rebuilt: Option<&Rebuilt>,
        board: &BoardIndex,
    ) -> (Self, SceneEdit) {
        let copper = super::copper_layers(board);
        let poured = super::poured(board);
        let reuse = last
            .zip(rebuilt)
            .and_then(|(last, rebuilt)| Reuse::new(last, rebuilt, &copper, &poured));
        let out = Drawn::board(board, &copper, &poured, reuse);
        let fresh: Vec<Arc<Item>> = out.items.into_iter().map(Arc::new).collect();
        let held = last.map_or(&[][..], |last| &last.items);
        let steps: Vec<_> = (out.stretches.iter())
            .map(|stretch| match stretch {
                Stretch::Kept(range) => Step::Kept(range.clone()),
                Stretch::Drawn(range) => Step::Items(&fresh[range.clone()]),
            })
            .collect();
        let parts = scene_parts(held, &steps);
        let items: Vec<Arc<Item>> = (steps.iter())
            .flat_map(|step| match step {
                Step::Kept(range) => &held[range.clone()],
                Step::Items(items) => items,
            })
            .cloned()
            .collect();
        let framed = items
            .iter()
            .filter(|i| !out.outlined || i.layer == "Edge.Cuts");
        let edit = SceneEdit {
            layers: super::order(&copper),
            bounds: Bounds::of(framed.map(|i| &**i)),
            notes: super::notes(board, out.outlined),
            parts,
        };
        let next = Self {
            items,
            rows: out.rows,
            copper: copper.iter().map(|l| (*l).to_owned()).collect(),
            poured,
        };
        (next, edit)
    }
}
