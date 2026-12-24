//! What a run keeps besides copper, so an edit looks only around what it changed: where every hole
//! and footprint is, and each net's timing and via stubs.

use super::copper::hole_place;
use super::*;
use crate::board_rules::{props, BItem, BoardGraph, BoardRules};
use crate::geom::shape::Prim;
use crate::geom::{mm, Coord, Point, Rect};
use crate::high_speed::LayersOn;
use crate::layout::{Board, Footprint, ItemId, Via};
use std::collections::{BTreeMap, BTreeSet};

/// A drilled hole: its center and radius.
#[derive(Clone, Copy)]
pub(super) struct Hole {
    pub at: Point,
    pub radius: Coord,
}

impl Hole {
    fn bbox(&self) -> Rect {
        Rect::new(self.at, self.at).inflate(self.radius)
    }
}

/// The board's holes and footprints by place.
pub(super) struct Placed {
    holes: BTreeMap<BItem, Hole>,
    hole_grid: Grid<BItem>,
    bodies: Grid<ItemId>,
    courtyards: BTreeMap<ItemId, Prim>,
    courtyard_grid: Grid<ItemId>,
}

impl Placed {
    pub fn new() -> Self {
        Placed {
            holes: BTreeMap::new(),
            hole_grid: Grid::new(mm(2.0)),
            bodies: Grid::new(mm(5.0)),
            courtyards: BTreeMap::new(),
            courtyard_grid: Grid::new(mm(5.0)),
        }
    }

    /// Adds the hole of a via or a pad, if it has one.
    pub fn drill(&mut self, board: &Board, o: BItem) {
        let hole = match o {
            BItem::Via(id) => board.vias.get(&id).map(|v| (v.at, v.drill)),
            BItem::Pad(id, k) => board.footprints.get(&id).and_then(|f| {
                f.package.pads.get(k as usize)?.drill.as_ref()?;
                let pad = f.pad(k as usize, board.copper_count())?;
                Some((pad.center, pad.drill?))
            }),
            _ => None,
        };
        if let Some((at, drill)) = hole {
            let hole = Hole {
                at,
                radius: drill / 2,
            };
            self.hole_grid.insert(o, hole.bbox());
            self.holes.insert(o, hole);
        }
    }

    pub fn undrill(&mut self, o: BItem) {
        if self.holes.remove(&o).is_some() {
            self.hole_grid.remove(o);
        }
    }

    pub fn place(&mut self, f: &Footprint) {
        self.bodies.insert(f.id, f.bbox());
        let rings = f.courtyard();
        if !rings.is_empty() {
            let courtyard = Prim::polygon(rings);
            self.courtyard_grid.insert(f.id, courtyard.bbox());
            self.courtyards.insert(f.id, courtyard);
        }
    }

    /// Removes a footprint.
    pub fn lift(&mut self, id: ItemId) {
        self.bodies.remove(id);
        self.courtyard_grid.remove(id);
        self.courtyards.remove(&id);
    }

    /// The footprints within 1 mm of footprint `id`, itself included.
    pub fn beside(&self, id: ItemId) -> impl Iterator<Item = ItemId> {
        let near = self.bodies.bbox(id).map(|b| b.inflate(mm(1.0)));
        let others = near.map(|b| self.bodies.query(&b)).unwrap_or_default();
        others.into_iter().chain([id])
    }

    pub fn courtyard(&self, id: ItemId) -> Option<&Prim> {
        self.courtyards.get(&id)
    }

    /// The courtyards within 1 mm of `p`.
    pub fn courtyards_near(&self, p: &Prim) -> Vec<(ItemId, &Prim)> {
        let near = self.courtyard_grid.query(&p.bbox().inflate(mm(1.0)));
        near.into_iter()
            .map(|id| (id, &self.courtyards[&id]))
            .collect()
    }
}

impl Drc {
    /// The copper layers `via`'s net connects on, from the copper held here.
    fn layers_on(&self, board: &Board, via: &Via) -> Vec<CopperIndex> {
        let mut on = LayersOn::new(via);
        self.index.visit(&on.reach(), |s, _| {
            let copper = self.slot(s);
            if copper.net == via.net && !matches!(copper.owner, BItem::Via(_)) {
                on.copper(&copper.layers, &copper.prim);
            }
        });
        for z in board.zones.values().filter(|z| z.net == via.net) {
            on.pour(&z.layers, &z.outline);
        }
        on.layers()
    }

    pub(super) fn route_all(&mut self, board: &Board, rules: &BoardRules, g: &BoardGraph) {
        let mut routed = std::mem::take(&mut self.routed);
        routed.fill(board, rules, g, |v| self.layers_on(board, v));
        self.routed = routed;
    }

    /// After an edit that reached `vias` (see [`Self::vias_touching`]) and `nets`.
    pub(super) fn route_changed(
        &mut self,
        board: &Board,
        rules: &BoardRules,
        g: &BoardGraph,
        vias: BTreeSet<ItemId>,
        nets: &BTreeSet<NetId>,
    ) {
        let mut routed = std::mem::take(&mut self.routed);
        let on = |v: &Via| self.layers_on(board, v);
        routed.update(board, rules, g, vias, Some(nets), on);
        self.routed = routed;
    }

    /// The vias among `items` and those whose barrel the items' held copper of their net may
    /// touch.
    pub(super) fn vias_touching(&self, items: &BTreeSet<BItem>) -> BTreeSet<ItemId> {
        let mut vias = BTreeSet::new();
        for it in items {
            if let BItem::Via(id) = it {
                vias.insert(*id);
                continue;
            }
            for s in self.owners.get(it).into_iter().flatten() {
                let copper = self.slot(*s);
                self.index.visit(&copper.prim.bbox().inflate(1), |s, _| {
                    let other = self.slot(s);
                    if let (BItem::Via(id), true) = (other.owner, other.net == copper.net) {
                        vias.insert(id);
                    }
                });
            }
        }
        vias
    }

    /// Holes closer than their rule. With `only`, the pairs of those items' holes.
    pub(super) fn check_holes(
        &mut self,
        rules: &BoardRules,
        g: &BoardGraph,
        only: Option<&BTreeSet<BItem>>,
    ) {
        let holes = &self.placed.holes;
        let radius = rules
            .pair
            .max_value_by(props::HOLE_TO_HOLE, |v| v.as_len().unwrap_or(0))
            .unwrap_or(0);
        let mut found = Vec::new();
        let mut check = |a: BItem, h: &Hole| {
            for b in self.placed.hole_grid.query(&h.bbox().inflate(radius)) {
                if a == b {
                    continue;
                }
                let o = &holes[&b];
                found.extend(hole_place(rules, g, (a, h), (b, o)));
                // A full run meets each pair from both ends, and keeps the smaller place.
                if only.is_some_and(|items| !items.contains(&b)) {
                    found.extend(hole_place(rules, g, (b, o), (a, h)));
                }
            }
        };
        match only {
            None => holes.iter().for_each(|(a, h)| check(*a, h)),
            Some(items) => {
                for a in items {
                    if let Some(h) = holes.get(a) {
                        check(*a, h);
                    }
                }
            }
        }
        for f in found {
            self.put(f);
        }
    }
}
