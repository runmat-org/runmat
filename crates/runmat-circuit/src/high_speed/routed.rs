//! Each net's timing and each via's stub, kept between edits of a board.
//!
//! An edit works out again only the vias it can have changed (a via that moved, one whose net's
//! copper by its barrel changed, every via of a net whose pour changed its shape) and the timing of
//! the nets it reached. What it holds equals [`net_timing`](super::delay::net_timing) and
//! [`via_stubs`](super::stubs::via_stubs) of the same board, to the last bit: a net's sum is always
//! taken anew, over its tracks and then its vias in id order.

use super::delay::{DelayModel, Timing};
use super::stubs::{StubModel, ViaStub};
use crate::board_rules::{BoardGraph, BoardRules};
use crate::geom::poly::Polygon;
use crate::layer_set::CopperIndex;
use crate::layout::{Board, ItemId, NetId, Via};
use std::collections::{BTreeMap, BTreeSet};

/// The part of a pour that decides which vias connect to it.
#[derive(Clone, PartialEq)]
struct PourReach {
    net: Option<NetId>,
    layers: Vec<CopperIndex>,
    outline: Polygon,
}

#[derive(Default)]
pub(crate) struct Routed {
    /// What each via adds to its net.
    vias: BTreeMap<ItemId, Timing>,
    stubs: BTreeMap<ItemId, ViaStub>,
    timing: BTreeMap<NetId, Timing>,
    pours: BTreeMap<ItemId, PourReach>,
}

impl Routed {
    /// Every routed net's length and delay.
    pub fn timing(&self) -> &BTreeMap<NetId, Timing> {
        &self.timing
    }

    /// The vias with a stub, in id order.
    pub fn stubs(&self) -> impl Iterator<Item = &ViaStub> {
        self.stubs.values()
    }

    /// Works out every via and net.
    pub fn fill(
        &mut self,
        board: &Board,
        rules: &BoardRules,
        g: &BoardGraph,
        layers_on: impl Fn(&Via) -> Vec<CopperIndex>,
    ) {
        *self = Routed::default();
        let vias = board.vias.keys().copied().collect();
        self.update(board, rules, g, vias, None, layers_on);
    }

    /// Works out `vias` (some may be gone) and `nets` again after an edit, with the vias of every
    /// net whose pours reach elsewhere now. `None` for `nets` takes all of them.
    pub fn update(
        &mut self,
        board: &Board,
        rules: &BoardRules,
        g: &BoardGraph,
        mut vias: BTreeSet<ItemId>,
        nets: Option<&BTreeSet<NetId>>,
        layers_on: impl Fn(&Via) -> Vec<CopperIndex>,
    ) {
        let mut touched = nets.cloned();
        let poured = self.pours_changed(board);
        if let Some(touched) = touched.as_mut() {
            touched.extend(&poured);
        }
        if !poured.is_empty() {
            let of = |v: &&Via| v.net.is_some_and(|n| poured.contains(&n));
            vias.extend(board.vias.values().filter(of).map(|v| v.id));
        }
        let stubs = StubModel::new(&board.stackup);
        let delay = DelayModel::new(&board.stackup);
        for id in vias {
            self.stubs.remove(&id);
            let Some(v) = board.vias.get(&id).filter(|v| v.net.is_some()) else {
                self.vias.remove(&id);
                continue;
            };
            let on = layers_on(v);
            let stub = stubs.as_ref().and_then(|m| m.stub(rules, g, v, &on));
            self.vias.insert(id, delay.via_on(v, &on, stub.as_ref()));
            if let Some(stub) = stub {
                self.stubs.insert(id, stub);
            }
        }
        let wanted = |net: Option<NetId>| {
            net.filter(|n| touched.as_ref().is_none_or(|nets| nets.contains(n)))
        };
        self.timing.retain(|n, _| wanted(Some(*n)).is_none());
        for t in board.tracks.values() {
            let Some(n) = wanted(t.net) else { continue };
            let length = t.length();
            *self.timing.entry(n).or_default() += Timing {
                length,
                delay: delay.track(t.layer, t.width, length),
            };
        }
        for v in board.vias.values() {
            let Some(n) = wanted(v.net) else { continue };
            *self.timing.entry(n).or_default() += self.vias[&v.id];
        }
    }

    /// The nets, before and after, of the pours whose net, layers or outline changed.
    fn pours_changed(&mut self, board: &Board) -> BTreeSet<NetId> {
        let mut nets = BTreeSet::new();
        self.pours.retain(|id, was| {
            let live = board.zones.contains_key(id);
            if !live {
                nets.extend(was.net);
            }
            live
        });
        for z in board.zones.values() {
            let same = self.pours.get(&z.id).is_some_and(|was| {
                was.net == z.net && was.layers == z.layers && was.outline == z.outline
            });
            if same {
                continue;
            }
            let now = PourReach {
                net: z.net,
                layers: z.layers.clone(),
                outline: z.outline.clone(),
            };
            nets.extend(now.net);
            nets.extend(self.pours.insert(z.id, now).and_then(|was| was.net));
        }
        nets
    }
}
