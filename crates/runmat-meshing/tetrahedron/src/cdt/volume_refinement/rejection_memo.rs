//! Exhausted refinement sources, remembered until their neighbourhood changes.
//!
//! A candidate's refinement decision reads its cavity, the cells it creates and their neighbours:
//! the comparison is the change's own defect delta, independent of the rest of the batch. When
//! every candidate of a source was rejected for such a local reason, trying the source again
//! repeats the same rejections until an accepted insertion changes cells near it. A source of a
//! long pass over a large violation spectrum would otherwise rebuild the same rejected plans on
//! every pass, which made the pass count times the hopeless sources the dominant cost.
//!
//! The neighbourhood is the closed bounding box of the tried cavities, the source cell and the
//! candidate points. Accepted insertions stamp the boxes of their cavities into a uniform grid
//! of change epochs. A remembered source is replayed as rejected only while no grid bin its box
//! overlaps changed since it was remembered. Cells sharing a vertex have intersecting closed
//! boxes, so any accepted change to a cavity cell, a created cell's neighbour or a cell on the
//! location walk is seen. A repair or a restarted search forgets every source.
use runmat_meshing_core::StableDigest;
use std::collections::BTreeMap;

pub(super) type Bounds = ([f64; 3], [f64; 3]);
type CellKey = [StableDigest; 4];

/// Largest grid side; 64^3 epochs is 2 MiB.
const MAXIMUM_GRID_SIDE: usize = 64;

pub(super) fn empty_bounds() -> Bounds {
    ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3])
}
pub(super) fn include(bounds: &mut Bounds, point: [f64; 3]) {
    for axis in 0..3 {
        bounds.0[axis] = bounds.0[axis].min(point[axis]);
        bounds.1[axis] = bounds.1[axis].max(point[axis]);
    }
}

pub(super) struct Exhausted {
    epoch: u64,
    bounds: Bounds,
    pub(super) identities: Vec<StableDigest>,
    pub(super) attempts: u64,
}

struct ChangeGrid {
    origin: [f64; 3],
    inverse_width: [f64; 3],
    side: usize,
    epochs: Vec<u64>,
}

impl ChangeGrid {
    fn new(domain: Bounds, cells: usize) -> Self {
        let side = ((cells as f64 / 8.0).cbrt() as usize).clamp(1, MAXIMUM_GRID_SIDE);
        let inverse_width = std::array::from_fn(|axis| {
            let extent = domain.1[axis] - domain.0[axis];
            if extent.is_finite() && extent > 0.0 {
                side as f64 / extent
            } else {
                0.0
            }
        });
        Self {
            origin: domain.0,
            inverse_width,
            side,
            epochs: vec![0; side * side * side],
        }
    }
    fn range(&self, bounds: &Bounds) -> [(usize, usize); 3] {
        std::array::from_fn(|axis| {
            let bin = |value: f64| {
                let position = (value - self.origin[axis]) * self.inverse_width[axis];
                if position.is_nan() || position <= 0.0 {
                    0
                } else {
                    (position as usize).min(self.side - 1)
                }
            };
            (bin(bounds.0[axis]), bin(bounds.1[axis]))
        })
    }
    fn bins(&self, bounds: &Bounds) -> impl Iterator<Item = usize> + '_ {
        let [x, y, z] = self.range(bounds);
        let side = self.side;
        (z.0..=z.1).flat_map(move |k| {
            (y.0..=y.1).flat_map(move |j| (x.0..=x.1).map(move |i| (k * side + j) * side + i))
        })
    }
}

#[derive(Default)]
pub(super) struct RejectionMemo {
    grid: Option<ChangeGrid>,
    epoch: u64,
    exhausted: BTreeMap<CellKey, Exhausted>,
}

impl RejectionMemo {
    /// Forget every source; the next use lays a new grid over `domain`.
    pub(super) fn clear(&mut self) {
        self.grid = None;
        self.exhausted.clear();
    }
    fn grid(&mut self, domain: impl FnOnce() -> (Bounds, usize)) -> &mut ChangeGrid {
        self.grid.get_or_insert_with(|| {
            let (bounds, cells) = domain();
            ChangeGrid::new(bounds, cells)
        })
    }
    /// The remembered rejections of `source`, while nothing near it changed.
    pub(super) fn replay(
        &mut self,
        source: &CellKey,
        domain: impl FnOnce() -> (Bounds, usize),
    ) -> Option<&Exhausted> {
        let memo = self.exhausted.get(source)?;
        let (epoch, bounds) = (memo.epoch, memo.bounds);
        let grid = self.grid(domain);
        if grid.bins(&bounds).any(|bin| grid.epochs[bin] > epoch) {
            self.exhausted.remove(source);
            return None;
        }
        self.exhausted.get(source)
    }
    pub(super) fn remember(
        &mut self,
        source: CellKey,
        bounds: Bounds,
        identities: Vec<StableDigest>,
        attempts: u64,
    ) {
        self.exhausted.insert(
            source,
            Exhausted {
                epoch: self.epoch,
                bounds,
                identities,
                attempts,
            },
        );
    }
    /// Stamp an accepted change's neighbourhood.
    pub(super) fn changed(&mut self, bounds: Bounds, domain: impl FnOnce() -> (Bounds, usize)) {
        self.epoch += 1;
        let epoch = self.epoch;
        let grid = self.grid(domain);
        let bins = grid.bins(&bounds).collect::<Vec<_>>();
        for bin in bins {
            grid.epochs[bin] = epoch;
        }
    }
    pub(super) fn len(&self) -> usize {
        self.exhausted.len()
    }
}

use crate::cdt::insertion::topology_access::TetrahedralTopology;
use crate::cdt::mutation::{TopologyEdit, TopologyMutation};

/// Include every corner of `cell` and of its face neighbours.
pub(super) fn include_cell_ring(bounds: &mut Bounds, topology: &TopologyMutation, cell: u32) {
    let Some(tetrahedron) = topology.tetrahedron(cell) else {
        return;
    };
    for neighbor in std::iter::once(Some(cell)).chain(tetrahedron.neighbors) {
        let Some(neighbor) = neighbor.and_then(|index| topology.tetrahedron(index)) else {
            continue;
        };
        for vertex in neighbor.vertex_indices {
            include(
                bounds,
                topology.nodes()[vertex as usize]
                    .coordinates_m
                    .canonical_value(),
            );
        }
    }
}

/// The box of every node of the cells an edit trace removed or created since `start`.
pub(super) fn changed_bounds(topology: &TopologyMutation, start: usize) -> Bounds {
    let mut bounds = empty_bounds();
    let corner = |identity: StableDigest, bounds: &mut Bounds| {
        if let Some(index) = TetrahedralTopology::node_index(topology, identity) {
            include(
                bounds,
                topology.nodes()[index as usize]
                    .coordinates_m
                    .canonical_value(),
            );
        }
    };
    for edit in topology.active_edits().iter().skip(start) {
        match edit {
            TopologyEdit::ReplaceCavity { removed, created } => {
                for key in removed.iter().chain(created.iter().map(|(key, _)| key)) {
                    for identity in key {
                        corner(*identity, &mut bounds);
                    }
                }
            }
            TopologyEdit::AppendNode(node) => {
                include(&mut bounds, node.coordinates_m.canonical_value());
            }
            _ => {
                // Any other edit kind is not produced by a refinement insertion; treat it as a
                // change everywhere so no remembered source survives it.
                return ([f64::NEG_INFINITY; 3], [f64::INFINITY; 3]);
            }
        }
    }
    bounds
}

/// The bounding box of every node and the cell count of `topology`.
pub(super) fn domain(topology: &TopologyMutation) -> (Bounds, usize) {
    let mut bounds = empty_bounds();
    for node in topology.nodes() {
        include(&mut bounds, node.coordinates_m.canonical_value());
    }
    (bounds, topology.active_tetrahedron_count())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(value: u8) -> CellKey {
        [StableDigest([value; 32]); 4]
    }
    fn unit() -> (Bounds, usize) {
        (([0.0; 3], [1.0; 3]), 8 * 8 * 8 * 8)
    }

    #[test]
    fn a_change_near_a_source_forgets_it_and_a_far_change_does_not() {
        let mut memo = RejectionMemo::default();
        memo.remember(key(1), ([0.1; 3], [0.2; 3]), vec![], 3);
        memo.changed(([0.8; 3], [0.9; 3]), unit);
        assert_eq!(
            memo.replay(&key(1), unit).map(|memo| memo.attempts),
            Some(3)
        );
        memo.changed(([0.19; 3], [0.3; 3]), unit);
        assert!(memo.replay(&key(1), unit).is_none());
        assert!(memo.replay(&key(1), unit).is_none());
    }

    #[test]
    fn a_change_before_remembering_does_not_forget() {
        let mut memo = RejectionMemo::default();
        memo.changed(([0.1; 3], [0.2; 3]), unit);
        memo.remember(key(2), ([0.1; 3], [0.2; 3]), vec![], 1);
        assert!(memo.replay(&key(2), unit).is_some());
        memo.clear();
        assert!(memo.replay(&key(2), unit).is_none());
    }
}
