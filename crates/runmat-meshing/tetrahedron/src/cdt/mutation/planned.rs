//! A cavity replacement planned against the current topology without changing it. The view
//! reads the topology as the replacement would leave it, so a caller can evaluate the result of
//! an insertion (its created cells, their adjacency and the retained cells it reconnects) and
//! decline it without writing or rolling back any cell.
use super::replace::ReplacementPlan;
use super::storage::{MutableTetrahedron, TopologyMutationError};
use super::TopologyMutation;
use crate::cdt::insertion::topology_access::{TetrahedralTopology, TetrahedronRef};
use crate::cdt::DelaunayVolumeNode;
use runmat_geometry_core::PersistentEntityId;
use runmat_meshing_core::StableDigest;
use std::collections::{BTreeMap, BTreeSet};

/// The exact cells, slots and neighbor updates that [`TopologyMutation::replace_cavity`] would
/// commit for the same arguments.
pub(in crate::cdt) struct PlannedCavity {
    plan: ReplacementPlan,
}

impl PlannedCavity {
    /// Created slots in creation order, as `replace_cavity` returns them.
    pub(in crate::cdt) fn created(&self) -> &[u32] {
        &self.plan.created
    }
    pub(in crate::cdt) fn removed(&self) -> &BTreeSet<u32> {
        &self.plan.removed
    }
}

impl TopologyMutation {
    /// [`Self::replace_cavity`]'s checks and slot assignment, without the commit.
    pub(in crate::cdt) fn plan_cavity_replacement(
        &self,
        removed: &BTreeSet<u32>,
        created: Vec<([u32; 4], Option<PersistentEntityId>)>,
    ) -> Result<PlannedCavity, TopologyMutationError> {
        self.prepare_cavity_replacement(removed, created, &BTreeSet::new())
            .map(|plan| PlannedCavity { plan })
    }
}

/// The topology as a planned cavity replacement would leave it.
pub(in crate::cdt) struct PlannedTopology<'a> {
    base: &'a TopologyMutation,
    removed: &'a BTreeSet<u32>,
    created: BTreeMap<u32, &'a MutableTetrahedron>,
    reconnected: BTreeMap<u32, [Option<u32>; 4]>,
    final_len: usize,
}

impl<'a> PlannedTopology<'a> {
    pub(in crate::cdt) fn new(base: &'a TopologyMutation, planned: &'a PlannedCavity) -> Self {
        let plan = &planned.plan;
        let mut reconnected = BTreeMap::new();
        for &(neighbor, opposite, replacement) in &plan.external_neighbors {
            let neighbors = reconnected.entry(neighbor).or_insert_with(|| {
                base.tetrahedron(neighbor)
                    .expect("planned external neighbor is active")
                    .neighbors
            });
            neighbors[opposite] = Some(replacement);
        }
        Self {
            base,
            removed: &plan.removed,
            created: plan
                .tetrahedra
                .iter()
                .map(|(index, cell)| (*index, cell))
                .collect(),
            reconnected,
            final_len: plan.final_len,
        }
    }
}

impl TetrahedralTopology for PlannedTopology<'_> {
    fn nodes(&self) -> &[DelaunayVolumeNode] {
        &self.base.nodes
    }
    fn tetrahedron_slot_count(&self) -> usize {
        self.final_len
    }
    fn tetrahedron(&self, index: u32) -> Option<TetrahedronRef<'_>> {
        if let Some(cell) = self.created.get(&index) {
            return Some(TetrahedronRef {
                vertex_indices: cell.vertex_indices,
                neighbors: cell.neighbors,
                region_id: &cell.region_id,
            });
        }
        if self.removed.contains(&index) {
            return None;
        }
        let cell = self.base.tetrahedron(index)?;
        Some(TetrahedronRef {
            vertex_indices: cell.vertex_indices,
            neighbors: self
                .reconnected
                .get(&index)
                .copied()
                .unwrap_or(cell.neighbors),
            region_id: &cell.region_id,
        })
    }
    fn vertex_star(&self, vertex: u32) -> Vec<u32> {
        let mut star = self
            .base
            .vertex_stars
            .get(vertex as usize)
            .map(|star| {
                star.iter()
                    .copied()
                    .filter(|index| !self.removed.contains(index))
                    .collect::<BTreeSet<_>>()
            })
            .unwrap_or_default();
        star.extend(
            self.created
                .iter()
                .filter(|(_, cell)| cell.vertex_indices.contains(&vertex))
                .map(|(index, _)| *index),
        );
        star.into_iter().collect()
    }
    fn node_index(&self, identity: StableDigest) -> Option<u32> {
        TetrahedralTopology::node_index(self.base, identity)
    }
}
