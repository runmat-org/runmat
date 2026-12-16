//! A cavity replacement planned against the current topology without changing it. The view
//! reads the topology as the replacement would leave it, so a caller can evaluate the result of
//! an insertion (its created cells, their adjacency and the retained cells it reconnects) and
//! decline it without writing or rolling back any cell. Further replacements (the link flips of
//! a legalization) can be planned on top of the first; the plan then holds their net result.
use super::replace::{boundary_faces, replacement_neighbors, sorted_tetrahedron, ReplacementPlan};
use super::storage::{error, MutableTetrahedron, TopologyMutationError};
use super::TopologyMutation;
use crate::cdt::insertion::topology_access::{TetrahedralTopology, TetrahedronRef};
use crate::cdt::DelaunayVolumeNode;
use runmat_geometry_core::PersistentEntityId;
use runmat_meshing_core::StableDigest;
use std::collections::{BTreeMap, BTreeSet};

/// The exact cells, slots and neighbor updates that [`TopologyMutation::replace_cavity`] would
/// commit for the same arguments, or for the same sequence of replacements.
pub(in crate::cdt) struct PlannedCavity {
    /// Current cells the plan removes; a slot can be removed and then reused by a created cell.
    removed: BTreeSet<u32>,
    /// Created slots: in creation order for one replacement, ascending after a sequence.
    created: Vec<u32>,
    /// The live created cells by slot.
    tetrahedra: BTreeMap<u32, MutableTetrahedron>,
    /// Retained current cells whose neighbors the plan changes.
    reconnected: BTreeMap<u32, [Option<u32>; 4]>,
    /// Slots free in the plan that are not free in the current topology.
    freed: BTreeSet<u32>,
    /// Slots free in the current topology that the plan occupies.
    taken: BTreeSet<u32>,
    final_len: usize,
}

impl PlannedCavity {
    /// Created slots in creation order, as `replace_cavity` returns them, for one replacement;
    /// the live created slots in ascending order after [`Self::replace`].
    pub(in crate::cdt) fn created(&self) -> &[u32] {
        &self.created
    }
    pub(in crate::cdt) fn removed(&self) -> &BTreeSet<u32> {
        &self.removed
    }
    /// The number of active cells the plan leaves in `base`.
    pub(in crate::cdt) fn active_tetrahedron_count(&self, base: &TopologyMutation) -> usize {
        base.active_tetrahedron_count() - self.removed.len() + self.tetrahedra.len()
    }

    fn from_plan(base: &TopologyMutation, plan: ReplacementPlan) -> Self {
        let mut planned = Self {
            removed: BTreeSet::new(),
            created: Vec::new(),
            tetrahedra: BTreeMap::new(),
            reconnected: BTreeMap::new(),
            freed: BTreeSet::new(),
            taken: BTreeSet::new(),
            final_len: base.tetrahedra.len(),
        };
        planned.commit(base, plan);
        planned
    }

    /// Plans [`TopologyMutation::replace_cavity`] for `removed` and `created` on the topology as
    /// this plan leaves it, with the same checks and slot assignment, and adds it to the plan.
    /// Returns the created slots in creation order.
    pub(in crate::cdt) fn replace(
        &mut self,
        base: &TopologyMutation,
        removed: &BTreeSet<u32>,
        created: Vec<([u32; 4], Option<PersistentEntityId>)>,
    ) -> Result<Vec<u32>, TopologyMutationError> {
        let plan = self.prepare(base, removed, created)?;
        let slots = plan.created.clone();
        self.commit(base, plan);
        self.created = self.tetrahedra.keys().copied().collect();
        Ok(slots)
    }

    /// [`TopologyMutation::prepare_cavity_replacement`] without attachments, read through the
    /// planned view.
    fn prepare(
        &self,
        base: &TopologyMutation,
        removed: &BTreeSet<u32>,
        created: Vec<([u32; 4], Option<PersistentEntityId>)>,
    ) -> Result<ReplacementPlan, TopologyMutationError> {
        let view = PlannedTopology::new(base, self);
        if removed.is_empty() || created.is_empty() {
            return Err(error(
                "cavity replacement requires removed and created tetrahedra",
            ));
        }
        for tetrahedron in removed {
            if view.tetrahedron(*tetrahedron).is_none() {
                return Err(error("cavity replacement names an inactive tetrahedron"));
            }
        }
        let mut external = BTreeMap::new();
        for &index in removed {
            let cell = view
                .tetrahedron(index)
                .ok_or_else(|| error("cavity boundary references an inactive tetrahedron"))?;
            for opposite in 0..4 {
                let neighbor = cell.neighbors[opposite];
                if neighbor.is_some_and(|neighbor| removed.contains(&neighbor)) {
                    continue;
                }
                let face = TopologyMutation::face(cell.vertex_indices, opposite);
                let outside = neighbor
                    .map(|neighbor| {
                        let position = view
                            .tetrahedron(neighbor)
                            .ok_or_else(|| error("cavity boundary neighbor is inactive"))?
                            .neighbors
                            .iter()
                            .position(|candidate| *candidate == Some(index))
                            .ok_or_else(|| error("cavity boundary neighbor is not reciprocal"))?;
                        Ok((neighbor, position))
                    })
                    .transpose()?;
                if external.insert(face, outside).is_some() {
                    return Err(error("removed cavity has a nonmanifold boundary face"));
                }
            }
        }
        let expected_interface = external
            .iter()
            .filter_map(|(face, outside)| outside.is_some().then_some(*face))
            .collect::<BTreeSet<_>>();
        let created_len = created.len();
        let oriented = created
            .into_iter()
            .map(|(vertices, region)| {
                base.oriented_vertices(vertices)
                    .map(|vertices| (vertices, region))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let created_boundary = boundary_faces(oriented.iter().map(|(vertices, _)| *vertices))?;
        if !expected_interface.is_subset(&created_boundary) {
            return Err(error(
                "cavity replacement does not reproduce its exact retained interface",
            ));
        }
        let mut created_keys = BTreeSet::new();
        for (vertices, _) in &oriented {
            let key = sorted_tetrahedron(*vertices);
            let retained = |index: &u32| !removed.contains(index);
            let duplicates_retained = base
                .tetrahedron_indices
                .get(&key)
                .is_some_and(|index| retained(index) && !self.removed.contains(index))
                || self.tetrahedra.iter().any(|(index, cell)| {
                    retained(index) && sorted_tetrahedron(cell.vertex_indices) == key
                });
            if duplicates_retained || !created_keys.insert(key) {
                return Err(error(
                    "cavity replacement would create a duplicate tetrahedron",
                ));
            }
        }
        // The lowest free slots of the plan: the current free slots it has not taken, and the
        // slots it freed.
        let mut available = base
            .free_tetrahedra
            .iter()
            .filter(|slot| !self.taken.contains(slot))
            .take(created_len)
            .chain(self.freed.iter().take(created_len))
            .copied()
            .collect::<BTreeSet<_>>();
        while available.len() > created_len {
            available.pop_last();
        }
        available.extend(removed.iter().copied());
        let appended = created_len.saturating_sub(available.len());
        let final_len = self
            .final_len
            .checked_add(appended)
            .filter(|length| *length <= u32::MAX as usize)
            .ok_or_else(|| error("mutable topology exhausted its tetrahedron index space"))?;
        let mut next_append = self.final_len as u32;
        let assigned = (0..oriented.len())
            .map(|_| {
                available.pop_first().unwrap_or_else(|| {
                    let index = next_append;
                    next_append += 1;
                    index
                })
            })
            .collect::<Vec<_>>();
        let (neighbors, external_neighbors) =
            replacement_neighbors(&oriented, &assigned, &external, |neighbor| {
                view.tetrahedron(neighbor)
                    .expect("prepared retained neighbor remains active")
                    .vertex_indices
            })?;
        let tetrahedra = oriented
            .into_iter()
            .zip(assigned.iter().copied())
            .zip(neighbors)
            .map(|(((vertex_indices, region_id), index), neighbors)| {
                (
                    index,
                    MutableTetrahedron {
                        vertex_indices,
                        neighbors,
                        region_id,
                    },
                )
            })
            .collect();
        Ok(ReplacementPlan {
            removed: removed.clone(),
            created: assigned,
            tetrahedra,
            external_neighbors,
            final_len,
        })
    }

    /// [`TopologyMutation::commit_cavity_replacement`] on the plan.
    fn commit(&mut self, base: &TopologyMutation, plan: ReplacementPlan) {
        for slot in &plan.removed {
            if self.tetrahedra.remove(slot).is_none() {
                self.removed.insert(*slot);
                self.reconnected.remove(slot);
            }
            if !self.taken.remove(slot) {
                self.freed.insert(*slot);
            }
        }
        self.final_len = plan.final_len;
        self.created = plan.created;
        for (slot, cell) in plan.tetrahedra {
            if !self.freed.remove(&slot) && base.free_tetrahedra.contains(&slot) {
                self.taken.insert(slot);
            }
            self.tetrahedra.insert(slot, cell);
        }
        for (neighbor, opposite, replacement) in plan.external_neighbors {
            let neighbors = match self.tetrahedra.get_mut(&neighbor) {
                Some(cell) => &mut cell.neighbors,
                None => self.reconnected.entry(neighbor).or_insert_with(|| {
                    base.tetrahedron(neighbor)
                        .expect("planned external neighbor is active")
                        .neighbors
                }),
            };
            neighbors[opposite] = Some(replacement);
        }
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
            .map(|plan| PlannedCavity::from_plan(self, plan))
    }
}

/// The topology as a planned cavity replacement would leave it.
pub(in crate::cdt) struct PlannedTopology<'a> {
    base: &'a TopologyMutation,
    planned: &'a PlannedCavity,
}

impl<'a> PlannedTopology<'a> {
    pub(in crate::cdt) fn new(base: &'a TopologyMutation, planned: &'a PlannedCavity) -> Self {
        Self { base, planned }
    }
}

impl TetrahedralTopology for PlannedTopology<'_> {
    fn nodes(&self) -> &[DelaunayVolumeNode] {
        &self.base.nodes
    }
    fn tetrahedron_slot_count(&self) -> usize {
        self.planned.final_len
    }
    fn tetrahedron(&self, index: u32) -> Option<TetrahedronRef<'_>> {
        if let Some(cell) = self.planned.tetrahedra.get(&index) {
            return Some(TetrahedronRef {
                vertex_indices: cell.vertex_indices,
                neighbors: cell.neighbors,
                region_id: &cell.region_id,
            });
        }
        if self.planned.removed.contains(&index) {
            return None;
        }
        let cell = self.base.tetrahedron(index)?;
        Some(TetrahedronRef {
            vertex_indices: cell.vertex_indices,
            neighbors: self
                .planned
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
                    .filter(|index| !self.planned.removed.contains(index))
                    .collect::<BTreeSet<_>>()
            })
            .unwrap_or_default();
        star.extend(
            self.planned
                .tetrahedra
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
