//! One mutable topology owner throughout facet recovery. Read-only support uses
//! maintained incidence; canonical materialization is a provider/output boundary.
use super::*;
use crate::cdt::{
    insertion::topology_access::TetrahedralTopology,
    mutation::{TopologyMutation, TopologyMutationError},
};

pub(super) struct FacetRecoveryWorking {
    topology: TopologyMutation,
    /// The canonical form of `topology` while no edit has touched it since a provider produced
    /// or consumed it. Consecutive canonical providers reuse it instead of re-materializing the
    /// whole complex; every mutable access clears it.
    canonical: Option<DelaunayVolumeTopology>,
    pub(super) segments: Vec<crate::cdt::DelaunayRecoveredSegment>,
    steiner_node_identities: Vec<StableDigest>,
    recovery_passes: u32,
    /// Segment splits recorded while an [`Self::atomic`] scope is open, oldest first. A rollback
    /// undoes the entries its scope added instead of restoring copies of the whole inventory.
    split_journal: Vec<RecordedSplit>,
    atomic_depth: u32,
}

/// One segment split recorded inside an atomic scope.
struct RecordedSplit {
    segment_index: usize,
    /// The node's position in the segment chain after the split.
    position: usize,
    identity: StableDigest,
    /// Whether the split added the identity to the sorted Steiner inventory.
    new_steiner: bool,
}

impl FacetRecoveryWorking {
    pub(super) fn new(source: &DelaunaySegmentRecovery) -> Self {
        Self {
            topology: TopologyMutation::from_canonical(source.topology.clone()),
            canonical: Some(source.topology.clone()),
            segments: source.segments.clone(),
            steiner_node_identities: source.steiner_node_identities.clone(),
            recovery_passes: source.recovery_passes,
            split_journal: Vec::new(),
            atomic_depth: 0,
        }
    }

    /// Existing cavity/refinement providers consume canonical contracts. This
    /// bridge is used only when a local support/flip cannot satisfy the request.
    /// It never becomes the ordinary read or successful local-flip path.
    pub(super) fn canonical_call<T>(
        &mut self,
        constraint_index: u32,
        work: &mut FacetRecoveryWork<'_>,
        provider: impl FnOnce(
            &mut DelaunaySegmentRecovery,
            &mut FacetRecoveryWork<'_>,
        ) -> Result<T, DelaunayFacetRecoveryError>,
    ) -> Result<T, DelaunayFacetRecoveryError> {
        debug_assert_eq!(
            self.atomic_depth, 0,
            "canonical providers run outside atomic scopes"
        );
        let topology = match self.canonical.take() {
            Some(topology) => topology,
            None => self
                .topology
                .snapshot(
                    work.options.segment_recovery.insertion.topology,
                    work.cancellation,
                )
                .map_err(|failure| mutation_error(constraint_index, failure))?,
        };
        let mut source = DelaunaySegmentRecovery {
            topology,
            segments: self.segments.clone(),
            steiner_node_identities: self.steiner_node_identities.clone(),
            recovery_passes: self.recovery_passes,
        };
        // The working mutation is rebuilt from the provider's result below, and every caller
        // ends facet recovery on a provider error. Release it while the provider runs, since the
        // provider builds mutations and canonical copies of its own.
        drop(std::mem::replace(&mut self.topology, released_mutation()));
        let result = provider(&mut source, work)?;
        // Providers replace the canonical topology wholesale and never edit it in place, so the
        // returned value is the canonical form of the rebuilt working topology.
        self.topology = TopologyMutation::from_canonical(source.topology.clone());
        self.canonical = Some(source.topology);
        self.segments = source.segments;
        self.steiner_node_identities = source.steiner_node_identities;
        self.recovery_passes = source.recovery_passes;
        Ok(result)
    }

    pub(super) fn topology(&self) -> &TopologyMutation {
        &self.topology
    }

    /// Runs a local edit and clears the retained canonical form only when the edit reports a
    /// change.
    pub(super) fn edit<R, E>(
        &mut self,
        edit: impl FnOnce(&mut TopologyMutation) -> Result<(R, bool), E>,
    ) -> Result<R, E> {
        let (result, changed) = edit(&mut self.topology)?;
        if changed {
            self.canonical = None;
        }
        Ok(result)
    }

    /// Runs a multi-step local edit as one unit: when `body` reports no change or fails, every
    /// topology edit, segment split and Steiner record it made is undone. `body` must not call
    /// [`Self::canonical_call`], which replaces the topology wholesale.
    pub(super) fn atomic<R>(
        &mut self,
        body: impl FnOnce(&mut Self) -> Result<(R, bool), DelaunayFacetRecoveryError>,
    ) -> Result<R, DelaunayFacetRecoveryError> {
        // The body edits only the working topology, so the retained canonical form is not needed
        // inside it and is valid again after a rollback.
        let canonical = self.canonical.take();
        let journal_start = self.split_journal.len();
        let nodes_before = self.topology.nodes().len();
        self.atomic_depth += 1;
        self.topology.begin_detached_trial();
        let outcome = body(self);
        let keep = matches!(outcome, Ok((_, true)));
        self.topology.finish_detached_trial(keep);
        self.atomic_depth -= 1;
        if keep {
            if self.atomic_depth == 0 {
                self.split_journal.clear();
            }
        } else {
            debug_assert_eq!(self.topology.nodes().len(), nodes_before);
            self.canonical = canonical;
            // Undo newest first, so every recorded position is the one the split produced.
            while self.split_journal.len() > journal_start {
                let split = self
                    .split_journal
                    .pop()
                    .expect("journal entry above the scope start");
                self.segments[split.segment_index]
                    .nodes
                    .remove(split.position);
                if split.new_steiner {
                    if let Ok(index) = self.steiner_node_identities.binary_search(&split.identity) {
                        self.steiner_node_identities.remove(index);
                    }
                }
            }
        }
        outcome.map(|(result, _)| result)
    }

    pub(super) fn record_segment_split(
        &mut self,
        segment_index: usize,
        interval_index: usize,
        node: crate::cdt::DelaunayRecoveredSegmentNode,
    ) -> Result<(), DelaunayFacetRecoveryError> {
        let new_steiner = self
            .steiner_node_identities
            .binary_search(&node.identity)
            .is_err();
        crate::cdt::segment_recovery::record_recovered_segment_split_on(
            &mut self.segments,
            &mut self.steiner_node_identities,
            segment_index,
            interval_index,
            node,
        )
        .map_err(super::segment_error)?;
        if self.atomic_depth > 0 {
            self.split_journal.push(RecordedSplit {
                segment_index,
                position: interval_index + 1,
                identity: node.identity,
                new_steiner,
            });
        }
        Ok(())
    }

    pub(super) fn steiner_node_count(&self) -> usize {
        self.steiner_node_identities.len()
    }

    pub(super) fn support_edges_exist(&self, triangle: [StableDigest; 3]) -> bool {
        triangle_edges(triangle).into_iter().all(|edge| {
            let [Some(first), Some(second)] = edge.map(|id| self.topology.node_index(id)) else {
                return false;
            };
            self.topology.has_edge([first, second])
        })
    }

    pub(super) fn finish(
        self,
        work: &FacetRecoveryWork<'_>,
    ) -> Result<
        (
            DelaunayVolumeTopology,
            Vec<crate::cdt::DelaunayRecoveredSegment>,
        ),
        DelaunayFacetRecoveryError,
    > {
        let topology = self
            .topology
            .freeze(
                work.options.segment_recovery.insertion.topology,
                work.cancellation,
            )
            .map_err(|failure| mutation_error(0, failure))?;
        Ok((topology, self.segments))
    }
}

/// An empty mutation that holds the working slot while a canonical provider runs.
fn released_mutation() -> TopologyMutation {
    TopologyMutation::from_canonical(DelaunayVolumeTopology {
        nodes: Vec::new(),
        tetrahedra: Vec::new(),
        incidence: crate::cdt::DelaunayVolumeIncidence {
            vertex_stars: Vec::new(),
            boundary_facets: Vec::new(),
            regions: Vec::new(),
            unassigned_tetrahedron_indices: Vec::new(),
        },
    })
}

pub(super) fn mutation_error(
    constraint_index: u32,
    failure: TopologyMutationError,
) -> DelaunayFacetRecoveryError {
    use crate::cdt::mutation::TopologyMutationErrorKind;
    let kind = match failure.kind {
        TopologyMutationErrorKind::Cancelled => DelaunayFacetRecoveryErrorKind::Cancelled,
        TopologyMutationErrorKind::ResourceLimit => DelaunayFacetRecoveryErrorKind::ResourceLimit,
        TopologyMutationErrorKind::InvalidTopology => {
            DelaunayFacetRecoveryErrorKind::InvalidTopology
        }
    };
    error(kind, Some(constraint_index), failure.to_string())
}
