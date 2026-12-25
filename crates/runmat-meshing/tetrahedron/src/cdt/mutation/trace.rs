//! Capture only checked local edits along the active trial branch. Nested
//! rollback truncates rejected steps. These records are data, not transferable
//! admission: retained search seeds must replay through current checked APIs.
use super::{storage::MutableTetrahedron, TopologyMutation};
use crate::cdt::DelaunayVolumeNode;
use runmat_geometry_core::PersistentEntityId;
use runmat_meshing_core::StableDigest;
use std::collections::BTreeSet;
mod history;
pub(in crate::cdt) use history::TopologyEdits;

#[derive(Clone, Debug, PartialEq)]
pub(in crate::cdt) enum TopologyEdit {
    AppendNode(DelaunayVolumeNode),
    ReplaceNode {
        source_identity: StableDigest,
        replacement: DelaunayVolumeNode,
        affected: Vec<[StableDigest; 4]>,
    },
    RelocateCavity {
        replacements: Vec<(StableDigest, DelaunayVolumeNode)>,
        removed: Vec<[StableDigest; 4]>,
        created: Vec<([StableDigest; 4], Option<PersistentEntityId>)>,
    },
    ReplaceCavity {
        removed: Vec<[StableDigest; 4]>,
        created: Vec<([StableDigest; 4], Option<PersistentEntityId>)>,
    },
}

impl TopologyEdit {
    /// Heap bytes of this edit's vectors.
    fn payload_bytes(&self) -> u64 {
        use runmat_meshing_core::resident_bytes::vec_bytes;
        match self {
            Self::AppendNode(_) => 0,
            Self::ReplaceNode { affected, .. } => {
                vec_bytes::<[StableDigest; 4]>(affected.capacity())
            }
            Self::RelocateCavity {
                replacements,
                removed,
                created,
            } => vec_bytes::<(StableDigest, DelaunayVolumeNode)>(replacements.capacity())
                .saturating_add(vec_bytes::<[StableDigest; 4]>(removed.capacity()))
                .saturating_add(
                    vec_bytes::<([StableDigest; 4], Option<PersistentEntityId>)>(
                        created.capacity(),
                    ),
                ),
            Self::ReplaceCavity { removed, created } => vec_bytes::<[StableDigest; 4]>(
                removed.capacity(),
            )
            .saturating_add(
                vec_bytes::<([StableDigest; 4], Option<PersistentEntityId>)>(created.capacity()),
            ),
        }
    }
}

/// An axis-aligned box as (minimum corner, maximum corner); empty when a minimum exceeds its
/// maximum.
pub(in crate::cdt) type Bounds = ([f64; 3], [f64; 3]);

/// Grows `bounds` to contain `point`.
pub(in crate::cdt) fn include_point(bounds: &mut Bounds, point: [f64; 3]) {
    for ((low, high), value) in bounds.0.iter_mut().zip(bounds.1.iter_mut()).zip(point) {
        *low = low.min(value);
        *high = high.max(value);
    }
}

impl TopologyMutation {
    /// The box of the traced edits since `start`: every present corner of the cells they removed
    /// or created, and every appended, replacement or relocated node. A corner the edits removed
    /// or replaced is absent. The edits that remove or move a node (Steiner-node deletion and
    /// relocation) take only unprotected interior nodes, and such a node lies inside the hull of
    /// its star's other corners, which the box contains.
    pub(in crate::cdt) fn edit_bounds(&self, start: usize) -> Bounds {
        use crate::cdt::insertion::topology_access::TetrahedralTopology;
        let mut bounds = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        let mut include = |point: [f64; 3]| include_point(&mut bounds, point);
        let cells = |keys: &mut dyn Iterator<Item = &[StableDigest; 4]>,
                     include: &mut dyn FnMut([f64; 3])| {
            for key in keys {
                for identity in key {
                    if let Some(index) = TetrahedralTopology::node_index(self, *identity) {
                        include(self.nodes[index as usize].coordinates_m.canonical_value());
                    }
                }
            }
        };
        for edit in self.active_edits().iter().skip(start) {
            match edit {
                TopologyEdit::AppendNode(node) => include(node.coordinates_m.canonical_value()),
                TopologyEdit::ReplaceNode {
                    replacement,
                    affected,
                    ..
                } => {
                    include(replacement.coordinates_m.canonical_value());
                    cells(&mut affected.iter(), &mut include);
                }
                TopologyEdit::RelocateCavity {
                    replacements,
                    removed,
                    created,
                } => {
                    for (_, node) in replacements {
                        include(node.coordinates_m.canonical_value());
                    }
                    cells(
                        &mut removed.iter().chain(created.iter().map(|(key, _)| key)),
                        &mut include,
                    );
                }
                TopologyEdit::ReplaceCavity { removed, created } => cells(
                    &mut removed.iter().chain(created.iter().map(|(key, _)| key)),
                    &mut include,
                ),
            }
        }
        bounds
    }
    pub(in crate::cdt) fn enable_edit_trace(&mut self) {
        assert!(
            self.trial_journals.is_empty(),
            "trace policy cannot change inside a trial"
        );
        self.trace_enabled = true;
    }
    pub(in crate::cdt) fn clear_edit_trace(&mut self) {
        assert!(
            self.trial_journals.is_empty(),
            "cannot rebase a speculative edit trace"
        );
        self.edit_trace.clear();
    }
    pub(in crate::cdt) fn active_edits(&self) -> &TopologyEdits {
        assert!(
            self.trace_enabled && !self.trial_journals.is_empty(),
            "capture requires an active traced trial"
        );
        &self.edit_trace
    }
    pub(in crate::cdt) fn capture_edits(&self) -> TopologyEdits {
        let edits = self.active_edits();
        report_retained_history(edits);
        edits.clone()
    }
    pub(in crate::cdt::mutation) fn record_cavity_trace(
        &mut self,
        removed: &BTreeSet<u32>,
        created: &[(u32, MutableTetrahedron)],
    ) {
        if !self.trace_enabled || self.trial_journals.is_empty() {
            return;
        }
        let identities =
            |vertices: [u32; 4]| vertices.map(|vertex| self.nodes[vertex as usize].identity);
        let removed = removed
            .iter()
            .map(|index| {
                identities(
                    self.tetrahedron(*index)
                        .expect("prepared removed cell")
                        .vertex_indices,
                )
            })
            .collect();
        let created = created
            .iter()
            .map(|(_, cell)| (identities(cell.vertex_indices), cell.region_id.clone()))
            .collect();
        self.edit_trace
            .push(TopologyEdit::ReplaceCavity { removed, created });
    }
}

// At most one observation per doubling in a process; no per-edit event inventory.
fn report_retained_history(edits: &TopologyEdits) {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static NEXT_REPORT: AtomicUsize = AtomicUsize::new(512);
    if !tracing::enabled!(tracing::Level::INFO) {
        return;
    }
    let threshold = NEXT_REPORT.load(Ordering::Relaxed);
    if edits.len() < threshold {
        return;
    }
    let next = edits.len().saturating_mul(2);
    if NEXT_REPORT
        .compare_exchange(threshold, next, Ordering::Relaxed, Ordering::Relaxed)
        .is_ok()
    {
        tracing::info!(
            retained_edit_count = edits.len(),
            shared_edit_blocks = edits.block_count(),
            "meshing retained chronological edit history"
        );
    }
}
