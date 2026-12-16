//! Incremental quality owned beside a working mesh. Trials retain only changed
//! cells; the original spectrum ordering is represented by exact bin counts.
use super::*;
use crate::cdt::topology::VolumeTopologyRead;
use std::{collections::BTreeMap, sync::Arc};
mod context;
mod frontier;
mod grading;
mod output;
mod ranking;
mod resident;
mod slots;
mod trial;
pub(in crate::cdt) use context::PreparedLocalQuality;
pub(in crate::cdt) use frontier::QualityCursor;
use ranking::Ranking;
pub(in crate::cdt) use ranking::SpectrumDelta;
pub(in crate::cdt) use resident::quality_payload_bytes;
pub(in crate::cdt) use trial::QualityTrial;
type CellKey = [StableDigest; 4];
#[cfg(test)]
mod tests;

#[derive(Clone, PartialEq)]
struct Entry {
    quality: DelaunayTetrahedronQuality,
    geometry: [[u64; 3]; 4],
    grading: Option<grading::Dependency>,
}

/// Every record one quality replacement writes, in write order: removals first, then the new or
/// rewritten records.
pub(in crate::cdt) struct QualityPlan {
    removed: Vec<CellKey>,
    entries: Vec<(CellKey, Entry)>,
    scoped_update: Option<ScopedUpdate>,
}
#[cfg(test)]
impl QualityPlan {
    pub(in crate::cdt) fn same_records(&self, other: &Self) -> bool {
        self.removed == other.removed && self.entries == other.entries
    }
}
struct ScopedUpdate {
    work: (usize, usize),
    #[cfg(test)]
    identical_writes: usize,
}

/// The progress facts of a planned change, read as if it were applied to the owner.
pub(in crate::cdt) struct PlannedProgress {
    after: SpectrumDelta,
    creates_all_boundary_refinement_violation: bool,
    /// Largest refinement violation ratio among the cells the change creates (zero if none).
    pub(in crate::cdt) created_refinement_worst: f64,
}

/// The facts a refinement progress policy reads after a change: the owner after an applied
/// change, or a [`PlannedProgress`] for one that was only planned.
pub(in crate::cdt) trait ProgressView {
    fn compare_target(&self, target: &SpectrumDelta, objective: QualityObjective) -> Ordering;
    fn compare_joint_target(&self, target: &SpectrumDelta) -> Ordering;
    fn creates_all_boundary_refinement_violation(&self) -> bool;
}
impl ProgressView for WorkingVolumeQuality {
    fn compare_target(&self, target: &SpectrumDelta, objective: QualityObjective) -> Ordering {
        WorkingVolumeQuality::compare_target(self, target, objective)
    }
    fn compare_joint_target(&self, target: &SpectrumDelta) -> Ordering {
        WorkingVolumeQuality::compare_joint_target(self, target)
    }
    fn creates_all_boundary_refinement_violation(&self) -> bool {
        WorkingVolumeQuality::creates_all_boundary_refinement_violation(self)
    }
}
impl ProgressView for PlannedProgress {
    fn compare_target(&self, target: &SpectrumDelta, objective: QualityObjective) -> Ordering {
        self.after.compare(target, objective)
    }
    fn compare_joint_target(&self, target: &SpectrumDelta) -> Ordering {
        self.after.compare_joint(target)
    }
    fn creates_all_boundary_refinement_violation(&self) -> bool {
        self.creates_all_boundary_refinement_violation
    }
}

pub(in crate::cdt) struct WorkingVolumeQuality {
    cells: BTreeMap<CellKey, Entry>,
    shape: Ranking,
    refinement: Ranking,
    journals: Vec<BTreeMap<CellKey, Option<Arc<Entry>>>>,
    baseline_originals: BTreeMap<CellKey, Option<Arc<Entry>>>,
    /// Cells new since the comparison target whose record is an all-boundary refinement
    /// violation; kept by `replace`, so progress checks need not walk the baseline.
    new_all_boundary_violations: std::collections::BTreeSet<CellKey>,
    comparison_ready: bool,
    repair_floor: Option<u64>,
    last_scoped_update: Option<(usize, usize)>,
    /// Each live cell's grading dependency by topology slot (see `slots`).
    grading_slots: Vec<slots::SlotGrading>,
    /// Cells the last scoped update rewrote with an unchanged record (tests only).
    #[cfg(test)]
    last_scoped_identical_writes: usize,
}

impl WorkingVolumeQuality {
    pub(in crate::cdt) fn new(
        quality: DelaunayVolumeQuality,
        topology: &(impl VolumeTopologyRead + ?Sized),
        options: DelaunayVolumeQualityOptions,
        cancellation: &dyn MeshingCancellationSignal,
    ) -> Result<Self, DelaunayVolumeQualityError> {
        checkpoint(0, options, cancellation)?;
        if topology.nodes().len() as u64 > options.maximum_nodes
            || quality.tetrahedra.len() as u64 > options.maximum_tetrahedra
        {
            return Err(error(
                DelaunayVolumeQualityErrorKind::ResourceLimit,
                None,
                "working quality exceeds its current inventory limit",
            ));
        }
        let mut result = Self {
            cells: BTreeMap::new(),
            shape: Ranking::default(),
            refinement: Ranking::default(),
            journals: Vec::new(),
            baseline_originals: BTreeMap::new(),
            new_all_boundary_violations: std::collections::BTreeSet::new(),
            comparison_ready: false,
            repair_floor: None,
            last_scoped_update: None,
            grading_slots: Vec::new(),
            #[cfg(test)]
            last_scoped_identical_writes: 0,
        };
        for (index, quality) in quality.tetrahedra.into_iter().enumerate() {
            checkpoint(index as u64, options, cancellation)?;
            let geometry = geometry_key(topology, quality.node_identities)?;
            let key = cell_key(quality.node_identities);
            if result.cells.contains_key(&key) {
                return Err(error(
                    DelaunayVolumeQualityErrorKind::InvalidQuality,
                    Some(index),
                    "working quality contains duplicate cells",
                ));
            }
            result.replace(
                key,
                Some(Entry {
                    quality,
                    geometry,
                    grading: None,
                }),
            );
        }
        result.reset_comparison();
        Ok(result)
    }

    /// Set the current accepted state as the target once, outside all trials.
    pub(in crate::cdt) fn reset_comparison(&mut self) {
        assert!(
            self.journals.is_empty(),
            "comparison target cannot change inside a trial"
        );
        self.repair_floor = self
            .shape
            .priorities
            .last_key_value()
            .map(|(rank, _)| rank.0)
            .into_iter()
            .chain(
                self.refinement
                    .priorities
                    .last_key_value()
                    .map(|(rank, _)| rank.0),
            )
            .max();
        self.shape.delta.clear();
        self.refinement.delta.clear();
        self.baseline_originals.clear();
        self.new_all_boundary_violations.clear();
        self.comparison_ready = true;
    }

    pub(in crate::cdt) fn compare_baseline(&self, objective: QualityObjective) -> Ordering {
        self.ranking(objective).compare_baseline()
    }

    pub(in crate::cdt) fn worst(
        &self,
        objective: QualityObjective,
    ) -> Option<&DelaunayTetrahedronQuality> {
        self.ranking(objective)
            .priorities
            .last_key_value()
            .map(|(_, key)| &self.cells[key].quality)
    }

    /// Remaining (shape, refinement) violations; a constant-time diagnostic read.
    pub(in crate::cdt) fn violation_counts(&self) -> (usize, usize) {
        (
            self.shape.priorities.len(),
            self.refinement.priorities.len(),
        )
    }

    /// Heap bytes of the cells' quality records once collected into a canonical vector.
    pub(in crate::cdt) fn handoff_bytes(&self) -> u64 {
        self.cells.values().fold(
            runmat_meshing_core::resident_bytes::vec_bytes::<DelaunayTetrahedronQuality>(
                self.cells.len(),
            ),
            |sum, entry| sum.saturating_add(quality_payload_bytes(&entry.quality)),
        )
    }
    pub(in crate::cdt) fn cell_count(&self) -> usize {
        self.cells.len()
    }
    /// Mutable slots are not canonical quality ordinals: resolve their corners.
    pub(in crate::cdt) fn quality_for_cell(
        &self,
        identities: CellKey,
    ) -> Option<&DelaunayTetrahedronQuality> {
        self.cells
            .get(&cell_key(identities))
            .map(|entry| &entry.quality)
    }
    #[cfg(test)]
    pub(in crate::cdt) fn retained_trial_entry_count(&self) -> usize {
        self.journals.iter().map(BTreeMap::len).sum()
    }

    #[cfg(test)]
    pub(in crate::cdt) fn last_scoped_update_work(&self) -> Option<(usize, usize)> {
        self.last_scoped_update
    }
    #[cfg(test)]
    pub(in crate::cdt) fn last_scoped_identical_writes(&self) -> usize {
        self.last_scoped_identical_writes
    }

    /// Bounded output for a terminal diagnostic. Search ranking uses maintained
    /// deltas; this complete read occurs only after candidate search has failed.
    pub(in crate::cdt) fn diagnostic_spectrum_prefix(
        &self,
        objective: QualityObjective,
        limit: usize,
    ) -> Vec<f64> {
        let mut result = Vec::with_capacity(limit + 1);
        for entry in self.cells.values() {
            let ratio = match objective {
                QualityObjective::Shape => entry.quality.optimization_violation_ratio,
                QualityObjective::Refinement => entry.quality.refinement_violation_ratio,
            };
            if ratio <= 1.0 {
                continue;
            }
            let position = result.partition_point(|value: &f64| value.total_cmp(&ratio).is_gt());
            if position < limit {
                result.insert(position, ratio);
                result.truncate(limit);
            }
        }
        result
    }

    /// Counts are meaningful only against the same unchanged comparison target;
    /// the search owner binds retained deltas to that target's lifetime/revision.
    pub(in crate::cdt) fn capture_spectrum(&self) -> SpectrumDelta {
        SpectrumDelta::capture(self)
    }
    pub(in crate::cdt) fn compare_target(
        &self,
        target: &SpectrumDelta,
        objective: QualityObjective,
    ) -> Ordering {
        target.compare_owner(self, objective)
    }

    #[cfg(test)]
    pub(in crate::cdt) fn into_canonical(
        self,
        topology: &DelaunayVolumeTopology,
        options: DelaunayVolumeQualityOptions,
        cancellation: &dyn MeshingCancellationSignal,
    ) -> Result<DelaunayVolumeQuality, DelaunayVolumeQualityError> {
        self.into_cells(options, cancellation)?
            .summarize(topology, options, cancellation)
    }

    /// Writes a plan built against this unchanged owner, as the replacement that planned it.
    pub(in crate::cdt) fn apply_planned(&mut self, plan: QualityPlan) {
        self.apply_plan(plan);
    }

    fn apply_plan(&mut self, plan: QualityPlan) {
        if let Some(update) = plan.scoped_update {
            self.last_scoped_update = Some(update.work);
            #[cfg(test)]
            {
                self.last_scoped_identical_writes = update.identical_writes;
            }
        }
        for key in plan.removed {
            self.replace(key, None);
        }
        for (key, entry) in plan.entries {
            self.replace(key, Some(entry));
        }
    }

    /// The comparison deltas and the all-boundary check as [`Self::apply_plan`] would leave them,
    /// read without applying the plan. `None` while no comparison target is set (the owner then
    /// tracks no delta).
    pub(in crate::cdt) fn planned_progress(&self, plan: &QualityPlan) -> Option<PlannedProgress> {
        if !self.comparison_ready {
            return None;
        }
        // Net record change per key: `apply_plan` removes, then writes; a key in both keeps
        // the written record.
        let mut after = BTreeMap::<CellKey, Option<&Entry>>::new();
        for key in &plan.removed {
            after.insert(*key, None);
        }
        for (key, entry) in &plan.entries {
            after.insert(*key, Some(entry));
        }
        let mut delta = self.capture_spectrum();
        let mut creates = false;
        let mut created_refinement_worst = 0.0_f64;
        for (key, new) in &after {
            let old = self.cells.get(key);
            if let (None, Some(entry)) = (old, new) {
                created_refinement_worst =
                    created_refinement_worst.max(entry.quality.refinement_violation_ratio);
            }
            for (ranking, objective) in [
                (&mut delta.shape, QualityObjective::Shape),
                (&mut delta.refinement, QualityObjective::Refinement),
            ] {
                for (entry, step) in [(old, -1_i64), (*new, 1)] {
                    let Some(entry) = entry else { continue };
                    let ratio = match objective {
                        QualityObjective::Shape => entry.quality.optimization_violation_ratio,
                        QualityObjective::Refinement => entry.quality.refinement_violation_ratio,
                    };
                    if violates_quality_bound(ratio) {
                        let bin = violation_priority_key(ratio);
                        let count = ranking.entry(bin).or_default();
                        *count += step;
                        if *count == 0 {
                            ranking.remove(&bin);
                        }
                    }
                }
            }
            // A record is new since the comparison target when the target lacked its key.
            let new_since_target = self
                .baseline_originals
                .get(key)
                .map_or(old.is_none(), Option::is_none);
            creates |= new_since_target
                && new.is_some_and(|entry| {
                    entry.quality.boundary_node_count == 4 && entry.quality.requires_refinement()
                });
        }
        creates = creates
            || self
                .new_all_boundary_violations
                .iter()
                .any(|key| !after.contains_key(key));
        Some(PlannedProgress {
            after: delta,
            creates_all_boundary_refinement_violation: creates,
            created_refinement_worst,
        })
    }

    fn ranking(&self, objective: QualityObjective) -> &Ranking {
        match objective {
            QualityObjective::Shape => &self.shape,
            QualityObjective::Refinement => &self.refinement,
        }
    }

    fn replace(&mut self, key: CellKey, entry: Option<Entry>) {
        let old = self.cells.remove(&key);
        if let Some(old) = &old {
            self.unindex_grading(&key, old);
            self.shape.update(
                old,
                key,
                QualityObjective::Shape,
                false,
                self.comparison_ready,
            );
            self.refinement.update(
                old,
                key,
                QualityObjective::Refinement,
                false,
                self.comparison_ready,
            );
        }
        let retain_baseline = self.comparison_ready && !self.baseline_originals.contains_key(&key);
        let retain_undo = self
            .journals
            .iter()
            .any(|journal| !journal.contains_key(&key));
        if retain_baseline || retain_undo {
            // Most accepted cells never need a shared allocation. Move an old
            // record once when it becomes reversible; all live undo owners share it.
            let original = old.map(Arc::new);
            if retain_baseline {
                self.baseline_originals.insert(key, original.clone());
            }
            for journal in &mut self.journals {
                journal.entry(key).or_insert_with(|| original.clone());
            }
        }
        if let Some(entry) = entry {
            self.shape.update(
                &entry,
                key,
                QualityObjective::Shape,
                true,
                self.comparison_ready,
            );
            self.refinement.update(
                &entry,
                key,
                QualityObjective::Refinement,
                true,
                self.comparison_ready,
            );
            self.index_grading(&key, &entry);
            self.cells.insert(key, entry);
        }
        // Undo represents the difference from each live parent's start, not
        // every transient cell ever visited by speculative search.
        for journal in &mut self.journals {
            if journal
                .get(&key)
                .is_some_and(|old| old.as_deref() == self.cells.get(&key))
            {
                journal.remove(&key);
            }
        }
        if self.comparison_ready
            && self
                .baseline_originals
                .get(&key)
                .is_some_and(|old| old.as_deref() == self.cells.get(&key))
        {
            self.baseline_originals.remove(&key);
        }
        let new_all_boundary_violation = self.comparison_ready
            && matches!(self.baseline_originals.get(&key), Some(None))
            && self.cells.get(&key).is_some_and(|entry| {
                entry.quality.boundary_node_count == 4 && entry.quality.requires_refinement()
            });
        if new_all_boundary_violation {
            self.new_all_boundary_violations.insert(key);
        } else {
            self.new_all_boundary_violations.remove(&key);
        }
    }

    pub(in crate::cdt) fn baseline_contains(&self, key: &CellKey) -> bool {
        self.baseline_originals
            .get(key)
            .map_or_else(|| self.cells.contains_key(key), Option::is_some)
    }

    pub(in crate::cdt) fn baseline_successor(&self, key: &CellKey) -> Option<CellKey> {
        use std::ops::Bound::{Excluded, Unbounded};
        let current = self
            .cells
            .range((Excluded(*key), Unbounded))
            .find(|(key, _)| !self.baseline_originals.contains_key(*key))
            .map(|(key, _)| *key);
        let original = self
            .baseline_originals
            .range((Excluded(*key), Unbounded))
            .find(|(_, entry)| entry.is_some())
            .map(|(key, _)| *key);
        match (current, original) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        }
    }
}

fn cell_key(mut identities: CellKey) -> CellKey {
    identities.sort_unstable();
    identities
}

fn geometry_key(
    topology: &(impl VolumeTopologyRead + ?Sized),
    identities: CellKey,
) -> Result<[[u64; 3]; 4], DelaunayVolumeQualityError> {
    let mut result = [[0; 3]; 4];
    for (slot, identity) in identities.into_iter().enumerate() {
        let index = topology.node_index(identity).ok_or_else(|| {
            error(
                DelaunayVolumeQualityErrorKind::InvalidTopology,
                None,
                "working quality corner is absent",
            )
        })?;
        result[slot] = topology
            .node(index)
            .coordinates_m
            .canonical_value()
            .map(ordered_float_key);
    }
    result.sort_unstable();
    Ok(result)
}
