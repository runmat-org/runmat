//! Size refinement against the shared accepted volume state. Candidate cavities
//! and quality deltas remain local; canonical publication is outside this owner.
use super::*;
use crate::cdt::insertion::prepare_delaunay_volume_node_insertion_with_prepared_barriers_from_hint;
use crate::cdt::insertion::topology_access::TetrahedralTopology;
use crate::cdt::volume_quality::{working::QualityCursor, QualityObjective};
use crate::cdt::volume_state::{
    InsertionPlan, SearchState, VolumeStateError, VolumeStateErrorKind, VolumeStateOptions,
    WorkingState,
};
use std::collections::BTreeSet;

const MAXIMUM_BATCH_SIZE: usize = 128;
/// A created cell above the ceiling fails the first progress clause.
const ABOVE_CEILING_REJECTION: &str = super::admission::REFINEMENT_REJECTION;
/// Relative margin of the ceiling over the current worst refinement ratio. It is far above the
/// rounding of a scaled metric and the width of a violation bin, so a created cell above the
/// ceiling lands in a bin higher than every current cell.
const CEILING_MARGIN: f64 = 1.0 / 65_536.0;

const CANDIDATES_PER_SOURCE_WINDOW: usize = 16;

/// The refinement violation ratio above which a created cell is worse than every current cell.
fn ceiling(quality: &crate::cdt::volume_quality::working::WorkingVolumeQuality) -> f64 {
    quality
        .worst(QualityObjective::Refinement)
        .map_or(f64::INFINITY, |cell| {
            cell.refinement_violation_ratio * (1.0 + CEILING_MARGIN)
        })
}
#[derive(Default)]
pub(in crate::cdt) struct WorkingRefinement {
    after: Option<QualityCursor>,
    progress_policy: super::admission::RefinementProgressPolicy,
    probe_before_repair: bool,
    /// Sources whose every candidate was rejected, until a change reaches them.
    exhausted: super::rejection_memo::RejectionMemo,
}
pub(in crate::cdt) enum WorkingRefinementProgress {
    Accepted(Vec<DelaunayVolumeNode>),
    Yielded,
    Blocked,
}
impl From<DelaunayVolumeRefinementStepOptions> for VolumeStateOptions {
    fn from(options: DelaunayVolumeRefinementStepOptions) -> Self {
        Self {
            insertion: options.insertion,
            cancellation_check_interval: options.candidate.cancellation_check_interval,
        }
    }
}
impl From<VolumeStateError> for DelaunayVolumeRefinementStepError {
    fn from(failure: VolumeStateError) -> Self {
        let kind = match failure.kind {
            VolumeStateErrorKind::Accounting(cause) => {
                DelaunayVolumeRefinementStepErrorKind::Accounting(cause)
            }
            VolumeStateErrorKind::InvalidOptions => {
                DelaunayVolumeRefinementStepErrorKind::InvalidOptions
            }
            VolumeStateErrorKind::InvalidInput => {
                DelaunayVolumeRefinementStepErrorKind::InvalidInput
            }
            VolumeStateErrorKind::InvalidTopology => {
                DelaunayVolumeRefinementStepErrorKind::InvalidTopology
            }
            VolumeStateErrorKind::InvalidQuality => {
                DelaunayVolumeRefinementStepErrorKind::InvalidQuality
            }
            VolumeStateErrorKind::ResourceLimit => {
                DelaunayVolumeRefinementStepErrorKind::ResourceLimit
            }
            VolumeStateErrorKind::InvalidProvenance => {
                DelaunayVolumeRefinementStepErrorKind::InvalidProvenance
            }
            VolumeStateErrorKind::Cancelled => DelaunayVolumeRefinementStepErrorKind::Cancelled,
        };
        super::insertion::error(kind, failure.reason)
    }
}
impl WorkingRefinement {
    /// Complete convergence owns both terminal bounds, unlike a standalone subdivision.
    pub(in crate::cdt) fn coupled() -> Self {
        Self {
            after: None,
            progress_policy: super::admission::RefinementProgressPolicy::Coupled,
            probe_before_repair: true,
            exhausted: Default::default(),
        }
    }
    /// An accepted repair changes candidate geometry and invalidates the cursor. Its changes,
    /// the boxes `changes` of every accepted repair on `topology`, reach remembered sources
    /// near them; sources elsewhere stay remembered.
    pub(in crate::cdt) fn repaired(
        &mut self,
        changes: &[crate::cdt::mutation::Bounds],
        topology: &crate::cdt::mutation::TopologyMutation,
    ) {
        self.after = None;
        self.probe_before_repair = true;
        for bounds in changes {
            self.exhausted
                .changed(*bounds, || super::rejection_memo::domain(topology));
        }
    }
    pub(in crate::cdt) fn step(
        &mut self,
        state: &mut WorkingState<'_>,
        options: DelaunayVolumeRefinementStepOptions,
        remaining: u64,
        cancellation: &dyn MeshingCancellationSignal,
    ) -> Result<WorkingRefinementProgress, DelaunayVolumeRefinementStepError> {
        super::validate_options(options.candidate).map_err(super::insertion::candidate_error)?;
        if remaining == 0 {
            return Err(super::insertion::error(
                DelaunayVolumeRefinementStepErrorKind::ResourceLimit,
                "coupled refinement exhausted its insertion budget",
            ));
        }
        let yield_after_source =
            self.probe_before_repair && state.quality().worst(QualityObjective::Shape).is_some();
        let maximum = MAXIMUM_BATCH_SIZE.min(usize::try_from(remaining).unwrap_or(usize::MAX));
        let mut work = CandidateWork::new(options.candidate, cancellation);
        let mut excluded = BTreeSet::new();
        let mut attempts = 0_u64;
        let mut rejected = 0_u64;
        let mut rejection_reasons = std::collections::BTreeMap::<&'static str, u64>::new();
        // Rejections decided by a created cell above the ceiling, before the closure.
        let mut rejected_above_worst = 0_u64;
        let mut replayed = 0_u64;
        // Candidates whose insertion could not be planned and was applied as a trial.
        let mut unplanned = 0_u64;
        let mut pass_constructed = false;
        let mut complete_pass = self.after.is_none();
        loop {
            let window = state.quality().refinement_window(self.after, maximum);
            if window.is_empty() {
                if self.after.take().is_some() {
                    if complete_pass
                        && (!pass_constructed
                            || !excluded.is_empty()
                                && state.quality().worst(QualityObjective::Shape).is_some())
                    {
                        return Ok(WorkingRefinementProgress::Blocked);
                    }
                    pass_constructed = false;
                    complete_pass = true;
                    continue;
                }
                return Ok(WorkingRefinementProgress::Blocked);
            }
            // Only the bounded scheduling window is copied. Each actual trial
            // uses current topology and the shared resolved-field quality owner.
            let sources = window
                .into_iter()
                .map(|(cursor, source)| (cursor, source.node_identities))
                .collect::<Vec<_>>();
            let mut batch = state.trial();
            let mut inserted = Vec::new();
            for (cursor, identities) in sources {
                if !work.can_construct() {
                    break;
                }
                self.after = Some(cursor);
                // Earlier accepted points can remove this cell or alter its
                // graded metric. Never construct from a stale copied record.
                let Some(source) = batch.quality().quality_for_cell(identities).cloned() else {
                    continue;
                };
                let mut source_key = identities;
                source_key.sort_unstable();
                // A source whose candidates were all rejected for local reasons is rejected again
                // while nothing near it changed; replay that outcome instead of rebuilding it.
                let remembered = self
                    .exhausted
                    .replay(&source_key, || {
                        super::rejection_memo::domain(batch.topology())
                    })
                    .map(|memo| (memo.attempts, memo.identities.clone()));
                if let Some((source_attempts, source_identities)) = remembered {
                    attempts += source_attempts;
                    rejected += source_attempts;
                    replayed += source_attempts;
                    // A replay constructs nothing new. A complete pass of replays would repeat
                    // itself, so it is blocked instead of rebuilding the same rejections until the
                    // candidate budget runs out. A replay is not the probe that yields to shape
                    // repair either: nothing near the source changed, so the next source is
                    // tried. Otherwise every repair would rescan the same exhausted sources at
                    // the top of the spectrum and hand straight back.
                    excluded.extend(source_identities);
                    continue;
                }
                let mut source_bounds = super::rejection_memo::empty_bounds();
                let mut source_identities = Vec::new();
                let mut source_attempts = 0_u64;
                let mut source_local = true;
                let mut source_accepted = false;
                if let Some(cell) = batch
                    .topology()
                    .tetrahedron_index(source.node_identities.map(|id| {
                        batch
                            .topology()
                            .node_index(id)
                            .expect("current quality corner")
                    }))
                {
                    super::rejection_memo::include_cell_ring(
                        &mut source_bounds,
                        batch.topology(),
                        cell,
                    );
                }
                for _ in 0..CANDIDATES_PER_SOURCE_WINDOW {
                    if !work.can_construct() {
                        break;
                    }
                    let candidate =
                        match super::candidate::construct_candidate_on_topology(
                            batch.topology(),
                            &source,
                            batch.quality_options(),
                            &[],
                            &excluded,
                            &mut work,
                        ) {
                            Ok(candidate) => candidate,
                            Err(failure)
                                if matches!(failure.kind,
                            DelaunayVolumeRefinementCandidateErrorKind::NumericalFailure |
                            DelaunayVolumeRefinementCandidateErrorKind::InvalidCandidate) =>
                            {
                                break
                            }
                            Err(failure) => return Err(super::insertion::candidate_error(failure)),
                        };
                    pass_constructed = true;
                    attempts += 1;
                    source_attempts += 1;
                    source_identities.push(candidate.node.identity);
                    super::rejection_memo::include(
                        &mut source_bounds,
                        candidate.node.coordinates_m.canonical_value(),
                    );
                    let vertices = source.node_identities.map(|id| {
                        batch
                            .topology()
                            .node_index(id)
                            .expect("current quality corner")
                    });
                    let hint = batch.topology().tetrahedron_index(vertices);
                    let insertion = match prepare_delaunay_volume_node_insertion_with_prepared_barriers_from_hint(
                        batch.topology(), candidate.node, batch.preparation().protected_facets(), true,
                        hint, options.insertion, cancellation,
                    ) {
                        Ok(insertion) => insertion,
                        Err(failure) if matches!(failure.kind,
                            crate::cdt::DelaunayInsertionErrorKind::InvalidNode |
                            crate::cdt::DelaunayInsertionErrorKind::InvalidTopology |
                            crate::cdt::DelaunayInsertionErrorKind::PointOutsideTopology) => {
                                excluded.insert(candidate.node.identity); rejected += 1;
                                *rejection_reasons.entry("insertion rejected").or_default() += 1;
                                report_rejection(attempts, rejected, "insertion", &failure.reason, &source);
                                continue;
                            },
                        Err(failure) => return Err(super::insertion::insertion_error(failure)),
                    };
                    let node = insertion.node;
                    for &cell in &insertion.removed {
                        super::rejection_memo::include_cell_ring(
                            &mut source_bounds,
                            batch.topology(),
                            cell,
                        );
                    }
                    // This snapshots changed priority bins, not the mesh/field.
                    // The nested transaction includes complete grading support
                    // and legalization edits, and rolls both owners back on reject.
                    let parent = batch.quality().capture_spectrum();
                    // Decide a rejection from the planned cavity and quality records before
                    // changing either owner. The plan is exact or absent; an accepted or
                    // unplanned candidate is applied below and decided as before. A created cell worse than every current cell by the margin puts a new
                    // highest bin into the refinement spectrum, which fails the first progress
                    // clause. That is decided from the created cells alone, before the
                    // grading-cap closure and, for an applied trial, before the quality update.
                    let ceiling = ceiling(batch.quality());
                    #[cfg(test)]
                    let ceiling = if planned_decisions::enabled() {
                        ceiling
                    } else {
                        f64::INFINITY
                    };
                    #[cfg(test)]
                    let footprint = planned_decisions::footprint(&batch);
                    let plan = batch.plan_prepared(&insertion, options, ceiling, cancellation);
                    #[cfg(test)]
                    let plan = match plan {
                        InsertionPlan::Planned(_) if !planned_decisions::enabled() => {
                            InsertionPlan::Unplanned
                        }
                        plan => plan,
                    };
                    let (planned, plan) = match plan {
                        InsertionPlan::Planned(plan) => (
                            Some(self.progress_policy.rejection(&plan.progress, &parent)),
                            Some(plan),
                        ),
                        InsertionPlan::AboveCeiling => {
                            rejected_above_worst += 1;
                            (Some(Some(ABOVE_CEILING_REJECTION)), None)
                        }
                        InsertionPlan::Unplanned => {
                            unplanned += 1;
                            (None, None)
                        }
                    };
                    #[cfg(test)]
                    planned_decisions::record(
                        planned,
                        footprint != planned_decisions::footprint(&batch),
                    );
                    if let Some(Some(reason)) = planned {
                        source_local &= reason != super::admission::NONLOCAL_REJECTION;
                        #[cfg(test)]
                        planned_decisions::check_rejection(
                            &mut batch,
                            insertion,
                            options,
                            self.progress_policy,
                            &parent,
                            reason,
                            cancellation,
                        );
                        excluded.insert(candidate.node.identity);
                        rejected += 1;
                        *rejection_reasons.entry(reason).or_default() += 1;
                        report_rejection(attempts, rejected, "quality_spectrum", reason, &source);
                        continue;
                    }
                    let mut trial = batch.trial();
                    let trace_start = trial.topology().active_edits().len();
                    // An accepted plan's quality records are written as planned, not rebuilt.
                    let inserted_trial = match plan {
                        Some(plan) => trial
                            .insert_planned(insertion, plan, options, cancellation)
                            .map(|()| true),
                        None => {
                            trial.insert_prepared_within(insertion, options, ceiling, cancellation)
                        }
                    };
                    let within = match inserted_trial {
                        Ok(within) => within,
                        Err(failure) => {
                            if matches!(
                                failure.kind,
                                VolumeStateErrorKind::InvalidTopology
                                    | VolumeStateErrorKind::InvalidInput
                                    | VolumeStateErrorKind::InvalidQuality
                            ) {
                                excluded.insert(candidate.node.identity);
                                rejected += 1;
                                *rejection_reasons.entry("trial rejected").or_default() += 1;
                                report_rejection(
                                    attempts,
                                    rejected,
                                    "trial",
                                    &failure.reason,
                                    &source,
                                );
                                continue;
                            }
                            return Err(failure.into());
                        }
                    };
                    if !within {
                        // Test builds completed the quality update; check the skipped decision.
                        #[cfg(test)]
                        assert_eq!(
                            self.progress_policy.rejection(trial.quality(), &parent),
                            Some(ABOVE_CEILING_REJECTION),
                            "a created cell above the ceiling must fail refinement progress"
                        );
                        drop(trial);
                        rejected_above_worst += 1;
                        excluded.insert(candidate.node.identity);
                        rejected += 1;
                        *rejection_reasons
                            .entry(ABOVE_CEILING_REJECTION)
                            .or_default() += 1;
                        report_rejection(
                            attempts,
                            rejected,
                            "quality_spectrum",
                            ABOVE_CEILING_REJECTION,
                            &source,
                        );
                        continue;
                    }
                    let applied = self.progress_policy.rejection(trial.quality(), &parent);
                    #[cfg(test)]
                    if let Some(planned) = planned {
                        assert_eq!(planned, applied, "planned and applied decisions differ");
                    }
                    if let Some(reason) = applied {
                        source_local &= reason != super::admission::NONLOCAL_REJECTION;
                        excluded.insert(candidate.node.identity);
                        rejected += 1;
                        *rejection_reasons.entry(reason).or_default() += 1;
                        report_rejection(attempts, rejected, "quality_spectrum", reason, &source);
                        continue;
                    }
                    let changed = trial.topology().edit_bounds(trace_start);
                    trial.commit();
                    self.exhausted
                        .changed(changed, || super::rejection_memo::domain(batch.topology()));
                    source_accepted = true;
                    inserted.push(node);
                    tracing::debug!(target:"runmat_meshing_tetrahedron::refinement::provisional",
                        accepted_count=inserted.len(), "local refinement provisional point admitted");
                    // Rejection facts only describe the preceding unchanged state.
                    excluded.clear();
                    break;
                }
                if !source_accepted && source_local && work.can_construct() {
                    self.exhausted.remember(
                        source_key,
                        source_bounds,
                        source_identities,
                        source_attempts,
                    );
                }
                // One existing source window is enough to expose a shape
                // dependency. Preserve the admitted work limit: exhaustion
                // remains an error, never a handoff that bypasses admission.
                if inserted.is_empty() && yield_after_source && work.can_construct() {
                    drop(batch);
                    self.probe_before_repair = false;
                    tracing::info!(
                        attempts,
                        rejected,
                        "size frontier yielded to coupled repair"
                    );
                    return Ok(WorkingRefinementProgress::Yielded);
                }
            }
            if !inserted.is_empty() {
                let change = batch.commit_prepared(cancellation)?;
                state.rebase_committed(change);
                self.probe_before_repair = true;
                let (shape_violations, refinement_violations) = state.quality().violation_counts();
                tracing::info!(
                    attempts,
                    rejected,
                    shape_violations,
                    refinement_violations,
                    cells = state.quality().cell_count(),
                    candidate_evaluations = work.evaluations(),
                    rejected_above_worst,
                    replayed_rejections = replayed,
                    unplanned,
                    remembered_sources = self.exhausted.len(),
                    accepted_count = inserted.len(),
                    "local refinement batch admitted"
                );
                return Ok(WorkingRefinementProgress::Accepted(inserted));
            }
            drop(batch);
            if !work.can_construct() {
                return Err(super::insertion::error(DelaunayVolumeRefinementStepErrorKind::ResourceLimit,
                    format!("working refinement exhausted candidate work after {attempts} attempts and {rejected} rejections; rejection reasons {rejection_reasons:?}")));
            }
        }
    }
}

/// Bounded live diagnosis of an unchanged search; never a reason to accept a
/// candidate or modify its quality policy. Avoid per-predicate/per-cell logging.
fn report_rejection(
    attempts: u64,
    rejected: u64,
    phase: &str,
    reason: &str,
    source: &DelaunayTetrahedronQuality,
) {
    if attempts == 1 || attempts.is_multiple_of(128) {
        tracing::info!(attempts, rejected, phase, reason,
            source = ?source.node_identities,
            refinement_violation = source.refinement_violation_ratio,
            metric_edge = source.maximum_metric_edge_length,
            radius_edge = source.metric_radius_edge_ratio,
            "local refinement search progress");
    }
}

/// Test-build record of planned decisions. Every planned rejection is also applied and decided
/// the old way, and every planned acceptance is compared with the applied decision, so each
/// candidate in every test checks that the planned decision equals apply-then-rollback.
#[cfg(test)]
pub(in crate::cdt) mod planned_decisions {
    use super::*;
    use crate::cdt::volume_quality::working::SpectrumDelta;
    use crate::cdt::volume_state::WorkingTrial;
    use std::cell::Cell;

    #[derive(Clone, Copy, Default, Debug, PartialEq)]
    pub(in crate::cdt) struct Counts {
        pub unplanned: u64,
        pub planned_accepted: u64,
        pub planned_rejected: u64,
        /// Planned rejections whose apply-then-rollback decision was checked equal.
        pub rejections_checked: u64,
        /// Plans that left the edit trace, node, cell or quality-record inventory changed.
        pub planning_mutations: u64,
    }
    thread_local! {
        static COUNTS: Cell<Counts> = Cell::new(Counts::default());
        static DISABLED: Cell<bool> = const { Cell::new(false) };
    }
    /// Turns planned decisions off on this thread (every candidate is applied, as before).
    pub(in crate::cdt) fn set_enabled(enabled: bool) {
        DISABLED.with(|disabled| disabled.set(!enabled));
    }
    pub(super) fn enabled() -> bool {
        !DISABLED.with(Cell::get)
    }
    pub(in crate::cdt) fn take() -> Counts {
        COUNTS.with(|counts| counts.replace(Counts::default()))
    }
    fn update(change: impl FnOnce(&mut Counts)) {
        COUNTS.with(|counts| {
            let mut value = counts.get();
            change(&mut value);
            counts.set(value);
        });
    }
    pub(super) fn footprint(batch: &WorkingTrial<'_, '_>) -> [usize; 5] {
        [
            batch.topology().active_edits().len(),
            batch.topology().nodes.len(),
            batch.topology().active_tetrahedron_count(),
            batch.quality().cell_count(),
            batch.quality().retained_trial_entry_count(),
        ]
    }
    pub(super) fn record(planned: Option<Option<&'static str>>, mutated: bool) {
        update(|counts| {
            match planned {
                None => counts.unplanned += 1,
                Some(None) => counts.planned_accepted += 1,
                Some(Some(_)) => counts.planned_rejected += 1,
            }
            counts.planning_mutations += u64::from(mutated);
        });
    }
    pub(super) fn check_rejection(
        batch: &mut WorkingTrial<'_, '_>,
        insertion: crate::cdt::insertion::PreparedInsertion,
        options: DelaunayVolumeRefinementStepOptions,
        policy: super::super::admission::RefinementProgressPolicy,
        parent: &SpectrumDelta,
        reason: &'static str,
        cancellation: &dyn MeshingCancellationSignal,
    ) {
        let mut trial = batch.trial();
        trial
            .insert_prepared(insertion, options, cancellation)
            .expect("a planned rejection applies");
        let applied = policy.rejection(trial.quality(), parent);
        drop(trial);
        assert_eq!(
            applied,
            Some(reason),
            "planned and applied rejections differ"
        );
        update(|counts| counts.rejections_checked += 1);
    }
}

#[cfg(test)]
mod tests;
