//! Live progress of a local FEA run, as seen by the host.
//!
//! The host's observer travels with [`crate::NativeExecutionConfig`] in a
//! [`ProgressObserverSlot`]. A local study wraps it in a [`ProgressRelay`] (rate limits and
//! heartbeats). Worker processes send their own events as progress frames; the parent decodes
//! them here and forwards them to the same relay:
//!
//! - analysis workers send FEA events (assembly counts, solver iterations, factorization);
//! - meshing workers send work counts, which [`MeshingProgressTracker`] turns into `MeshPrep`
//!   events with model-wide totals through the shared [`MeshingProgressMap`].
use runmat_analysis_fea::execution::AnalysisWorkKind;
use runmat_analysis_fea::progress::meshing::{MeshingPartitionFaces, MeshingProgressMap};
use runmat_analysis_fea::progress::{ProgressRelay, HOST_LOG_METADATA};
use runmat_analysis_fea::{FeaProgressEvent, FeaProgressPhase, FeaProgressStatus};
use runmat_meshing_core::MeshingStageKind;

use crate::protocol::ProgramProgress;
use crate::LocalFeaProgressObserver;

/// The host's progress observer, carried by the execution configuration. It never takes part in
/// configuration equality or serialization.
#[derive(Clone, Default)]
pub struct ProgressObserverSlot(Option<LocalFeaProgressObserver>);

impl ProgressObserverSlot {
    pub fn new(observer: Option<LocalFeaProgressObserver>) -> Self {
        Self(observer)
    }

    pub fn get(&self) -> Option<&LocalFeaProgressObserver> {
        self.0.as_ref()
    }

    pub(crate) fn emit(&self, event: FeaProgressEvent) {
        if let Some(observer) = &self.0 {
            observer(event);
        }
    }
}

impl std::fmt::Debug for ProgressObserverSlot {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_tuple("ProgressObserverSlot")
            .field(&self.0.is_some())
            .finish()
    }
}

impl PartialEq for ProgressObserverSlot {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl Eq for ProgressObserverSlot {}

/// Wraps `observer` in a rate-limiting relay. Native hosts also get heartbeats while the
/// returned guard lives.
pub(crate) fn relay_observer(
    observer: Option<LocalFeaProgressObserver>,
) -> (
    Option<LocalFeaProgressObserver>,
    Option<runmat_analysis_fea::progress::HeartbeatGuard>,
) {
    match observer {
        Some(observer) => {
            let relay = ProgressRelay::new(observer);
            let heartbeat = relay.spawn_heartbeat();
            (Some(relay.handler()), Some(heartbeat))
        }
        None => (None, None),
    }
}

/// Forwards the live counts among an analysis worker's progress frames. The parent owns the
/// run's phase boundaries, so a worker's own `Started` and `Completed` events stay in its log.
///
/// An event marked [`HOST_LOG_METADATA`] (a solver's per-step summary) is also printed as an
/// `info` line of the run log, so a terminal run shows how each step converged without a
/// worker log file or a progress observer.
pub(crate) fn forward_analysis_progress(
    slot: &ProgressObserverSlot,
    records: Vec<ProgramProgress>,
) {
    for event in records
        .iter()
        .filter_map(crate::analysis_progress::decode)
        .filter(|event| event.status == FeaProgressStatus::Advanced)
    {
        if event.metadata.contains_key(HOST_LOG_METADATA) {
            log::info!(target: "runmat::solve", "{}", event.message);
        }
        slot.emit(event);
    }
}

/// What a study does between its solve and its last file.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ResultStep {
    /// Analysis tasks derive fields, outputs and accuracy from the solution.
    Computing,
    /// This process replays the finished study and compares it with its tasks' results.
    Checking,
    Checked,
    /// This process builds the publication.
    Preparing,
    /// The host evaluates the study's own assessment functions, then writes the publication.
    EvaluatingAndSaving,
    Saving,
    /// The publication is committed.
    Saved,
}

impl ResultStep {
    fn describe(self) -> (FeaProgressPhase, FeaProgressStatus, &'static str) {
        use FeaProgressPhase::{ArtifactPersistence, Postprocess};
        use FeaProgressStatus::{Advanced, Completed, Started};
        match self {
            Self::Computing => (
                Postprocess,
                Advanced,
                "Computing fields and outputs from the solution",
            ),
            Self::Checking => (Postprocess, Started, "Checking the results"),
            Self::Checked => (Postprocess, Completed, "Results checked"),
            Self::Preparing => (
                ArtifactPersistence,
                Started,
                "Preparing the results for saving",
            ),
            Self::EvaluatingAndSaving => (
                ArtifactPersistence,
                Advanced,
                "Evaluating the assessment functions and saving the results",
            ),
            Self::Saving => (ArtifactPersistence, Advanced, "Saving the results"),
            Self::Saved => (ArtifactPersistence, Completed, "Results saved"),
        }
    }

    /// Reports the step to the host. No step has a measured share, so none carries a count.
    pub(crate) fn report(self, observer: Option<&LocalFeaProgressObserver>) {
        let (phase, status, message) = self.describe();
        let event = FeaProgressEvent {
            operation: "fea.typed_study".into(),
            phase,
            status,
            message: message.into(),
            current: None,
            total: None,
            fraction: None,
            metadata: Default::default(),
            solver: None,
        };
        runmat_analysis_fea::emit_fea_progress(event.clone());
        if let Some(observer) = observer {
            observer(event);
        }
    }

    /// Reports the step and writes it as an `info` line of the run log.
    pub(crate) fn report_and_log(self, observer: Option<&LocalFeaProgressObserver>) {
        log::info!(target: "runmat::solve", "{}", self.describe().2);
        self.report(observer);
    }
}

/// Where a task stands relative to its study's solve.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum TaskStage {
    /// The study solves, or may solve again after this task.
    Solving,
    /// The study's only solve: everything after it works on the solution.
    OnlySolve,
    /// Works on a finished solution.
    Results,
}

pub(crate) fn task_stage(kind: AnalysisWorkKind) -> TaskStage {
    use AnalysisWorkKind::*;
    match kind {
        SolveThermal
        | SolveFluidSteady
        | SolveElectricalStatic
        | SolveAcousticResponse
        | SolveMagnetostatic
        | SolveMaxwellHarmonic => TaskStage::OnlySolve,
        AssembleAcousticFrequencyResult
        | AssembleStructuralModalResponseSpectrumResult
        | AssembleStructuralRandomResponseResult
        | AssembleStructuralTransientResult
        | AssembleStructuralFrequencyResult
        | RecoverField
        | FinalizeObservationHistory
        | EvaluateObservationPartition
        | ReduceObservationPartitions
        | AssembleObservations
        | EvaluateAccuracy
        | PublishResult => TaskStage::Results,
        SolveNonlinearSolidBlock
        | SolveFluidTransientBlock
        | SolveAcousticHarmonic
        | MaterializeSignal
        | CompileConstraints
        | AssembleOperator
        | Solve
        | ExtractStructuralModes
        | SolveStructuralModalResponseSpectrumDirection
        | SolveStructuralRandomResponseIntervals
        | SolveStructuralBucklingModes
        | PublishState
        | CheckpointObservationHistory
        | PrepareStructuralTransientCheckpointScope
        | SolveStructuralTransientBlock
        | SolveStructuralFrequencyEntry => TaskStage::Solving,
    }
}

/// Sends `MeshPrep` events for meshing stages and worker work counts. The mapping itself is
/// [`MeshingProgressMap`], which every meshing host shares.
#[derive(Default)]
pub(crate) struct MeshingProgressTracker {
    slot: ProgressObserverSlot,
    map: MeshingProgressMap,
}

impl MeshingProgressTracker {
    pub(crate) fn new(slot: ProgressObserverSlot) -> Self {
        Self {
            slot,
            map: MeshingProgressMap::new(),
        }
    }

    /// Registers a stage before it runs and reports what it does.
    pub(crate) fn stage_started(
        &mut self,
        stage: MeshingStageKind,
        partition: MeshingPartitionFaces,
    ) {
        if self.slot.get().is_none() {
            return;
        }
        self.slot.emit(self.map.stage_started(stage, partition));
    }

    /// Marks a finished stage; a finished surface partition counts all of its faces.
    pub(crate) fn stage_completed(
        &mut self,
        stage: MeshingStageKind,
        partition: MeshingPartitionFaces,
    ) {
        if let Some(event) = self.map.stage_completed(stage, partition) {
            self.slot.emit(event);
        }
    }

    pub(crate) fn record(
        &mut self,
        stage: MeshingStageKind,
        partition: MeshingPartitionFaces,
        records: &[ProgramProgress],
    ) {
        if self.slot.get().is_none() {
            return;
        }
        for count in records
            .iter()
            .filter_map(crate::meshing_host::decode_work_count)
        {
            if let Some(event) = self
                .map
                .work_count(Some(stage), Some(partition.index), &count)
            {
                self.slot.emit(event);
            }
        }
    }
}

/// A host workload's partition index and, for a face partition, the faces it admits.
pub(crate) fn partition_faces(
    host: &runmat_meshing_execution::MeshingHostWorkload,
) -> MeshingPartitionFaces {
    let partition = &host.workload.partition;
    let batch = partition.kind == runmat_meshing_core::MeshingPartitionKind::CanonicalEntityBatch;
    MeshingPartitionFaces {
        index: partition.partition_index,
        faces: partition
            .entity_range
            .as_ref()
            .filter(|_| batch)
            .map(|range| range.entity_count),
    }
}

#[cfg(test)]
#[path = "local_progress_tests.rs"]
mod tests;
