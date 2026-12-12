//! Per-stage meshing progress lines for the terminal and host log.
//!
//! The meshing workers log in detail to their own log, which a terminal run does not show. The
//! parent prints one `info` line when each stage partition finishes (stage, partition, faces,
//! entity counts, elapsed time) and one line every [`RUNNING_REPORT_INTERVAL`] while a long
//! partition runs, so `runmat run` and `runmat snapshot` report where meshing spends its time.
use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use runmat_meshing_core::MeshingProgress;
use runmat_meshing_execution::PlannedMeshingStage;

/// Interval between "still running" lines for one stage partition.
pub(super) const RUNNING_REPORT_INTERVAL: Duration = Duration::from_secs(30);

#[derive(Default)]
pub(super) struct MeshingConsole {
    /// Latest entity counts and last report time of the partition currently waited on.
    counts: BTreeMap<String, u64>,
    last_report: Option<Instant>,
}

impl MeshingConsole {
    pub(super) fn stage_waiting(&mut self) {
        self.counts.clear();
        self.last_report = Some(Instant::now());
    }

    /// Records a worker progress record; prints a line when the partition has run another
    /// interval without one.
    pub(super) fn progress(
        &mut self,
        stage: &PlannedMeshingStage,
        progress: &MeshingProgress,
        started: Instant,
    ) {
        if !progress.entity_counts.is_empty() {
            self.counts = progress.entity_counts.clone();
        }
        let now = Instant::now();
        if self
            .last_report
            .is_some_and(|last| now.duration_since(last) < RUNNING_REPORT_INTERVAL)
        {
            return;
        }
        self.last_report = Some(now);
        let work = if progress.estimated_work > 0 {
            format!(
                "; work {} of about {}",
                progress.completed_work, progress.estimated_work
            )
        } else {
            String::new()
        };
        log::info!(
            target: "runmat::meshing",
            "meshing: {} still running after {:.0} s{}{}",
            describe(stage),
            started.elapsed().as_secs_f64(),
            work,
            counts(&self.counts),
        );
    }

    pub(super) fn stage_finished(&mut self, stage: &PlannedMeshingStage, elapsed: Duration) {
        log::info!(
            target: "runmat::meshing",
            "meshing: {} finished in {:.1} s{}",
            describe(stage),
            elapsed.as_secs_f64(),
            counts(&self.counts),
        );
        self.counts.clear();
    }

    pub(super) fn stage_reused(stage: &PlannedMeshingStage) {
        log::info!(
            target: "runmat::meshing",
            "meshing: {} reused from the meshing cache",
            describe(stage),
        );
    }
}

/// "SurfaceMesh partition 2/18 (8 faces)", or the stage name alone for a whole stage.
pub(super) fn describe(stage: &PlannedMeshingStage) -> String {
    let host = stage.host();
    let partition = &host.workload.partition;
    let mut text = format!("{:?}", host.workload.stage);
    if partition.partition_count > 1 {
        text.push_str(&format!(
            " partition {}/{}",
            partition.partition_index + 1,
            partition.partition_count
        ));
    }
    let entities = match host.workload.stage {
        runmat_meshing_core::MeshingStageKind::CurveMesh => "edges",
        runmat_meshing_core::MeshingStageKind::SurfaceMesh => "faces",
        _ => "entities",
    };
    if let Some(range) = partition.entity_range.as_ref().filter(|_| {
        partition.kind == runmat_meshing_core::MeshingPartitionKind::CanonicalEntityBatch
    }) {
        text.push_str(&format!(" ({} {entities})", range.entity_count));
    }
    text
}

fn counts(counts: &BTreeMap<String, u64>) -> String {
    if counts.is_empty() {
        return String::new();
    }
    let listed = counts
        .iter()
        .map(|(name, count)| format!("{name} {count}"))
        .collect::<Vec<_>>()
        .join(", ");
    format!("; {listed}")
}
