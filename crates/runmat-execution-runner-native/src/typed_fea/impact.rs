//! A `structural impact` study: exact geometry and mesh as for any solid study, then an explicit
//! solve in this process on the threads the run was admitted with.
use std::sync::{Arc, Mutex, PoisonError};

use runmat_analysis_core::AuthoredStudyInputBinding;
use runmat_analysis_fea::{
    admission::AdmittedFamily,
    pipeline::impact::{run_impact_study, ImpactProgress, ImpactStudyResult},
    progress::trace::{self, StudyStep},
    study::{compile_analysis_study, AnalysisStudyCompilationInput, CompiledAnalysisStudy},
    ComputeBackend, FeaProgressPhase, FeaProgressStatus,
};
use runmat_execution::CancellationToken;
use runmat_meshing_core::SolverMeshArtifact;
use runmat_runtime::analysis::{AnalysisImpactRunOptions, ImpactStudyCompletion};
use tracing::Instrument;

use super::{CompletedFeaStudyResult, CompletedLocalFeaCase, LocalFeaExecutionOptions};
use crate::{local_structural_study::emit_local_progress, LocalStructuralStudyObservers};

const OPERATION: &str = "fea.typed_study";
/// Progress counts are thousandths of the simulated time.
const PROGRESS_PARTS: u64 = 1000;

/// A solved impact with the mesh it was solved on and that mesh's evidence.
#[derive(Debug)]
pub struct CompletedImpactStudy {
    pub completion: ImpactStudyCompletion,
    pub mesh: SolverMeshArtifact,
    pub meshing_evidence: runmat_meshing_core::MeshingEvidence,
    pub options: AnalysisImpactRunOptions,
}

/// Whether `study` is an impact; such studies take [`execute_case`].
pub(super) fn is_impact(study: &runmat_analysis_language::ResolvedAnalysisStudy) -> bool {
    study
        .study
        .sequence
        .steps
        .iter()
        .any(|step| step.structural_impact_settings().is_some())
}

/// Reports the solve's progress. The last event is always its outcome: nothing follows it, even
/// when the solver thread is still finishing its step.
struct SolveReport {
    observers: LocalStructuralStudyObservers,
    ended: Mutex<bool>,
}

impl SolveReport {
    fn emit(&self, status: FeaProgressStatus, message: impl Into<String>, parts: Option<u64>) {
        let mut ended = self.ended.lock().unwrap_or_else(PoisonError::into_inner);
        if *ended {
            return;
        }
        *ended = !matches!(
            status,
            FeaProgressStatus::Started | FeaProgressStatus::Advanced
        );
        emit_local_progress(
            &self.observers,
            OPERATION,
            FeaProgressPhase::Solve,
            status,
            message,
            parts,
            parts.map(|_| PROGRESS_PARTS),
        );
    }
}

/// Stops the solver thread and reports the cancellation when the run's future is dropped, which
/// is how a stopped run ends.
struct StopOnDrop {
    solver: CancellationToken,
    report: Arc<SolveReport>,
}

impl Drop for StopOnDrop {
    fn drop(&mut self) {
        self.solver.cancel();
        self.report
            .emit(FeaProgressStatus::Cancelled, "Impact cancelled", None);
    }
}

pub(super) async fn execute_case(
    source: &runmat_core::CheckedFeaSessionSource,
    study: runmat_analysis_language::ResolvedAnalysisStudy,
    inputs: Vec<AuthoredStudyInputBinding>,
    options: &LocalFeaExecutionOptions,
) -> Result<CompletedLocalFeaCase, super::FeaExecutionError> {
    let case_id = study.study.study_id.clone();
    let allocation = super::run_admission::study_allocation(&study, options)?;
    let realized = study
        .study
        .realize_with_models(&study.models, &study.geometry, &inputs)
        .map_err(|error| error.to_string())?;
    let family = runmat_analysis_fea::admission::admit_study(&realized, &study.material_catalog)
        .map_err(|issues| {
            issues
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join("\n")
        })?;
    if family != AdmittedFamily::Impact {
        return Err("a structural impact is the only analysis of its study".into());
    }
    if options.backend != ComputeBackend::Cpu || !options.accelerators.is_empty() {
        return Err("impact execution has no admitted accelerator envelope".into());
    }

    let (progress, _heartbeat) =
        crate::local_progress::relay_observer(options.progress_observer.clone());
    let observers = LocalStructuralStudyObservers {
        progress,
        mesh: options.mesh_observer.clone(),
    };
    let geometry = mesh_study(source, &study, &realized, &observers).await?;
    let mesh = geometry.meshing.artifact;
    emit_local_progress(
        &observers,
        OPERATION,
        FeaProgressPhase::ModelAssembly,
        FeaProgressStatus::Started,
        "Assembling the impact model",
        None,
        None,
    );
    let compiled = compile_analysis_study(AnalysisStudyCompilationInput {
        study: &realized,
        geometry: &geometry.output.document,
        regions: &geometry.output.regions,
        materials: &study.material_catalog,
        mesh: &mesh,
    })
    .map_err(|error| error.to_string())?;
    // Worker slots of a distributed plan are threads of this one process.
    let threads = allocation.workers.max(1) as usize * allocation.threads.max(1) as usize;
    let (compiled, mesh, result) = solve(compiled, mesh, threads, observers).await?;

    let frozen_project_digest = source
        .frozen_project()
        .map(|project| runmat_execution::Digest::from_bytes(*project.graph_digest().bytes()));
    let result = CompletedFeaStudyResult::Impact(Box::new(CompletedImpactStudy {
        completion: ImpactStudyCompletion {
            compiled,
            result,
            frozen_project_digest,
        },
        mesh,
        meshing_evidence: geometry.meshing.evidence,
        options: AnalysisImpactRunOptions::default(),
    }));
    let publication = super::execution::publish_completed_study(
        &result,
        "typed-local",
        options,
        Some(source),
        Vec::new(),
    )
    .await?;
    Ok(CompletedLocalFeaCase {
        case_id,
        result,
        publication,
    })
}

async fn mesh_study(
    source: &runmat_core::CheckedFeaSessionSource,
    study: &runmat_analysis_language::ResolvedAnalysisStudy,
    realized: &runmat_analysis_core::RealizedStudy,
    observers: &LocalStructuralStudyObservers,
) -> Result<crate::local_study_geometry::LocalStudyGeometry, String> {
    let step = StudyStep::Mesh.span();
    emit_local_progress(
        observers,
        OPERATION,
        FeaProgressPhase::GeometryLoad,
        FeaProgressStatus::Started,
        "Loading and validating study geometry",
        None,
        None,
    );
    let access = super::preparation::checked_fea_artifact_access(&format!(
        "typed-fea-local:{}",
        uuid::Uuid::new_v4()
    ));
    let revision = super::preparation::program_revision(source)?;
    let root =
        super::preparation::prepare_geometry_root(source, study, realized, &revision, &access)
            .await?;
    let mut config =
        crate::NativeExecutionConfig::for_current_executable().map_err(|e| e.to_string())?;
    config.progress_observer = crate::ProgressObserverSlot::new(observers.progress.clone());
    let store_root = config
        .store_root
        .join("whole-studies")
        .join(uuid::Uuid::new_v4().simple().to_string());
    let mut store = crate::FilesystemObjectStore::open(
        store_root,
        runmat_execution_artifact::object::PLATFORM_MAXIMUM_OBJECT_BYTES,
    )
    .map_err(|error| error.to_string())?;
    root.write_to(&mut store)
        .map_err(|error| error.to_string())?;
    let geometry = crate::local_study_geometry::execute_local_study_geometry(
        config,
        root.request(),
        &access,
        &mut store,
        observers,
    )
    .instrument(step.clone())
    .await
    .map_err(|error| error.to_string())?;
    trace::finish(&step, &trace::mesh_result(&geometry.meshing.artifact));
    Ok(geometry)
}

fn describe(progress: &ImpactProgress) -> String {
    format!(
        "Impact: {:.4} of {:.4} ms, step {} ({:.3} ns each)",
        progress.time_s * 1e3,
        progress.end_time_s * 1e3,
        progress.steps,
        progress.step_s * 1e9
    )
}

/// Solves on a blocking thread so the caller can still cancel, and hands the inputs back.
async fn solve(
    compiled: CompiledAnalysisStudy,
    mesh: SolverMeshArtifact,
    threads: usize,
    observers: LocalStructuralStudyObservers,
) -> Result<(CompiledAnalysisStudy, SolverMeshArtifact, ImpactStudyResult), String> {
    let step = StudyStep::Solve.span();
    let interrupt = runmat_runtime::interrupt::current_interrupt();
    let report = Arc::new(SolveReport {
        observers,
        ended: Mutex::new(false),
    });
    report.emit(FeaProgressStatus::Started, "Solving the impact", Some(0));
    let stop = StopOnDrop {
        solver: CancellationToken::default(),
        report: report.clone(),
    };
    let stopped = stop.solver.clone();
    let reported = report.clone();
    let span = step.clone();
    let solved = tokio::task::spawn_blocking(move || {
        let _entered = span.entered();
        let cancelled = || {
            stopped.is_cancelled()
                || interrupt
                    .as_ref()
                    .is_some_and(CancellationToken::is_cancelled)
        };
        let mut progress = |progress: ImpactProgress| {
            let share = (progress.time_s / progress.end_time_s).clamp(0.0, 1.0);
            reported.emit(
                FeaProgressStatus::Advanced,
                describe(&progress),
                Some((share * PROGRESS_PARTS as f64) as u64),
            );
        };
        let result = runmat_cpu_execution::with_cpu_pool_cancellable(threads, cancelled, || {
            run_impact_study(&compiled, &mesh, &mut progress, &cancelled)
        });
        (compiled, mesh, result)
    })
    .await
    .map_err(|error| {
        let message = error.to_string();
        report.emit(FeaProgressStatus::Failed, message.clone(), None);
        message
    })?;
    let (compiled, mesh, result) = solved;
    let result = result
        .map_err(|error| error.to_string())
        .and_then(|result| result.map_err(|error| error.to_string()));
    let (status, message) = match &result {
        Ok(result) => (
            FeaProgressStatus::Completed,
            format!("Impact solved in {} steps", result.histories.steps),
        ),
        Err(_) if runmat_runtime::interrupt::is_cancelled() => {
            (FeaProgressStatus::Cancelled, "Impact cancelled".to_string())
        }
        Err(error) => (FeaProgressStatus::Failed, error.clone()),
    };
    report.emit(status, message, None);
    let result = result?;
    trace::finish(
        &step,
        &trace::steps_result(usize::try_from(result.histories.steps).unwrap_or(usize::MAX)),
    );
    Ok((compiled, mesh, result))
}
