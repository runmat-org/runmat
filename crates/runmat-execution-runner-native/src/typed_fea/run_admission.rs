//! Admission uses the same explicit worker/thread plan as native preparation.
use super::{LocalFeaExecution, LocalFeaExecutionOptions, ResolvedFeaRoot};
use runmat_runtime::analysis::fea_run_admission::{
    FeaRunKind, FeaRunOutcome, FeaRunRequest, FeaRunScope,
};

pub(super) struct StudyAllocation {
    pub workers: u32,
    pub threads: u32,
}

/// The plan of a study that runs on this machine.
pub(super) fn study_allocation(
    study: &runmat_analysis_language::ResolvedAnalysisStudy,
    options: &LocalFeaExecutionOptions,
) -> Result<StudyAllocation, String> {
    let workers = requested_workers(study, options);
    let threads =
        crate::machine_capacity::study_allocation(workers, requested_threads(study, options))?;
    Ok(StudyAllocation { workers, threads })
}

/// The plan of a study that runs on a cluster: the threads the study or the caller asks for,
/// otherwise one. The workers run on other machines, so this machine's cores never enter.
pub(super) fn cluster_study_allocation(
    study: &runmat_analysis_language::ResolvedAnalysisStudy,
    options: &LocalFeaExecutionOptions,
) -> StudyAllocation {
    StudyAllocation {
        workers: requested_workers(study, options),
        threads: requested_threads(study, options).unwrap_or(1),
    }
}

fn requested_workers(
    study: &runmat_analysis_language::ResolvedAnalysisStudy,
    options: &LocalFeaExecutionOptions,
) -> u32 {
    options
        .workers
        .or_else(|| {
            study
                .execution_policy
                .as_ref()
                .and_then(|p| p.resources.workers)
                .map(|r| r.maximum.max(1))
        })
        .unwrap_or(1)
}

fn requested_threads(
    study: &runmat_analysis_language::ResolvedAnalysisStudy,
    options: &LocalFeaExecutionOptions,
) -> Option<u32> {
    options
        .cpu_threads_per_worker
        .map(|v| u32::from(v.get()))
        .or_else(|| {
            study
                .execution_policy
                .as_ref()
                .and_then(|p| p.resources.cpu_threads_per_worker)
        })
}

pub(super) fn admit_root(
    source: &runmat_core::CheckedFeaSessionSource,
    root: &ResolvedFeaRoot,
    mut options: LocalFeaExecutionOptions,
) -> Result<AdmittedRoot, String> {
    let (study, root_id, cases) = match root {
        ResolvedFeaRoot::Study(study) => (
            study,
            study.study.study_id.as_str(),
            super::harmonic_frequency_cases(study).len().max(1),
        ),
        ResolvedFeaRoot::Sweep(sweep) => (
            &sweep.study,
            sweep.sweep.sweep_id.as_str(),
            sweep
                .sweep
                .expand_cases(&sweep.study.study)
                .map_err(|e| e.to_string())?
                .len(),
        ),
    };
    let allocation = study_allocation(study, &options)?;
    // Freeze the same plan into execution so admission and preparation cannot
    // resolve different defaults, even if host capacity changes between them.
    options.workers = Some(allocation.workers);
    options.cpu_threads_per_worker = Some(
        runmat_analysis_fea::planning::resource::LocalThreadCount::new(
            u16::try_from(allocation.threads)
                .map_err(|_| "FEA CPU allocation exceeds local thread bound")?,
        )
        .map_err(|e| e.to_string())?,
    );
    let concurrency = match root {
        ResolvedFeaRoot::Sweep(sweep) => super::sweep_concurrency(sweep, &options, cases),
        ResolvedFeaRoot::Study(_) => crate::machine_capacity::case_concurrency(
            allocation.workers,
            allocation.threads,
            cases,
            options.max_concurrent_cases.map(|v| usize::from(v.get())),
        ),
    };
    let millicores = u64::from(allocation.workers)
        .checked_mul(u64::from(allocation.threads))
        .and_then(|v| v.checked_mul(concurrency as u64))
        .and_then(|v| v.checked_mul(1000))
        .ok_or("FEA CPU allocation overflow")?;
    if runmat_runtime::analysis::fea_run_admission::current_fea_cpu_capacity_millicores()
        .is_some_and(|ceiling| millicores > ceiling)
    {
        return Err(
            "FEA worker/thread/case allocation exceeds the original admitted CPU capacity".into(),
        );
    }
    let mut identity = source.check_result().revision.0.to_vec();
    identity.extend_from_slice(root_id.as_bytes());
    let estimate = (options.root.is_none() && matches!(root, ResolvedFeaRoot::Study(_)))
        .then(|| planned_operations(source, cases))
        .flatten();
    let mut request = FeaRunRequest::local(
        FeaRunKind::MeshAndSolve,
        millicores,
        runmat_execution::Digest::sha256(identity),
    )
    .map_err(|e| format!("{}: {e}", e.error_code()))?
    .with_estimate(estimate);
    request.site = FeaRunScope::admission_site().map_err(|e| format!("{}: {e}", e.error_code()))?;
    let run_id = request.run_id.clone();
    let scope = FeaRunScope::admit(request).map_err(|e| format!("{}: {e}", e.error_code()))?;
    Ok(AdmittedRoot {
        scope,
        options,
        run_id,
    })
}

/// Assesses the default study's check-time estimate against the memory this machine budgets a
/// run, before any mesh. A study above the budget is refused with a typed capacity error that
/// states what it needs, the budget, how it was derived and a coarser mesh estimated to fit. A
/// study within the budget but above the memory free now runs; its heads-up is logged as a
/// warning (hosts show it from the execution choices before Run). A study without an estimate, or
/// a machine whose memory cannot be read, is not refused here; execution admits the exact plan
/// again after meshing.
pub(super) fn refuse_unfit_memory(
    source: &runmat_core::CheckedFeaSessionSource,
) -> Result<(), super::FeaExecutionError> {
    let Some(budget) = crate::machine_capacity::run_memory_budget() else {
        return Ok(());
    };
    match source.fea_memory_assessment(&budget)? {
        runmat_core::FeaMemoryAssessment::Fits => Ok(()),
        runmat_core::FeaMemoryAssessment::HeadsUp(heads_up) => {
            tracing::warn!(
                code = runmat_core::MEMORY_HEADS_UP_CODE,
                required_bytes = heads_up.required_bytes,
                free_bytes = heads_up.free_bytes,
                budget_bytes = heads_up.budget.admitted_bytes,
                "{}",
                heads_up.message()
            );
            Ok(())
        }
        runmat_core::FeaMemoryAssessment::Refused(refusal) => Err(refusal
            .operation_error(
                "fea.run_study",
                "1",
                &runmat_runtime::operations::OperationContext::new(None, None),
            )
            .into()),
    }
}

/// A root admitted to run: its scope, the options frozen to its allocation and its run id.
pub(super) struct AdmittedRoot {
    pub scope: FeaRunScope,
    pub options: LocalFeaExecutionOptions,
    pub run_id: String,
}

/// The check-time operations estimate of the default study root, which admission compares with
/// the allowance before any work. `None` when the study has no estimate.
fn planned_operations(
    source: &runmat_core::CheckedFeaSessionSource,
    cases: usize,
) -> Option<runmat_simulation_usage::OperationCount> {
    let machine = crate::machine_capacity::memory_bytes().unwrap_or(u64::MAX);
    source
        .fea_execution_preflight()
        .ok()?
        .estimate?
        .operations(machine)?
        .repeated(u64::try_from(cases).ok()?)
        .ok()?
        .total()
        .ok()
}

pub(super) fn outcome(
    result: &Result<LocalFeaExecution, super::FeaExecutionError>,
) -> FeaRunOutcome {
    if runmat_runtime::interrupt::is_cancelled() {
        return FeaRunOutcome::Cancelled;
    }
    match result {
        Ok(value) if value.is_successful() => FeaRunOutcome::Completed,
        Ok(_) | Err(_) => FeaRunOutcome::Failed,
    }
}
