//! Native choices use checked-source preflight; meshing belongs to execution.
use runmat_core::CheckedFeaSessionSource;
use runmat_runtime::analysis::{
    AnalysisExecutionCandidate, AnalysisExecutionChoices, AnalysisExecutionMode,
    AnalysisExecutionReadiness, AnalysisOperationEstimate,
};
pub async fn plan_checked_fea_locally(
    source: &CheckedFeaSessionSource,
) -> Result<AnalysisExecutionChoices, String> {
    plan_checked_fea(source, None).await
}

pub async fn plan_checked_fea_locally_with_timing(
    source: &CheckedFeaSessionSource,
    timing: &runmat_core::FeaExecutionTimingProfile,
) -> Result<AnalysisExecutionChoices, String> {
    plan_checked_fea(source, Some(timing)).await
}

async fn plan_checked_fea(
    source: &CheckedFeaSessionSource,
    timing: Option<&runmat_core::FeaExecutionTimingProfile>,
) -> Result<AnalysisExecutionChoices, String> {
    let checked = source.check_result();
    if !checked.status.is_valid() {
        return Err("Resolve simulation checks before choosing execution options.".into());
    }
    // Choosing a host must not generate a mesh. Exact resource admission stays
    // in the existing execution preparation after the user chooses Run.
    let preflight = source.fea_execution_preflight()?;
    let estimate = preflight.estimate;
    let serial_memory = estimate.and_then(|estimate| estimate.memory_bytes);
    // The same three tiers as Run's pre-mesh check: a study above this machine's memory budget
    // is refused here with its numbers and a coarser mesh, instead of after meshing; one above
    // the memory free now is ready with a heads-up. Unknown capacity refuses nothing.
    let assessment = match crate::machine_capacity::run_memory_budget() {
        Some(budget) => source.fea_memory_assessment(&budget)?,
        None => runmat_core::FeaMemoryAssessment::Fits,
    };
    let refusal = assessment.refusal().map(|refusal| refusal.message());
    let limit = assessment.refusal().map(|refusal| refusal.limit.clone());
    let memory_notice = assessment.heads_up().map(|heads_up| heads_up.notice());
    // The operations the run charges, on the path this machine's memory selects. Hosts compare
    // the total with the allowance left and refuse before Run; admission refuses it too.
    let operations = estimate
        .and_then(|estimate| {
            estimate.operations(crate::machine_capacity::memory_bytes().unwrap_or(u64::MAX))
        })
        .as_ref()
        .and_then(AnalysisOperationEstimate::from_estimate);
    let cores = (crate::machine_capacity::cpu_millicores() / 1000).min(32);
    let parallel_memory = None;
    let duration = |cores| {
        timing.and_then(|profile| {
            profile
                .for_source(
                    source,
                    runmat_core::FeaTimingRoute::NativeCheckedSource,
                    cores,
                )
                .ok()?
                .estimate()
        })
    };
    let serial_duration = duration(1);
    let parallel_duration = (cores > 1).then(|| duration(cores)).flatten();
    Ok(AnalysisExecutionChoices {
        schema_version: 1,
        plan_id: runmat_execution::Digest::from_bytes(checked.revision.0).to_string(),
        revision: checked.revision.0,
        candidates: vec![
            AnalysisExecutionCandidate {
                mode: AnalysisExecutionMode::SingleCore,
                cores: Some(1),
                memory_bytes: serial_memory,
                estimated_millis: serial_duration.as_ref().map(|value| value.0),
                duration_evidence: serial_duration.map(|value| value.1),
                readiness: if limit.is_some() {
                    AnalysisExecutionReadiness::Unavailable
                } else {
                    AnalysisExecutionReadiness::Ready
                },
                reason: refusal.clone(),
                estimated_element_count: estimate.map(|estimate| estimate.element_count),
                estimated_node_count: estimate.map(|estimate| estimate.node_count),
                resource_limit: limit.clone(),
                estimated_operations: operations.clone(),
                memory_notice: memory_notice.clone(),
            },
            AnalysisExecutionCandidate {
                mode: AnalysisExecutionMode::MultiCore,
                cores: Some(cores),
                memory_bytes: parallel_memory,
                estimated_millis: parallel_duration.as_ref().map(|value| value.0),
                duration_evidence: parallel_duration.map(|value| value.1),
                readiness: if cores > 1 && limit.is_none() {
                    AnalysisExecutionReadiness::Ready
                } else {
                    AnalysisExecutionReadiness::Unavailable
                },
                reason: refusal.or_else(|| {
                    (cores < 2).then(|| "This host has one available CPU core.".into())
                }),
                estimated_element_count: estimate.map(|estimate| estimate.element_count),
                estimated_node_count: estimate.map(|estimate| estimate.node_count),
                resource_limit: limit,
                estimated_operations: operations,
                memory_notice,
            },
        ],
    })
}
