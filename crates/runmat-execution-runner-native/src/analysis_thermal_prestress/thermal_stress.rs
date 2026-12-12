//! Terminal preload of a thermal stress study, scheduled after its exact thermal publication.
use super::*;
use crate::analysis_task_pool::{
    execute_analysis_task_batch, planned_resource_attempt, AnalysisTaskBatchPolicy,
    PreparedAnalysisTask,
};
use runmat_analysis_execution::{
    ImportedSemanticState, ImportedStructuralLinearResult, PlannedResourceUsageAttempt,
    StructuralThermalStressStudyCoordinator, StructuralThermalStressStudyPreparation,
};
use runmat_analysis_fea::planning::resource::{recorded_static_solve_path, StaticSolvePath};

/// The preload solved from the retained temperature and its published declared states.
#[derive(Clone, Debug, PartialEq)]
pub struct CompletedStructuralThermalStressStudy {
    pub preload: ImportedStructuralLinearResult,
    pub static_solve_path: Option<StaticSolvePath>,
    pub prestress_state: ImportedSemanticState,
    pub state_publication_usage: PlannedResourceUsageAttempt,
}

pub(super) async fn execute(
    pool: &mut impl AnalysisTaskPool,
    preparation: StructuralThermalStressStudyPreparation,
    policy: StructuralSequenceExecutionPolicy,
    thermal: BoundThermalExecution,
) -> NativeExecutionResult<CompletedStructuralThermalStressStudy> {
    policy.validate()?;
    if preparation.accelerator_requests != policy.resources.accelerators {
        return Err(protocol(
            "thermal stress preparation and execution policy name different accelerator requests",
        ));
    }
    let (source, dependency) = thermal.into_parts(pool)?;
    let mut coordinator =
        StructuralThermalStressStudyCoordinator::new(preparation, source).map_err(protocol)?;
    let preload_dependencies = vec![dependency];
    validate_preload_dependencies(&coordinator.preload_dependencies(), &preload_dependencies)?;

    let preload = coordinator.prepare_preload().map_err(protocol)?;
    let [executed_preload] = execute_analysis_task_batch(
        pool,
        vec![PreparedAnalysisTask {
            host: &preload.host,
            program: &preload.program,
            resource_plan: Some(&preload.resource_plan),
            prepared_closure: None,
            fallback_resources: policy.resources.clone(),
            dependencies: preload_dependencies,
        }],
        task_policy(&policy),
    )
    .await?
    .try_into()
    .map_err(|_| protocol("thermal stress preload returned an invalid task inventory"))?;
    coordinator
        .complete_preload(pool, executed_preload.response, &preload)
        .map_err(protocol)?;
    if coordinator.preload_task_identity() != Some(executed_preload.identity) {
        return Err(protocol(
            "thermal stress coordinator and preload task substrate derived different identities",
        ));
    }

    let state = coordinator.prepare_state().map_err(protocol)?;
    let [executed_state] = execute_analysis_task_batch(
        pool,
        vec![PreparedAnalysisTask {
            host: &state.host,
            program: &state.program,
            resource_plan: Some(&state.resource_plan),
            prepared_closure: None,
            fallback_resources: policy.resources.clone(),
            dependencies: vec![AnalysisTaskDependency {
                identity: executed_preload.identity,
                task_id: executed_preload.task_id,
            }],
        }],
        task_policy(&policy),
    )
    .await?
    .try_into()
    .map_err(|_| protocol("thermal stress state publication returned an invalid task inventory"))?;
    let state_publication_usage = planned_resource_attempt(&state.resource_plan, &executed_state)?;
    coordinator
        .complete_state(pool, executed_state.response, &state)
        .map_err(protocol)?;
    if coordinator.state_task_identity() != Some(executed_state.identity) {
        return Err(protocol(
            "thermal stress coordinator and state task substrate derived different identities",
        ));
    }
    Ok(CompletedStructuralThermalStressStudy {
        preload: coordinator
            .preload_result()
            .cloned()
            .ok_or_else(|| protocol("completed thermal stress preload is absent"))?,
        static_solve_path: recorded_static_solve_path(&preload.resource_plan),
        prestress_state: coordinator
            .semantic_state()
            .cloned()
            .ok_or_else(|| protocol("published thermal stress state is absent"))?,
        state_publication_usage,
    })
}

fn task_policy(policy: &StructuralSequenceExecutionPolicy) -> AnalysisTaskBatchPolicy {
    AnalysisTaskBatchPolicy {
        retry: policy.retry,
        deadline_unix_millis: policy.deadline_unix_millis,
        priority: policy.priority,
    }
}
