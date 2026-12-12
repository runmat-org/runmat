//! Publish the terminal preload of a thermal stress study after its thermal prefix.
use super::*;

/// Admits the one static step that consumed the retained temperature, and its declared states.
///
/// The geometric-stiffness declaration carries the published prestress state; every other
/// declaration of the preload carries the admitted run's fields, as for a prestress preload.
pub(super) fn complete_thermal_stress_study(
    mut prepared: PreparedStudyCompletion,
    solver_mesh: runmat_meshing_core::SolverMeshArtifact,
    mut authored_workloads: BTreeMap<
        runmat_analysis_core::ProcedureStepId,
        runmat_analysis_fea::execution::StructuralStepWorkload,
    >,
    numerical: StructuralStudySequenceNumericalResult,
    preload_run_id: String,
    preparation: crate::analysis::study_publication::preparation::PublicationPreparation,
) -> Result<DeferredStudyRun, OperationErrorEnvelope> {
    let mismatch = |prepared: &PreparedStudyCompletion, message: &str| {
        completion_error(
            prepared,
            "RM.FEA.RUN_STUDY.STEP_INVENTORY_MISMATCH",
            message,
        )
    };
    let [preload_step] = prepared.steps.as_slice() else {
        return Err(mismatch(
            &prepared,
            "thermal stress completion requires exactly one preload step after its thermal prefix",
        ));
    };
    let preload_step = preload_step.clone();
    let StructuralStudySequenceNumericalResult {
        frozen_project_digest,
        effective_memory_ceiling_bytes,
        steps,
        states: published_states,
    } = numerical;
    let ([numerical], [prestress_state]) = (
        <[_; 1]>::try_from(steps).map_err(|_| {
            mismatch(
                &prepared,
                "thermal stress result must contain exactly one preload step",
            )
        })?,
        <[_; 1]>::try_from(published_states).map_err(|_| {
            mismatch(
                &prepared,
                "thermal stress result must contain exactly one published prestress state",
            )
        })?,
    );
    if numerical.step_id != preload_step.procedure_step.step_id {
        return Err(mismatch(
            &prepared,
            "thermal stress numerical step differs from the authored preload",
        ));
    }
    let Some(runmat_analysis_fea::execution::StructuralStepWorkload::Linear {
        workload: preload_workload,
    }) = authored_workloads.remove(&numerical.step_id)
    else {
        return Err(mismatch(
            &prepared,
            "thermal stress workload is missing its structural preload",
        ));
    };
    if !authored_workloads.is_empty() {
        return Err(mismatch(
            &prepared,
            "thermal stress workload contains an unauthored step",
        ));
    }
    let AnalysisSolverOptions::StructuralLinear(mut preload_options) =
        preload_step.authored_execution.solver_options.clone()
    else {
        return Err(completion_error(
            &prepared,
            "RM.FEA.RUN_STUDY.RESULT_KIND_MISMATCH",
            "thermal stress preload has non-linear solver options",
        ));
    };

    let mut preload_workload = *preload_workload;
    preload_workload.model = prepared.model.clone();
    preload_workload
        .validate_sequence_template()
        .map_err(|error| {
            completion_error(
                &prepared,
                "RM.FEA.RUN_STUDY.PRELOAD_WORKLOAD_INVALID",
                error.to_string(),
            )
        })?;
    preload_options.solver_mesh_artifact_path = prepared.solver_mesh_artifact_path.clone();
    let preload_run = analysis_admit_linear_static_run_with_id(
        PreparedStructuralLinearRun {
            workload: preload_workload,
            solver_mesh: Some(solver_mesh.clone()),
            options: preload_options.clone(),
            context: prepared.context.clone(),
        },
        numerical.result.run,
        Some(&preload_run_id),
        crate::analysis::StaticSolvePlacement {
            effective_memory_ceiling_bytes,
            static_solve_path: numerical.static_solve_path,
        },
    )?;
    let preload_fields = crate::analysis::collect_semantic_state_fields(&preload_run.data);
    prestress_state.validate().map_err(|error| {
        completion_error(
            &prepared,
            "RM.FEA.RUN_STUDY.PRESTRESS_STATE_INVALID",
            error.to_string(),
        )
    })?;
    if prestress_state.source_result != numerical.solver_result_identity {
        return Err(completion_error(
            &prepared,
            "RM.FEA.RUN_STUDY.PRESTRESS_STATE_INVALID",
            "prestress state does not identify the admitted preload result",
        ));
    }
    let topology_digest =
        runmat_execution::Digest::from_bytes(*solver_mesh.canonical_digest.bytes());
    let mut states = Vec::with_capacity(preload_step.procedure_step.state_outputs.len());
    for declaration in &preload_step.procedure_step.state_outputs {
        if declaration.state_id == prestress_state.state_id {
            states.push(prestress_state.clone());
            continue;
        }
        states.push(
            runmat_analysis_fea::execution::CanonicalSemanticState::new(
                runmat_analysis_fea::execution::CanonicalSemanticStateInput {
                    producer: prestress_state.producer,
                    declaration: declaration.clone(),
                    topology_digest,
                    source_result: numerical.solver_result_identity,
                    payload:
                        runmat_analysis_fea::execution::CanonicalSemanticStatePayload::Fields {
                            fields: preload_fields.clone(),
                        },
                },
            )
            .map_err(|error| {
                completion_error(
                    &prepared,
                    "RM.FEA.RUN_STUDY.STATE_INVALID",
                    error.to_string(),
                )
            })?,
        );
    }
    if !states
        .iter()
        .any(|state| state.state_id == prestress_state.state_id)
    {
        return Err(completion_error(
            &prepared,
            "RM.FEA.RUN_STUDY.PRESTRESS_STATE_INVALID",
            "published prestress state is not declared by the authored preload",
        ));
    }

    prepared.steps[0].authored_execution.solver_options =
        AnalysisSolverOptions::StructuralLinear(preload_options.clone());
    complete_study_run_prepared(
        prepared,
        vec![CompletedStudyStep {
            step_id: numerical.step_id,
            solver_result_identity: numerical.solver_result_identity,
            run: CompletedStudyStepRun::Standard(Box::new(preload_run)),
            resolved_solver_options: AnalysisSolverOptions::StructuralLinear(preload_options),
        }],
        states,
        frozen_project_digest,
        preparation,
    )
}
