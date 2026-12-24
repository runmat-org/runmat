//! Publication of a solved impact: its fields over time, part and energy histories and outputs,
//! on the mesh the solve ran on.
use crate::analysis::*;
use crate::analysis::{AnalysisImpactRunOptions, AnalysisStudyCompletionIdentity};
use crate::operations::{OperationContext, OperationEnvelope, OperationErrorEnvelope};
use runmat_analysis_core::AnalysisField;
use runmat_analysis_fea::{
    contracts::{ExecutionBackend, SolverMethod, SolverPreconditioner},
    pipeline::impact::ImpactStudyResult,
    solve::backend::kind::LinearAlgebraBackendKind,
    study::CompiledAnalysisStudy,
    ComputeBackend, FeaRunResult,
};
use runmat_execution::Digest;
use runmat_meshing_core::{MeshingEvidence, SolverMeshArtifact};

/// A solved impact study, ready to publish.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct ImpactStudyCompletion {
    pub compiled: CompiledAnalysisStudy,
    pub result: ImpactStudyResult,
    pub frozen_project_digest: Option<Digest>,
}

impl ImpactStudyCompletion {
    /// Digest of the solved values, independent of where and when they were computed.
    pub fn numerical_digest(&self) -> Result<Digest, String> {
        serde_json::to_vec(&self.result)
            .map(Digest::sha256)
            .map_err(|error| error.to_string())
    }
}

/// What an impact run did: its step and the controls it ran under.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
struct ImpactWorkload {
    step_id: runmat_analysis_core::ProcedureStepId,
    options: AnalysisImpactRunOptions,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize)]
struct ImpactNumericalEvidence {
    numerical_digest: Digest,
    steps: u64,
    first_step_s: f64,
    smallest_step_s: f64,
    added_mass_kg: f64,
    energy_error: f64,
}

pub fn prepare_impact_study_publication(
    completed: &ImpactStudyCompletion,
    mesh: &SolverMeshArtifact,
    meshing_evidence: &MeshingEvidence,
    options: &AnalysisImpactRunOptions,
    context: OperationContext,
    publication_identity: AnalysisStudyCompletionIdentity,
) -> Result<crate::analysis::PreparedStudyPublication, OperationErrorEnvelope> {
    let study_id = completed.compiled.study_id.clone();
    let invalid = |message: String| publication_error(&context, &study_id, message);
    let study = completed
        .compiled
        .definition()
        .map_err(|error| invalid(error.to_string()))?;
    let definition = study.digest();
    let [step] = completed.compiled.model.sequence.steps.as_slice() else {
        return Err(invalid(
            "an impact study publishes exactly one impact step".into(),
        ));
    };
    let preparation =
        crate::analysis::study_publication::preparation::PublicationPreparation::capture(
            definition,
            &(completed, mesh, meshing_evidence, options),
        )
        .map_err(|error| {
            crate::analysis::prepared_study_publication::publication_failure(
                error, &context, invalid,
            )
        })?;
    {
        let _source_phase = preparation.staging.begin_source_phase().map_err(|error| {
            crate::analysis::prepared_study_publication::publication_failure(
                error, &context, invalid,
            )
        })?;
        validate(completed, step, mesh, meshing_evidence, options).map_err(invalid)?;
    }
    let sequence = runmat_analysis_fea::execution::SequenceIdentity::from_solver_contract(
        &completed.compiled.model.sequence,
    )
    .map_err(|error| invalid(error.to_string()))?;
    let step_identity =
        runmat_analysis_fea::execution::StepIdentity::from_solver_contract(sequence, step)
            .map_err(|error| invalid(error.to_string()))?;
    let numerical = completed.numerical_digest().map_err(invalid)?;
    let solver_result_identity =
        runmat_analysis_fea::execution::SolverResultIdentity::from_step_result(
            step_identity,
            numerical,
        )
        .map_err(|error| invalid(error.to_string()))?;
    let run_id = publication_identity.local_run_id(
        runmat_analysis_core::PhysicsFamily::Structural,
        definition,
        &step.step_id,
    );
    let run = materialize(completed, mesh, options, &run_id, &context).map_err(invalid)?;
    let persisted = preparation
        .persist_mesh(mesh, meshing_evidence)
        .map_err(|error| {
            crate::analysis::prepared_study_publication::publication_failure(
                error, &context, invalid,
            )
        })?;
    let execution = crate::analysis::AnalysisExecutionStep {
        step_id: step.step_id.clone(),
        backend: ComputeBackend::Cpu,
        accelerator_admission: Default::default(),
        solver_options: crate::analysis::AnalysisSolverOptions::StructuralImpact(options.clone()),
    };
    let prepared = crate::analysis::structural_study::standalone_completion(
        context.clone(),
        study,
        execution,
        persisted,
    )
    .map_err(invalid)?;
    let completed_step = crate::analysis::structural_study::CompletedStudyStep {
        step_id: step.step_id.clone(),
        solver_result_identity,
        run: crate::analysis::structural_study::CompletedStudyStepRun::Standard(Box::new(run)),
        resolved_solver_options: crate::analysis::AnalysisSolverOptions::StructuralImpact(
            options.clone(),
        ),
    };
    let mut published =
        crate::analysis::structural_study::publication::complete_study_run_prepared(
            prepared,
            vec![completed_step],
            Vec::new(),
            completed.frozen_project_digest,
            preparation,
        )?;
    let workload = ImpactWorkload {
        step_id: step.step_id.clone(),
        options: options.clone(),
    };
    let workload_digest =
        Digest::sha256(serde_json::to_vec(&workload).map_err(|error| invalid(error.to_string()))?);
    let histories = &completed.result.histories;
    let manifest = crate::analysis::study_result_manifest::StudyResultManifest::new(
        study,
        workload_digest,
        &workload,
        mesh,
        meshing_evidence,
        ImpactNumericalEvidence {
            numerical_digest: numerical,
            steps: histories.steps,
            first_step_s: histories.first_step_s,
            smallest_step_s: histories.smallest_step_s,
            added_mass_kg: histories.added_mass_kg,
            energy_error: histories.energy_error,
        },
        &mut published,
    )
    .map_err(|error| {
        crate::analysis::prepared_study_publication::publication_failure(error, &context, invalid)
    })?;
    crate::analysis::PreparedStudyPublication::new(published, manifest).map_err(|error| {
        crate::analysis::prepared_study_publication::publication_failure(error, &context, invalid)
    })
}

/// The mesh is the compiled study's mesh, the evidence closes over it, the step hands no state
/// on, and the energy balance closes.
fn validate(
    completed: &ImpactStudyCompletion,
    step: &runmat_analysis_core::ProcedureStep,
    mesh: &SolverMeshArtifact,
    meshing_evidence: &MeshingEvidence,
    options: &AnalysisImpactRunOptions,
) -> Result<(), String> {
    if completed.compiled.solver_mesh_digest != mesh.canonical_digest {
        return Err("the impact mesh differs from the compiled study's mesh".into());
    }
    meshing_evidence
        .validate(mesh)
        .map_err(|error| error.to_string())?;
    if options.precision_mode != PrecisionMode::Fp64 {
        return Err("an impact is solved in f64".into());
    }
    if !step.state_outputs.is_empty() {
        return Err("an impact step hands no state to later steps".into());
    }
    let error = completed.result.histories.energy_error;
    if error.is_nan() || error > options.energy_error_limit {
        return Err(format!(
            "the impact's energy balance is off by {:.2} % of the energy put in, above the limit {:.2} %",
            100.0 * error,
            100.0 * options.energy_error_limit
        ));
    }
    Ok(())
}

fn materialize(
    completed: &ImpactStudyCompletion,
    mesh: &SolverMeshArtifact,
    options: &AnalysisImpactRunOptions,
    run_id: &str,
    context: &OperationContext,
) -> Result<OperationEnvelope<AnalysisRunResult>, String> {
    let order = mesh
        .topology
        .volume_elements
        .first()
        .ok_or("the impact mesh has no elements")?
        .order;
    let identity = runmat_analysis_fea::admission::admit_structural_impact(order)
        .map_err(|error| error.to_string())?;
    let (transient, fields) = materialize_fields(&completed.result, mesh)?;
    let run = FeaRunResult {
        identity,
        requested_backend: ComputeBackend::Cpu,
        execution_backend: ExecutionBackend::Cpu,
        solver_backend: LinearAlgebraBackendKind::CpuReference,
        solver_device_apply_k_ratio: 0.0,
        solver_method: SolverMethod::ExplicitCentralDifference,
        preconditioner: SolverPreconditioner::None,
        direct_fallbacks: Vec::new(),
        solver_host_sync_count: 0,
        accelerator_evidence: Vec::new(),
        diagnostics: Vec::new(),
        spatial_projection_evidence: Vec::new(),
        structural_static_convergence: None,
        structural_static_balance: None,
        structural_constraint_result: None,
        structural_load_balance: None,
        structural_connector_result: None,
        observations: completed.result.observations.clone(),
        observation_histories: completed.result.observation_histories.clone(),
        series_reductions: completed.result.series_reductions.clone(),
        fields,
    };
    let provenance = RunProvenance {
        requested_backend: run.requested_backend,
        execution_backend: run.execution_backend,
        solver_backend: run.solver_backend,
        solver_device_apply_k_ratio: run.solver_device_apply_k_ratio,
        solver_host_sync_count: run.solver_host_sync_count,
        precision_mode: contracts::format_precision_mode(options.precision_mode),
        deterministic_mode: true,
        solver_method: run.solver_method,
        preconditioner: run.preconditioner,
        quality_policy: contracts::format_quality_policy(QualityPolicy::Strict),
        fallback_events: Vec::new(),
        effective_memory_ceiling_bytes: None,
        static_solve_path: None,
    };
    let result = AnalysisRunResult {
        observation_scalars: Vec::new(),
        run_id: run_id.into(),
        run,
        render_topology: render_topology_from_solver_mesh(Some(mesh)),
        modal_results: None,
        buckling_results: None,
        thermal_results: None,
        transient_results: Some(transient),
        nonlinear_results: None,
        model_validity: QualityGate::Pass,
        solver_convergence: QualityGate::Pass,
        result_quality: QualityGate::Pass,
        run_status: RunStatus::Completed,
        numerically_acceptable: true,
        quality_reasons: Vec::new(),
        provenance,
    };
    Ok(OperationEnvelope::new(
        crate::analysis::execution_dispatch::AnalysisOperation::Impact.name(),
        crate::analysis::execution_dispatch::AnalysisOperation::Impact.version(),
        context,
        result,
    ))
}

/// The time history of every field, and the fields at the end time under their own names.
fn materialize_fields(
    result: &ImpactStudyResult,
    mesh: &SolverMeshArtifact,
) -> Result<(TransientResultsData, Vec<AnalysisField>), String> {
    use runmat_analysis_core::{AnalysisFieldLayout, FieldLocation, ObservationQuantity as Q};
    use runmat_analysis_fea::contracts as ids;
    let nodes = mesh.topology.nodes.len();
    let elements = mesh.topology.volume_elements.len();
    let mut last = Vec::new();
    let mut series =
        |quantity: Q, name: fn(usize) -> String| -> Result<Vec<AnalysisField>, String> {
            let found = result
                .series
                .iter()
                .find(|series| {
                    series
                        .snapshots
                        .first()
                        .is_some_and(|field| field.layout.quantity == quantity)
                })
                .ok_or_else(|| format!("the impact solve omitted {quantity:?}"))?;
            last.extend(found.snapshots.last().cloned());
            Ok(found
                .snapshots
                .iter()
                .enumerate()
                .map(|(index, field)| AnalysisField {
                    field_id: name(index),
                    ..field.clone()
                })
                .collect())
        };
    let displacement_snapshots = series(Q::Displacement, ids::fea_transient_displacement_field_id)?;
    let velocity_snapshots = series(Q::Velocity, ids::fea_transient_velocity_field_id)?;
    let acceleration_snapshots = series(Q::Acceleration, ids::fea_transient_acceleration_field_id)?;
    let strain_snapshots = series(Q::Strain, ids::fea_transient_strain_field_id)?;
    let stress_snapshots = series(Q::Stress, ids::fea_transient_stress_field_id)?;
    let von_mises_snapshots = series(Q::VonMisesStress, ids::fea_transient_von_mises_field_id)?;
    let reaction_force_snapshots =
        series(Q::ReactionForce, ids::fea_transient_reaction_force_field_id)?;
    let scalar = |quantity: Q, name: fn(usize) -> String, values: Vec<f64>| -> Vec<AnalysisField> {
        values
            .into_iter()
            .enumerate()
            .map(|(index, value)| {
                AnalysisField::host_f64(
                    name(index),
                    AnalysisFieldLayout::scalar(quantity, FieldLocation::Global).step(index),
                    vec![1],
                    vec![value],
                )
            })
            .collect()
    };
    let histories = &result.histories;
    let energy = &histories.energy;
    let count = result.times_s.len();
    let dissipated = (0..count)
        .map(|i| {
            energy.plastic_j[i] + energy.viscous_j[i] + energy.damping_j[i] + energy.friction_j[i]
        })
        .collect();
    let largest = (0..count)
        .map(|i| (energy.kinetic_j[0] + energy.external_j[i]).max(energy.elastic_j[i]))
        .fold(f64::MIN_POSITIVE, f64::max);
    let relative = energy
        .residual_j
        .iter()
        .map(|residual| residual.abs() / largest)
        .collect();
    let field = |name: String, quantity, location, entities: usize, index, values: &Vec<f64>| {
        AnalysisField::host_f64(
            name,
            AnalysisFieldLayout::scalar(quantity, location).step(index),
            vec![entities],
            values.clone(),
        )
    };
    let transient = TransientResultsData {
        transient_payload_version: "transient_results/v1".into(),
        initial_state: result.initial_state.clone(),
        time_points_s: result.times_s.clone(),
        displacement_snapshots,
        rotation_snapshots: Vec::new(),
        velocity_snapshots,
        angular_velocity_snapshots: Vec::new(),
        acceleration_snapshots,
        angular_acceleration_snapshots: Vec::new(),
        strain_snapshots,
        stress_snapshots,
        strain_energy_density_snapshots: Vec::new(),
        von_mises_snapshots,
        kinetic_energy_snapshots: scalar(
            Q::KineticEnergy,
            ids::fea_transient_kinetic_energy_field_id,
            energy.kinetic_j.clone(),
        ),
        strain_energy_snapshots: scalar(
            Q::StrainEnergy,
            ids::fea_transient_strain_energy_field_id,
            energy.elastic_j.clone(),
        ),
        residual_norm_snapshots: scalar(
            Q::Residual,
            ids::fea_transient_residual_norm_field_id,
            vec![0.0; count],
        ),
        reaction_force_snapshots,
        reaction_moment_snapshots: Vec::new(),
        external_work_snapshots: scalar(
            Q::ExternalWork,
            ids::fea_transient_external_work_field_id,
            energy.external_j.clone(),
        ),
        support_work_snapshots: scalar(
            Q::SupportWork,
            ids::fea_transient_support_work_field_id,
            vec![0.0; count],
        ),
        damping_dissipation_snapshots: scalar(
            Q::DampingDissipation,
            ids::fea_transient_damping_dissipation_field_id,
            dissipated,
        ),
        energy_balance_residual_snapshots: scalar(
            Q::Balance,
            ids::fea_transient_energy_balance_residual_field_id,
            energy.residual_j.clone(),
        ),
        relative_energy_balance_error_snapshots: scalar(
            Q::Balance,
            ids::fea_transient_relative_energy_balance_error_field_id,
            relative,
        ),
        dynamic_balance_snapshots: Vec::new(),
        residual_norms: vec![0.0; count],
        integration_method: TransientIntegrationMethod::CentralDifference,
        equivalent_plastic_strain_snapshots: result
            .equivalent_plastic_strain
            .iter()
            .enumerate()
            .map(|(index, values)| {
                field(
                    ids::fea_transient_equivalent_plastic_strain_field_id(index),
                    Q::EquivalentPlasticStrain,
                    FieldLocation::Element,
                    elements,
                    index,
                    values,
                )
            })
            .collect(),
        contact_pressure_snapshots: result
            .contact_pressure
            .iter()
            .enumerate()
            .map(|(index, values)| {
                field(
                    ids::fea_transient_contact_pressure_field_id(index),
                    Q::ContactPressure,
                    FieldLocation::Node,
                    nodes,
                    index,
                    values,
                )
            })
            .collect(),
        impact: Some(histories.clone()),
    };
    transient.validate()?;
    Ok((transient, last))
}

fn publication_error(
    context: &OperationContext,
    study_id: &str,
    message: String,
) -> OperationErrorEnvelope {
    crate::operations::operation_error(
        crate::analysis::ANALYSIS_RUN_STUDY_OPERATION,
        crate::analysis::ANALYSIS_RUN_STUDY_OP_VERSION,
        context,
        crate::operations::OperationErrorSpec {
            error_code: "RM.FEA.RUN_STUDY.INVALID_IMPACT_RESULT",
            error_type: crate::operations::OperationErrorType::Contract,
            retryable: false,
            severity: crate::operations::OperationErrorSeverity::Fatal,
        },
        message,
        std::collections::BTreeMap::from([("study_id".into(), study_id.into())]),
    )
}
