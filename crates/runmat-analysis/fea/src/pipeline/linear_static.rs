mod original_fields;
pub use original_fields::original_static_displacement_source;
use runmat_analysis_core::{
    validate_model, AnalysisField, AnalysisModel, AnalysisProcedure, StructuralConstraintKind,
};
mod preflight;
mod prepared;
mod observations;
mod reference_diagnostics;
mod solve;
mod static_diagnostics;
use reference_diagnostics::{
    scalar_field_value, structural_beam_closed_form_diagnostic,
    structural_moment_balance_diagnostic, structural_reference_kinematics_diagnostic,
};
mod static_thermomechanical;
mod thermal_state;
mod work;
use crate::{
    algebra::apply_k,
    assembly::{
        assemble_structural_system_with_execution, solver_solid::SolverSolidAssemblyError,
        AssemblySummary, LinearAssemblyError, StructuralFormulationRequirement,
    },
    constraints::{CanonicalStructuralConstraintPlan, CanonicalStructuralConstraintResult},
    contracts::{
        ComputeBackend, FeaRunError, FeaRunResult, LinearStaticSolveOptions,
        FEA_FIELD_STRUCTURAL_DISPLACEMENT, FEA_FIELD_STRUCTURAL_EQUATION_SCALE,
        FEA_FIELD_STRUCTURAL_REACTION_MOMENT, FEA_FIELD_STRUCTURAL_RESIDUAL_NORM,
        FEA_FIELD_STRUCTURAL_STRESS, FEA_FIELD_STRUCTURAL_TOTAL_STRAIN_ENERGY,
    },
    diagnostics::{
        builders::{extend_common_run_diagnostics, CommonRunDiagnosticInputs},
        FeaDiagnostic, FeaDiagnosticSeverity,
    },
    excitation::{
        realize_step_excitations, ExcitationSamplePoint, RealizedExcitationKind,
        RealizedExcitations,
    },
    post::fields::{
        recover_result_fields_with_capacity, structural_field_recovery_metrics_from_fields,
    },
    progress::{check_cancelled, emit_phase, FeaProgressPhase, FeaProgressStatus},
};
pub use prepared::{
    run_linear_static_with_prepared_constraint_plan,
    run_linear_static_with_prepared_constraint_plan_and_linearization,
    run_linear_static_with_prepared_constraint_plan_and_linearization_tet4_owned,
    run_linear_static_with_prepared_constraint_plan_tet4_owned, LinearStaticExecution,
    StaticLinearizationInput, StaticResourceAdmission,
};
pub use thermal_state::{
    run_linear_static_from_thermal_state,
    run_linear_static_from_thermal_state_with_prepared_constraint_plan,
    PreparedThermoelasticStaticInput, ThermoelasticStaticResult,
};

const VECTOR_COMPONENT_COUNT: usize = 3;

/// Shared quote for constraint compilation, observation resolution and structural
/// resource planning, including their model-dependent connector projections.
pub fn structural_linear_preparation_work_upper_bound(
    model: &AnalysisModel,
    mesh: Option<&runmat_meshing_core::SolverMeshArtifact>,
) -> Result<runmat_simulation_usage::OperationCount, FeaRunError> {
    work::preparation_work_upper_bound(model, mesh)
}

impl From<LinearAssemblyError> for FeaRunError {
    fn from(error: LinearAssemblyError) -> Self {
        match error {
            LinearAssemblyError::SolidOperator(SolverSolidAssemblyError::Accounting(cause))
            | LinearAssemblyError::SolverMeshRegionMapping(
                crate::assembly::SolverMeshRegionMappingError::Projection(
                    crate::topology::AnalysisProjectionError::Accounting(cause),
                ),
            )
            | LinearAssemblyError::Structural(
                crate::assembly::StructuralAssemblyError::Accounting(cause),
            )
            | LinearAssemblyError::ConstraintPlan(
                crate::constraints::ConstraintPlanError::Accounting(cause),
            ) => Self::Usage(cause),
            LinearAssemblyError::SolidOperator(SolverSolidAssemblyError::Cancelled)
            | LinearAssemblyError::SolverMeshRegionMapping(
                crate::assembly::SolverMeshRegionMappingError::Projection(
                    crate::topology::AnalysisProjectionError::Cancelled,
                ),
            )
            | LinearAssemblyError::Structural(
                crate::assembly::StructuralAssemblyError::Cancelled,
            )
            | LinearAssemblyError::ConstraintPlan(
                crate::constraints::ConstraintPlanError::Cancelled,
            ) => Self::Cancelled,
            LinearAssemblyError::CouplingRealization(message) => Self::InvalidModel(message),
            other => Self::Assembly(other.to_string()),
        }
    }
}

impl From<SolverSolidAssemblyError> for FeaRunError {
    fn from(error: SolverSolidAssemblyError) -> Self {
        LinearAssemblyError::SolidOperator(error).into()
    }
}

impl From<crate::assembly::StructuralAssemblyError> for FeaRunError {
    fn from(error: crate::assembly::StructuralAssemblyError) -> Self {
        LinearAssemblyError::Structural(error).into()
    }
}

pub fn run_linear_static(
    model: &AnalysisModel,
    backend: ComputeBackend,
) -> Result<FeaRunResult, FeaRunError> {
    run_linear_static_with_options(model, backend, LinearStaticSolveOptions::default())
}

pub fn run_linear_static_with_options(
    model: &AnalysisModel,
    backend: ComputeBackend,
    options: LinearStaticSolveOptions,
) -> Result<FeaRunResult, FeaRunError> {
    run_linear_static_with_constraint_plan(model, backend, options, None, None, None)
        .map(|result| result.run)
}

pub async fn run_linear_static_with_options_tet4_owned<O, F, A>(
    model: &AnalysisModel,
    backend: ComputeBackend,
    options: LinearStaticSolveOptions,
    maximum_block_elements: usize,
    before_block: O,
) -> Result<FeaRunResult, A>
where
    O: FnMut(crate::algebra::NumericalCapacityPhase, runmat_simulation_usage::OperationCount) -> F,
    F: std::future::Future<Output = Result<(), A>>,
    A: From<FeaRunError>
        + From<LinearAssemblyError>
        + From<SolverSolidAssemblyError>
        + From<crate::assembly::StructuralAssemblyError>
        + Send,
{
    run_linear_static_with_constraint_plan_owned(
        model,
        backend,
        options,
        StaticPreparedInputs::default(),
        maximum_block_elements,
        true,
        before_block,
    )
    .await
    .map(|result| result.run)
}

struct LinearStaticComputation {
    thermal_transition: Option<crate::execution::CanonicalStateTransition>,
    run: FeaRunResult,
    summary: AssemblySummary,
    solution: Vec<f64>,
}

#[derive(Default)]
struct StaticPreparedInputs<'a> {
    constraint_plan: Option<&'a CanonicalStructuralConstraintPlan>,
    admitted: Option<StaticResourceAdmission<'a>>,
    thermal_source: Option<thermal_state::ThermalStateSelection<'a>>,
}

fn run_linear_static_with_constraint_plan(
    model: &AnalysisModel,
    backend: ComputeBackend,
    options: LinearStaticSolveOptions,
    constraint_plan: Option<&CanonicalStructuralConstraintPlan>,
    admitted: Option<StaticResourceAdmission<'_>>,
    thermal_source: Option<thermal_state::ThermalStateSelection<'_>>,
) -> Result<LinearStaticComputation, FeaRunError> {
    struct ReadyWake;
    impl std::task::Wake for ReadyWake {
        fn wake(self: std::sync::Arc<Self>) {}
    }
    let future = run_linear_static_with_constraint_plan_owned(
        model,
        backend,
        options,
        StaticPreparedInputs {
            constraint_plan,
            admitted,
            thermal_source,
        },
        usize::MAX,
        false,
        |_, _| std::future::ready(Ok(())),
    );
    let mut future = std::pin::pin!(future);
    let waker = std::task::Waker::from(std::sync::Arc::new(ReadyWake));
    let mut context = std::task::Context::from_waker(&waker);
    match std::future::Future::poll(future.as_mut(), &mut context) {
        std::task::Poll::Ready(result) => result,
        std::task::Poll::Pending => unreachable!("immediate static owner cannot suspend"),
    }
}

async fn run_linear_static_with_constraint_plan_owned<O, F, A>(
    model: &AnalysisModel,
    backend: ComputeBackend,
    mut options: LinearStaticSolveOptions,
    inputs: StaticPreparedInputs<'_>,
    maximum_block_elements: usize,
    awaited_solid: bool,
    mut before_block: O,
) -> Result<LinearStaticComputation, A>
where
    O: FnMut(crate::algebra::NumericalCapacityPhase, runmat_simulation_usage::OperationCount) -> F,
    F: std::future::Future<Output = Result<(), A>>,
    A: From<FeaRunError>
        + From<LinearAssemblyError>
        + From<SolverSolidAssemblyError>
        + From<crate::assembly::StructuralAssemblyError>
        + Send,
{
    let StaticPreparedInputs {
        constraint_plan,
        admitted,
        thermal_source,
    } = inputs;
    let execution_step = match thermal_source.as_ref() {
        Some(selection) => thermal_state::require_selected_step(model, selection.consumer_step_id)?,
        None => super::admission::require_structural(model, AnalysisProcedure::Static)?,
    };
    if thermal_source.is_none()
        && execution_step
            .state_inputs
            .iter()
            .any(|input| input.required_kind == runmat_analysis_core::StateKind::Thermal)
    {
        return Err(FeaRunError::InvalidModel(
            "static step declares a thermal state input; its retained source must be supplied"
                .into(),
        )
        .into());
    }
    emit_phase(
        "fea.run_linear_static",
        FeaProgressPhase::RegionResolution,
        FeaProgressStatus::Started,
        "validating FEA model",
        Some(0),
        Some(5),
    );
    check_cancelled("fea.run_linear_static")?;
    validate_model(model).map_err(|err| FeaRunError::InvalidModel(err.to_string()))?;
    emit_phase(
        "fea.run_linear_static",
        FeaProgressPhase::RegionResolution,
        FeaProgressStatus::Completed,
        "FEA model validation complete",
        Some(1),
        Some(5),
    );
    check_cancelled("fea.run_linear_static")?;

    let admission = crate::contracts::accelerator_admission::admit_accelerator(
        crate::contracts::accelerator_admission::AcceleratorFamily::StructuralStatic,
        backend,
    )
    .map_err(FeaRunError::from)?;
    if admission.fallback.is_some() {
        options.algebra_backend_kind =
            crate::solve::backend::kind::LinearAlgebraBackendKind::CpuReference;
    }
    let phase_clock = crate::progress::phase_timer("structural_static.preflight");
    if awaited_solid {
        let work =
            structural_linear_preparation_work_upper_bound(model, options.solver_mesh.as_ref())?;
        if work > runmat_simulation_usage::OperationCount::ZERO {
            before_block(
                crate::algebra::NumericalCapacityPhase::StaticPreassembly,
                work,
            )
            .await?;
        }
    }
    let preassembly = preflight::prepare_static_preassembly(
        model,
        execution_step,
        admission.effective,
        &options,
        constraint_plan,
        admitted,
        preflight::StaticPathSource::Planned,
    )?;
    let assembly_constraint_plan = constraint_plan.or(preassembly.constraints.as_ref());
    // Align the immutable source only after numerical resource admission has succeeded.
    let thermal_transfer = thermal_source
        .map(|selection| {
            thermal_state::bind_source(
                model,
                selection.consumer_step_id,
                &options,
                selection.source,
            )
        })
        .transpose()?;

    let excitations =
        realize_step_excitations(model, execution_step, ExcitationSamplePoint::Static)
            .map_err(|error| FeaRunError::InvalidModel(error.to_string()))?;
    emit_phase(
        "fea.run_linear_static",
        FeaProgressPhase::ModelAssembly,
        FeaProgressStatus::Started,
        "assembling linear system",
        Some(1),
        Some(5),
    );
    drop(phase_clock);
    let phase_clock = crate::progress::phase_timer("structural_static.assembly");
    check_cancelled("fea.run_linear_static")?;
    let elastic_path = preassembly.solve_path
        == Some(crate::planning::resource::StaticSolvePath::ElasticRigidityMultigrid);
    // The elastic rigidity path checks every element block as it is assembled; no global
    // factor is ever formed.
    let mut elastic_capture =
        elastic_path.then(crate::assembly::solver_solid::SolidEnergyPreparation::elastic);
    let summary = if awaited_solid {
        crate::assembly::assemble_structural_system_with_owner(
            model,
            &excitations,
            options.solver_mesh.as_ref(),
            crate::assembly::AssemblyExecution::physical_owned(
                assembly_constraint_plan,
                options.local_execution,
                thermal_transfer
                    .as_ref()
                    .map(|transfer| &transfer.temperature),
                elastic_capture.as_mut(),
            ),
            maximum_block_elements,
            |phase, required| {
                let phase = match phase {
                    crate::assembly::StructuralCapacityPhase::ConstraintValidation => {
                        crate::algebra::NumericalCapacityPhase::ConstraintValidation
                    }
                    crate::assembly::StructuralCapacityPhase::BodyLoadQuadrature => {
                        crate::algebra::NumericalCapacityPhase::BodyLoadQuadrature
                    }
                    crate::assembly::StructuralCapacityPhase::ThermoelasticLoadProjection => {
                        crate::algebra::NumericalCapacityPhase::ThermoelasticLoadProjection
                    }
                    crate::assembly::StructuralCapacityPhase::ConnectorProjection => {
                        crate::algebra::NumericalCapacityPhase::ConnectorProjection
                    }
                    crate::assembly::StructuralCapacityPhase::SolidLoadProjection => {
                        crate::algebra::NumericalCapacityPhase::SolidLoadProjection
                    }
                    crate::assembly::StructuralCapacityPhase::Solid(
                        crate::assembly::solver_solid::SolidCapacityPhase::Block { elements },
                    ) => crate::algebra::NumericalCapacityPhase::SolidAssemblyBlock { elements },
                    crate::assembly::StructuralCapacityPhase::Solid(
                        crate::assembly::solver_solid::SolidCapacityPhase::Tet4Element { element },
                    ) => crate::algebra::NumericalCapacityPhase::Tet4AssemblyElement { element },
                    crate::assembly::StructuralCapacityPhase::Solid(
                        crate::assembly::solver_solid::SolidCapacityPhase::Tet10Element { element },
                    ) => crate::algebra::NumericalCapacityPhase::Tet10AssemblyElement { element },
                    crate::assembly::StructuralCapacityPhase::Explicit(
                        crate::assembly::ExplicitCapacityPhase::Element { index },
                    ) => crate::algebra::NumericalCapacityPhase::ExplicitAssemblyElement {
                        element: index,
                    },
                    crate::assembly::StructuralCapacityPhase::Explicit(
                        crate::assembly::ExplicitCapacityPhase::Scatter { elements },
                    ) => {
                        crate::algebra::NumericalCapacityPhase::ExplicitAssemblyScatter { elements }
                    }
                    crate::assembly::StructuralCapacityPhase::ThermoelasticLoadElement {
                        element,
                    } => {
                        crate::algebra::NumericalCapacityPhase::ThermoelasticLoadElement { element }
                    }
                    crate::assembly::StructuralCapacityPhase::SolidRecoveryElement { element } => {
                        crate::algebra::NumericalCapacityPhase::SolidRecoveryElement { element }
                    }
                };
                before_block(phase, required)
            },
        )
        .await?
    } else {
        assemble_structural_system_with_execution(
            model,
            &excitations,
            options.solver_mesh.clone(),
            if options.solver_mesh.is_some()
                || preflight::model_has_explicit_structural_elements(model)
            {
                StructuralFormulationRequirement::PhysicalDiscretization
            } else {
                StructuralFormulationRequirement::SyntheticOperator
            },
            assembly_constraint_plan,
            options.local_execution,
            thermal_transfer
                .as_ref()
                .map(|transfer| &transfer.temperature),
            elastic_capture.as_mut(),
        )
        .map_err(FeaRunError::from)?
    };
    // Element recovery now owns the temperatures it needs. Release the aligned global
    // field before solving; only the canonical transition must survive into the result.
    let thermal_transition = thermal_transfer.map(|transfer| transfer.transition);
    if awaited_solid && assembly_constraint_plan.is_some() {
        let work = work::resource_derivation_work_upper_bound(model, options.solver_mesh.as_ref())?;
        if work > runmat_simulation_usage::OperationCount::ZERO {
            before_block(
                crate::algebra::NumericalCapacityPhase::StaticStorageVerification,
                work,
            )
            .await?;
        }
    }
    let planned_reduced_support = preflight::verify_executed_preassembly(
        model,
        &options,
        assembly_constraint_plan,
        &preassembly,
        &summary,
    )?;
    let identity = super::admission::admit_structural(&summary, execution_step)?;
    super::validate_rotational_dof_targets(model, &summary)?;
    if options.require_solver_mesh_for_solid
        && options.solver_mesh.is_none()
        && !preflight::model_has_explicit_structural_elements(model)
    {
        return Err(FeaRunError::InvalidModel(
            "linear static solid continuum studies require a canonical solver mesh".to_string(),
        )
        .into());
    }
    let compiled_constraint_plan;
    let executed_constraint_plan = match assembly_constraint_plan {
        Some(plan) => plan,
        None => {
            compiled_constraint_plan = CanonicalStructuralConstraintPlan::compile_for_model(
                model,
                options.solver_mesh.as_ref(),
            )
            .map_err(|error| match error {
                crate::constraints::ConstraintPlanError::Cancelled => FeaRunError::Cancelled,
                crate::constraints::ConstraintPlanError::Accounting(cause) => {
                    FeaRunError::Usage(cause)
                }
                other => FeaRunError::Assembly(other.to_string()),
            })?;
            &compiled_constraint_plan
        }
    };
    emit_phase(
        "fea.run_linear_static",
        FeaProgressPhase::ModelAssembly,
        FeaProgressStatus::Completed,
        "linear system assembly complete",
        Some(2),
        Some(5),
    );
    check_cancelled("fea.run_linear_static")?;
    emit_phase(
        "fea.run_linear_static",
        FeaProgressPhase::Solve,
        FeaProgressStatus::Started,
        "solving linear system",
        Some(2),
        Some(5),
    );
    drop(phase_clock);
    let phase_clock = crate::progress::phase_timer("structural_static.solve");
    // On the automatic path, element blocks the elastic rigidity proof refuses send the solve
    // to the proving factorization, planned within the same ceiling. An explicit iterative
    // request, and any refusal that is not element-level, still refuse.
    let mut solver_admission = preassembly.solver_admission.clone();
    let mut rigidity_fallback = None;
    let mut elastic_reuse = match elastic_capture.map(|capture| capture.into_elastic_reuse()) {
        None => None,
        Some(Ok(reuse)) => Some(reuse),
        Some(Err(refusal)) => match refusal.elements {
            Some(elements)
                if options.preconditioner_kind
                    == crate::solve::preconditioner::SpdPreconditionerKind::Auto =>
            {
                let fallback = preflight::prepare_static_preassembly(
                    model,
                    execution_step,
                    admission.effective,
                    &options,
                    assembly_constraint_plan,
                    admitted,
                    preflight::StaticPathSource::RigidityFallback,
                )
                .map_err(|error| match error {
                    FeaRunError::Cancelled | FeaRunError::Usage(_) => error,
                    other => FeaRunError::Solve(format!(
                        "FEA_ELASTIC_RIGIDITY_REFUSED: {}; the direct factorization fallback was refused: {other}",
                        refusal.error
                    )),
                })?;
                solver_admission = fallback.solver_admission;
                rigidity_fallback = Some(static_diagnostics::rigidity_fallback_direct(&elements));
                None
            }
            _ => {
                return Err(FeaRunError::Solve(format!(
                    "FEA_ELASTIC_RIGIDITY_REFUSED: {}",
                    refusal.error
                ))
                .into())
            }
        },
    };
    let solve_result = if awaited_solid {
        solve::solve_static_system_with_owner(
            &summary,
            &options,
            solver_admission.as_ref(),
            planned_reduced_support.as_ref(),
            elastic_reuse.as_mut(),
            &mut before_block,
        )
        .await?
    } else {
        solve::solve_static_system(
            &summary,
            &options,
            solver_admission.as_ref(),
            planned_reduced_support.as_ref(),
            elastic_reuse.as_mut(),
        )?
    };
    let operator_proof = match elastic_reuse.as_ref().and_then(|reuse| reuse.certificate()) {
        Some(certificate) if certificate.proved_by_elastic_rigidity() => {
            crate::contracts::StaticOperatorProof::ElasticRigidity
        }
        Some(_) => {
            return Err(FeaRunError::Solve(
                "elastic rigidity path completed without its elastic proof".into(),
            )
            .into())
        }
        None => crate::contracts::StaticOperatorProof::SparseCholesky,
    };
    drop(phase_clock);
    let phase_clock = crate::progress::phase_timer("structural_static.balance_and_reactions");
    let static_balance = if awaited_solid {
        solve::recover_static_balance_with_owner(
            &summary,
            &solve_result.solution,
            &options,
            &mut before_block,
        )
        .await?
    } else {
        solve::recover_static_balance(&summary, &solve_result.solution, &options)?
    };
    let structural_constraint_result = {
        use crate::algebra::{
            capacity::PhaseCapacityOwner, coercivity::NumericalCapacityError,
            NumericalCapacityPhase,
        };
        let owner = awaited_solid.then(|| {
            PhaseCapacityOwner::new(
                &mut before_block,
                NumericalCapacityPhase::ConstraintRecovery,
            )
        });
        CanonicalStructuralConstraintResult::recover_for_model_from_solver_state_with_capacity(
            executed_constraint_plan,
            model,
            options.solver_mesh.as_ref(),
            &solve_result.solution,
            &static_balance.reaction,
            owner
                .as_ref()
                .map(|owner| owner as &dyn runmat_simulation_usage::AsyncCapacityOwner<A>),
        )
        .await
        .map_err(|error| match error {
            NumericalCapacityError::Numerical(error) => A::from(FeaRunError::from(error)),
            NumericalCapacityError::Admission(error) => error,
        })?
    };
    structural_constraint_result
        .validate_against_model(
            executed_constraint_plan,
            model,
            options.solver_mesh.as_ref(),
        )
        .map_err(FeaRunError::from)?;
    let structural_connector_result =
        crate::connectors::CanonicalStructuralConnectorResult::recover_static(
            match summary.structural_connector_plan.clone() {
                Some(plan) => plan,
                None if model.connectors.is_empty() => {
                    crate::connectors::CanonicalStructuralConnectorPlan::empty(
                        executed_constraint_plan.topology,
                        summary.structural_node_count,
                    )
                    .map_err(|error| FeaRunError::Assembly(error.to_string()))?
                }
                None => {
                    return Err(FeaRunError::Assembly(
                        "structural assembly did not publish a canonical connector plan".into(),
                    )
                    .into())
                }
            },
            &summary.structural_dof_layout,
            &solve_result.solution,
        )
        .map_err(|error| FeaRunError::Assembly(error.to_string()))?;
    structural_connector_result
        .plan
        .validate_against_authored(&model.connectors)
        .map_err(|error| FeaRunError::Assembly(error.to_string()))?;
    emit_phase(
        "fea.run_linear_static",
        FeaProgressPhase::Solve,
        FeaProgressStatus::Completed,
        "linear solve complete",
        Some(3),
        Some(5),
    );
    check_cancelled("fea.run_linear_static")?;

    emit_phase(
        "fea.run_linear_static",
        FeaProgressPhase::Postprocess,
        FeaProgressStatus::Started,
        "recovering result fields",
        Some(3),
        Some(5),
    );
    drop(phase_clock);
    let phase_clock = crate::progress::phase_timer("structural_static.field_recovery");
    let mut fields = {
        use crate::algebra::{
            capacity::PhaseCapacityOwner, coercivity::NumericalCapacityError,
            NumericalCapacityPhase,
        };
        let owner = awaited_solid.then(|| {
            PhaseCapacityOwner::new(&mut before_block, NumericalCapacityPhase::FieldRecovery)
        });
        recover_result_fields_with_capacity(
            &summary,
            &solve_result,
            options.local_execution,
            owner
                .as_ref()
                .map(|owner| owner as &dyn runmat_simulation_usage::AsyncCapacityOwner<A>),
        )
        .await
        .map_err(|error| match error {
            NumericalCapacityError::Numerical(error) => A::from(FeaRunError::from(error)),
            NumericalCapacityError::Admission(error) => error,
        })?
    };
    let thermo_mechanical_fields =
        static_thermomechanical::recover(&summary, &fields, solve_result.residual_norm)?;
    fields.extend(thermo_mechanical_fields.temperature_snapshots);
    fields.extend(thermo_mechanical_fields.thermal_strain_snapshots);
    fields.extend(thermo_mechanical_fields.thermal_stress_snapshots);
    fields.extend(thermo_mechanical_fields.displacement_snapshots);
    fields.extend(thermo_mechanical_fields.von_mises_snapshots);
    fields.extend(thermo_mechanical_fields.coupling_residual_snapshots);
    let thermo_mechanical_diagnostics = thermo_mechanical_fields.diagnostics;
    drop(phase_clock);
    let phase_clock = crate::progress::phase_timer("structural_static.observations");
    let observations = observations::evaluate(
        observations::StaticObservationInputs {
            model,
            step: execution_step,
            mesh: options.solver_mesh.as_ref(),
            constraints: executed_constraint_plan,
            constraint_result: &structural_constraint_result,
            connector_result: &structural_connector_result,
        },
        &mut fields,
        awaited_solid.then_some(&mut before_block),
    )
    .await?;
    drop(phase_clock);
    emit_phase(
        "fea.run_linear_static",
        FeaProgressPhase::Postprocess,
        FeaProgressStatus::Completed,
        "result field recovery complete",
        Some(4),
        Some(5),
    );
    check_cancelled("fea.run_linear_static")?;
    let solver_device_apply_k_ratio = if solve_result.device_apply_k_attempt_count == 0 {
        0.0
    } else {
        solve_result.device_apply_k_count as f64 / solve_result.device_apply_k_attempt_count as f64
    };

    let mut diagnostics = vec![FeaDiagnostic {
        code: "FEA_CONVERGENCE".to_string(),
        severity: if solve_result.converged {
            FeaDiagnosticSeverity::Info
        } else {
            FeaDiagnosticSeverity::Warning
        },
        message: format!(
            "iterations={} residual_norm={} converged={} solver_method={} preconditioner={}",
            solve_result.iterations,
            solve_result.residual_norm,
            solve_result.converged,
            solve_result.solver_method,
            solve_result.preconditioner,
        ),
    }];
    if let Some(path) = options.solver_mesh_artifact_path.as_ref() {
        let mesh_summary = options
            .solver_mesh
            .as_ref()
            .map(|mesh| {
                format!(
                    " solver_mesh_node_count={} solver_mesh_volume_element_count={} solver_mesh_boundary_face_count={}",
                    mesh.topology.nodes.len(),
                    mesh.topology.volume_elements.len(),
                    mesh.topology.boundary_faces.len()
                )
            })
            .unwrap_or_default();
        diagnostics.push(FeaDiagnostic {
            code: "FEA_SOLVER_MESH_REFERENCE".to_string(),
            severity: FeaDiagnosticSeverity::Info,
            message: format!("solver_mesh_artifact_path={path}{mesh_summary}"),
        });
    }
    diagnostics.extend(rigidity_fallback);
    if let Some(diagnostic) = static_diagnostics::solid_assembly(&summary) {
        diagnostics.push(diagnostic);
    }
    if let (Some(residual_norm), Some(equation_scale)) = (
        scalar_field_value(&fields, FEA_FIELD_STRUCTURAL_RESIDUAL_NORM),
        scalar_field_value(&fields, FEA_FIELD_STRUCTURAL_EQUATION_SCALE),
    ) {
        diagnostics.push(FeaDiagnostic {
            code: "FEA_STRUCTURAL_RESIDUAL".to_string(),
            severity: if residual_norm <= 1.0e-6 {
                FeaDiagnosticSeverity::Info
            } else {
                FeaDiagnosticSeverity::Warning
            },
            message: format!(
                "normalized_residual_norm={} equation_scale={}",
                residual_norm, equation_scale
            ),
        });
    }
    if let Some(total_strain_energy) =
        scalar_field_value(&fields, FEA_FIELD_STRUCTURAL_TOTAL_STRAIN_ENERGY)
    {
        diagnostics.push(FeaDiagnostic {
            code: "FEA_STRUCTURAL_ENERGY".to_string(),
            severity: if total_strain_energy.is_finite() && total_strain_energy >= 0.0 {
                FeaDiagnosticSeverity::Info
            } else {
                FeaDiagnosticSeverity::Warning
            },
            message: format!("total_strain_energy={total_strain_energy}"),
        });
        diagnostics.push(static_diagnostics::known_answer(
            total_strain_energy,
            &static_balance.evidence,
        ));
        if let Some(reference_diagnostic) = structural_reference_kinematics_diagnostic(
            model,
            &summary,
            &solve_result.solution,
            &fields,
        ) {
            diagnostics.push(reference_diagnostic);
        }
    }
    let recovery_metrics =
        structural_field_recovery_metrics_from_fields(&summary, &solve_result.solution, &fields)
            .map_err(FeaRunError::from)?;
    diagnostics.push(FeaDiagnostic {
        code: "FEA_STRUCTURAL_FIELD_RECOVERY".to_string(),
        severity: if recovery_metrics.recovery_element_count > 0
            && (recovery_metrics.active_stiffness_edge_count > 0
                || recovery_metrics.solver_mesh_element_count > 0)
        {
            FeaDiagnosticSeverity::Info
        } else {
            FeaDiagnosticSeverity::Warning
        },
        message: format!(
            "basis={} active_stiffness_edge_count={} constrained_edge_count={} recovery_element_count={} solver_mesh_node_count={} solver_mesh_element_count={} max_edge_displacement_jump={} max_edge_strain_norm={} mean_edge_stiffness_ratio={} mean_edge_length_m={} strain_component_coverage_ratio={} element_geometry_node_count={} element_geometry_edge_count={} element_geometry_coverage_ratio={}",
            recovery_metrics.basis,
            recovery_metrics.active_stiffness_edge_count,
            recovery_metrics.constrained_edge_count,
            recovery_metrics.recovery_element_count,
            recovery_metrics.solver_mesh_node_count,
            recovery_metrics.solver_mesh_element_count,
            recovery_metrics.max_edge_displacement_jump,
            recovery_metrics.max_edge_strain_norm,
            recovery_metrics.mean_edge_stiffness_ratio,
            recovery_metrics.mean_edge_length_m,
            recovery_metrics.strain_component_coverage_ratio,
            recovery_metrics.element_geometry_node_count,
            recovery_metrics.element_geometry_edge_count,
            recovery_metrics.element_geometry_coverage_ratio
        ),
    });
    if let Some(moment_balance) = structural_moment_balance_diagnostic(model, &excitations, &fields)
    {
        diagnostics.push(moment_balance);
    }
    if let Some(beam_closed_form) =
        structural_beam_closed_form_diagnostic(model, &excitations, &fields)
    {
        diagnostics.push(beam_closed_form);
    }
    extend_common_run_diagnostics(
        &mut diagnostics,
        CommonRunDiagnosticInputs {
            model,
            summary: &summary,
        },
    );
    diagnostics.extend(thermo_mechanical_diagnostics);
    let structural_static_convergence =
        crate::contracts::StructuralStaticConvergence::from_solve(&solve_result, operator_proof);
    diagnostics.extend(solve_result.diagnostics);
    diagnostics.extend(admission.fallback);

    emit_phase(
        "fea.run_linear_static",
        FeaProgressPhase::Complete,
        FeaProgressStatus::Completed,
        "FEA linear static run complete",
        Some(5),
        Some(5),
    );

    let run = FeaRunResult {
        identity,
        requested_backend: backend,
        execution_backend: crate::contracts::ExecutionBackend::from_solver_backend(
            solve_result.solver_backend,
        ),
        solver_backend: solve_result.solver_backend,
        solver_device_apply_k_ratio,
        solver_method: solve_result.solver_method,
        preconditioner: solve_result.preconditioner,
        solver_host_sync_count: solve_result.host_sync_count,
        accelerator_evidence: solve_result.accelerator_evidence.into_iter().collect(),
        diagnostics,
        spatial_projection_evidence: summary.spatial_projection_evidence.clone(),
        structural_static_convergence: Some(structural_static_convergence),
        structural_static_balance: Some(Box::new(static_balance.evidence)),
        structural_constraint_result: Some(Box::new(structural_constraint_result)),
        structural_connector_result: Some(Box::new(structural_connector_result)),
        observations,
        observation_histories: Vec::new(),
        series_reductions: Vec::new(),
        fields,
    };
    run.validate_solver_formulation()
        .map_err(FeaRunError::from)?;
    Ok(LinearStaticComputation {
        thermal_transition,
        run,
        summary,
        solution: solve_result.solution,
    })
}

fn field_snapshot(fields: &[AnalysisField], field_id: &str) -> Vec<AnalysisField> {
    fields
        .iter()
        .find(|field| field.field_id == field_id)
        .cloned()
        .into_iter()
        .collect()
}
