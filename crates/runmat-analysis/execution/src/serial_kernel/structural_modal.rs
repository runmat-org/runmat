//! Structural modal extraction: the admitted plan's inputs are re-derived and checked against
//! their canonical identities, the solve follows the path the plan recorded, and the result,
//! receipt and state-publication profiles are returned. The native worker and the browser's
//! serial host run this one kernel; each supplies how the solve occupies its CPU threads.
use super::*;
use crate::{
    decode_prepared_semantic_state, decode_prepared_structural_modal_workload,
    prepared_input_resource_facts, projected_output_resource_facts,
    projected_output_set_resource_facts,
};
use runmat_analysis_fea::post::fields::structural_observable_field_definitions;
use runmat_analysis_fea::results::observation::ObservationLimits;
use runmat_execution::Digest;

/// The modal solve on the admitted path, handed to the host that runs it.
pub type StructuralModalSolve<'a> = Box<
    dyn FnOnce() -> Result<StructuralModalSolverResult, runmat_analysis_fea::FeaRunError>
        + Send
        + 'a,
>;

/// The modal solve's outcome as its host reports it: a host failure, or the solve's own result.
pub type StructuralModalSolveOutcome =
    Result<Result<StructuralModalSolverResult, runmat_analysis_fea::FeaRunError>, String>;

/// Runs one admitted modal extraction. `run_solve` receives the plan's thread count and the
/// solve; a serial host calls the solve directly, the native worker inside its CPU pool.
pub fn execute_structural_modal_kernel(
    invocation: AnalysisKernelInvocation<'_>,
    run_solve: impl FnOnce(usize, StructuralModalSolve<'_>) -> StructuralModalSolveOutcome,
) -> AnalysisBridgeResult<Vec<AnalysisKernelOutput>> {
    crate::serial::finish_inline(execute_structural_modal_kernel_with_capacity(
        invocation, run_solve, None,
    ))
}

/// Runs one admitted modal extraction whose ledger grows only through `capacity`. Each
/// synchronous block acquires its quoted work before it starts: the re-derivation of the
/// admitted inputs, then the solve.
pub(crate) async fn execute_structural_modal_kernel_with_capacity(
    invocation: AnalysisKernelInvocation<'_>,
    run_solve: impl FnOnce(usize, StructuralModalSolve<'_>) -> StructuralModalSolveOutcome,
    capacity: Option<&dyn AsyncCapacityOwner>,
) -> AnalysisBridgeResult<Vec<AnalysisKernelOutput>> {
    let workload_input = unique_input(
        &invocation,
        AnalysisNumericalObjectKind::StructuralModalWorkload,
    )?;
    let mesh_input = unique_input(&invocation, AnalysisNumericalObjectKind::Mesh)?;
    let constraint_input = unique_input(&invocation, AnalysisNumericalObjectKind::ConstraintPlan)?;
    let resource_input = unique_input(&invocation, AnalysisNumericalObjectKind::ResourcePlan)?;
    let prestress_input =
        optional_unique_input(&invocation, AnalysisNumericalObjectKind::SemanticState)?;
    if invocation.inputs.len() != 4 + usize::from(prestress_input.is_some())
        || invocation.host.workload.outputs
            != vec![
                AnalysisNumericalObjectKind::SolverResult,
                AnalysisNumericalObjectKind::NumericalReceipt,
                AnalysisNumericalObjectKind::StatePublicationProfiles,
            ]
    {
        return Err(AnalysisBridgeError::Invalid(
            "structural modal inputs or outputs differ from the workload contract".into(),
        ));
    }

    let workload = decode_prepared_structural_modal_workload(workload_input)?;
    let prestress_state = prestress_input
        .map(decode_prepared_semantic_state)
        .transpose()?;
    let mesh = SolverMeshArtifact::canonical_decode(&mesh_input.payload())
        .map_err(|error| AnalysisBridgeError::Invalid(error.to_string()))?;
    mesh.validate_canonical()
        .map_err(|error| AnalysisBridgeError::Invalid(error.to_string()))?;
    let constraints =
        CanonicalStructuralConstraintPlan::from_canonical_bytes(&constraint_input.payload())
            .map_err(|error| AnalysisBridgeError::Invalid(error.to_string()))?;
    let resource_plan = FeaResourcePlan::from_canonical_bytes(&resource_input.payload())
        .map_err(|error| AnalysisBridgeError::Invalid(error.to_string()))?;
    let topology_digest = runmat_execution::Digest::from_bytes(*mesh.canonical_digest.bytes());
    let expected_constraint_identity = ConstraintPlanIdentity::new(
        invocation.host.workload.step,
        topology_digest,
        constraints
            .content_digest()
            .map_err(|error| AnalysisBridgeError::Invalid(error.to_string()))?,
    )?;
    if workload_input.manifest.logical_identity != workload.identity().digest()
        || mesh_input.manifest.logical_identity != topology_digest
        || constraint_input.manifest.logical_identity != expected_constraint_identity.digest()
        || prestress_input.is_some_and(|input| {
            prestress_state
                .as_ref()
                .is_none_or(|state| input.manifest.logical_identity != state.identity.digest())
        })
        || resource_input.manifest.logical_identity != resource_plan.identity.digest()
    {
        return Err(AnalysisBridgeError::Identity(
            "structural modal inputs differ from their canonical identities",
        ));
    }
    let expected_step = runmat_analysis_fea::execution::StepIdentity::from_solver_contract(
        runmat_analysis_fea::execution::SequenceIdentity::from_solver_contract(
            &workload.model().sequence,
        )?,
        workload.procedure_step()?,
    )?;
    if invocation.host.workload.step != expected_step {
        return Err(AnalysisBridgeError::Identity(
            "structural modal task names a different authored procedure step",
        ));
    }

    if let Some(capacity) = capacity {
        let work =
            runmat_analysis_fea::planning::resource::structural_modal_preparation_work_upper_bound(
                workload.model(),
                Some(&mesh),
            )?;
        capacity.ensure_capacity(work).await.map_err(|cause| {
            AnalysisBridgeError::FeaRun(runmat_analysis_fea::FeaRunError::Usage(cause))
        })?;
    }
    let original_inputs = prepared_input_resource_facts(invocation.inputs)?;
    let compiler_limit =
        runmat_analysis_fea::planning::resource::constraint_compilation_available_bytes(
            resource_plan.request.memory_bytes.min(
                workload
                    .procedure_step()?
                    .accuracy
                    .resources
                    .resident_byte_budget(),
            ),
            &original_inputs,
            resource_plan.input.worker.fixed_memory_bytes,
        )
        .map_err(|error| AnalysisBridgeError::Invalid(error.to_string()))?;
    let compiled = CanonicalStructuralConstraintPlan::compile_for_model_with_workspace_limit(
        workload.model(),
        Some(&mesh),
        compiler_limit,
    )
    .map_err(|error| {
        AnalysisBridgeError::LinearAssembly(
            runmat_analysis_fea::assembly::LinearAssemblyError::ConstraintPlan(error),
        )
    })?;
    if compiled.plan() != &constraints {
        return Err(AnalysisBridgeError::Identity(
            "modal constraint plan differs from original bounded compilation",
        ));
    }

    let fields = structural_observable_field_definitions()
        .map_err(|error| AnalysisBridgeError::Invalid(error.to_string()))?;
    let observations =
        runmat_analysis_fea::results::observation::resolve_structural_observation_plan(
            workload.procedure_step()?,
            workload.model(),
            Some(&mesh),
            &constraints,
            &fields,
            ObservationLimits::default(),
        )
        .map_err(AnalysisBridgeError::from)?;
    let result_output =
        structural_modal_result_output_resource_facts(Some(&mesh), &constraints, &workload)
            .map_err(AnalysisBridgeError::Resource)?;
    // The submitted plan records its solve path; the re-derivation reproduces that path and the
    // solver follows it.
    let path = runmat_analysis_fea::planning::resource::recorded_modal_solve_path(&resource_plan)
        .ok_or_else(|| {
        AnalysisBridgeError::Invalid("structural modal resource plan records no solve path".into())
    })?;
    let expected_resource_plan =
        runmat_analysis_fea::planning::resource::build_structural_modal_resource_plan_selecting(
        runmat_analysis_fea::planning::resource::StructuralModalResourcePlanningInput {
        mesh: Some(&mesh),
        compilation: &compiled,
        observations: &observations,
        workload: &workload,
        prestress_state: prestress_state.as_ref(),
        accelerator_requests: &resource_plan.request.accelerators,
        prepared: PreparedStructuralModalResourceFacts {
            local_execution:
                runmat_analysis_fea::planning::resource::LocalExecutionPlan::from_cpu_millicores(
                    resource_plan.request.cpu_millicores,
                )
                .map_err(|error| AnalysisBridgeError::Invalid(error.to_string()))?,
            inputs: prepared_input_resource_facts(&inputs_except_resource_plan(&invocation))?,
            result_output,
            receipt_output: projected_output_resource_facts(
                structural_modal_receipt_payload_bytes_upper_bound(),
            )?,
            state_profiles_output:
                crate::structural_state_profiles_output_facts(
                    workload.model(),
                    workload.procedure_step()?,
                    &[SemanticStatePublicationSource::ModalBasis],
                    Digest::from_bytes(*mesh.canonical_digest.bytes()),
                )?,
            output_set: projected_output_set_resource_facts(),
        },
        },
        runmat_analysis_fea::planning::resource::ModalSolveSelection::Recorded(path),
    )
    .map_err(AnalysisBridgeError::Resource)?;
    if resource_plan != expected_resource_plan
        || resource_plan.input.phase
            != FeaResourcePhase::StructuralModalExtraction(workload.identity())
    {
        return Err(AnalysisBridgeError::Identity(
            "structural modal resource plan does not converge from authoritative inputs",
        ));
    }

    drop(compiled);
    let cpu_threads = usize::from(
        runmat_analysis_fea::planning::resource::LocalThreadCount::from_cpu_millicores(
            resource_plan.request.cpu_millicores,
        )
        .map_err(|error| AnalysisBridgeError::Invalid(error.to_string()))?
        .get(),
    );
    let solve: StructuralModalSolve<'_> = Box::new(|| match prestress_state.as_ref() {
        Some(state) => runmat_analysis_fea::execute_structural_prestressed_modal_workload_on_path(
            &workload, &mesh, state, path,
        ),
        None => {
            runmat_analysis_fea::execute_structural_modal_workload_on_path(&workload, &mesh, path)
        }
    });
    // The solve (assembly, reduction, factorization and eigensolve) is one synchronous block
    // with no quote. An owner that cannot renew inside it reserves ahead first.
    if let Some(capacity) = capacity {
        capacity.reserve_ahead().await.map_err(|cause| {
            AnalysisBridgeError::FeaRun(runmat_analysis_fea::FeaRunError::Usage(cause))
        })?;
    }
    let result = run_solve(cpu_threads, solve)
        .map_err(AnalysisBridgeError::Invalid)?
        .map_err(AnalysisBridgeError::FeaRun)?;
    let receipt = StructuralModalNumericalReceipt::new(invocation.host.workload.identity, &result)?;
    let payload = result.canonical_bytes()?;
    let profiles = crate::structural_state_publication_profiles(
        workload.model(),
        workload.procedure_step()?,
        receipt.source_result(),
        Digest::sha256(&payload),
        crate::StructuralStateProfileResult::Modal(&result),
    )?;
    Ok(vec![
        AnalysisKernelOutput::whole(
            AnalysisNumericalObjectKind::SolverResult,
            receipt.source_result().digest(),
            payload,
        ),
        AnalysisKernelOutput::whole(
            AnalysisNumericalObjectKind::NumericalReceipt,
            receipt.identity().digest(),
            receipt.canonical_bytes()?,
        ),
        AnalysisKernelOutput::whole(
            AnalysisNumericalObjectKind::StatePublicationProfiles,
            profiles.identity(),
            profiles.canonical_bytes()?,
        ),
    ])
}

fn inputs_except_resource_plan(
    invocation: &AnalysisKernelInvocation<'_>,
) -> Vec<crate::PreparedAnalysisObjects> {
    invocation
        .inputs
        .iter()
        .filter(|input| input.manifest.kind != AnalysisNumericalObjectKind::ResourcePlan)
        .cloned()
        .collect()
}
