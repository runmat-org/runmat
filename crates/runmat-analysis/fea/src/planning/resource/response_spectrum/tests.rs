//! Memory admitted for one spectrum direction, at sizes a unit test cannot solve.
use super::*;
use crate::{
    planning::resource::{
        admit_resource_plan, projected_canonical_output_resource_facts, ResourceAdmission,
        SolveResourcePolicy,
    },
    tests::response_spectrum_portable::{
        prepared_inputs, prepared_output_set, prepared_response, spectrum,
    },
};
use runmat_execution::resource::ResourceInventory;

/// A finer mesh of the same study: 30 modes at more than 59,000 DOFs.
const FINE_MESH_DOFS: u64 = 64_284;

/// Plans a real direction request, then gives it the phase policies of a study with `dofs`
/// degrees of freedom and `modes` combined modes.
fn sized_input(dofs: u64, modes: u64) -> FeaResourcePlanningInput {
    let (workload, prepared) = prepared_response(vec![spectrum("x", [1.0, 0.0, 0.0])]);
    let request = StructuralModalResponseSpectrumDirectionRequest::new(
        &workload,
        prepared.scope().clone(),
        0,
    )
    .unwrap();
    let projection = prepared.resources();
    let payload = projection
        .direction_payload_bytes_upper_bound(&request)
        .unwrap();
    let mut input = projection
        .plan_for_direction(
            &request,
            prepared_inputs(),
            projected_canonical_output_resource_facts(payload).unwrap(),
            prepared_output_set(),
            LocalExecutionPlan::serial(),
        )
        .unwrap()
        .input;
    let payload = payload + (dofs - projection.physical_dof_count) * 4 * 9;
    let output = projected_canonical_output_resource_facts(payload).unwrap();
    let operator = operator_mut(&mut input);
    let (workspace, phase_resources) =
        direction_phase_policies(dofs, modes + 8, modes * modes, 2, payload, &output).unwrap();
    operator.solve = SolveResourcePolicy::NoSolve {
        workspace_bytes_upper_bound: ByteCount(workspace),
    };
    operator.phase_resources = phase_resources;
    input
}

fn operator_mut(input: &mut FeaResourcePlanningInput) -> &mut StructuralOperatorResourceDemand {
    let FeaResourceDemand::StructuralModalResponseSpectrumDirection(demand) = &mut input.demand
    else {
        panic!("direction plan has the wrong typed demand");
    };
    &mut demand.operator
}

#[test]
fn work_vectors_are_charged_once_in_the_solve_phase() {
    for dofs in [3_000, FINE_MESH_DOFS, 1_000_000] {
        let mut construction = None;
        for modes in [3, 30, 300] {
            let mut input = sized_input(dofs, modes);
            let with = build_resource_plan(input.clone()).unwrap();
            operator_mut(&mut input).solve = SolveResourcePolicy::NoSolve {
                workspace_bytes_upper_bound: ByteCount(0),
            };
            let without = build_resource_plan(input).unwrap();

            let vectors = with.breakdown.workspace_bytes.0;
            assert_eq!(vectors, (dofs * (modes + 8) + modes * modes + 4) * 8);
            assert_eq!(without.breakdown.workspace_bytes.0, 0);
            // The result phase does not depend on the work vectors or the number of modes.
            let result = with.breakdown.phase_resident_bytes;
            assert_eq!(result, without.breakdown.phase_resident_bytes);
            assert_eq!(*construction.get_or_insert(result), result);
            // The phases follow one another, so the plan holds the larger of the two.
            let other = with
                .breakdown
                .assembly_contribution_bytes
                .0
                .max(result.0 + with.breakdown.output_set_bytes.0);
            assert_eq!(
                with.request.memory_bytes - without.request.memory_bytes,
                vectors.saturating_sub(other),
                "{dofs} DOFs, {modes} modes"
            );
            assert!(with.request.memory_bytes >= vectors.max(result.0));
        }
    }
}

#[test]
fn fine_mesh_with_thirty_modes_is_planned() {
    let input = sized_input(FINE_MESH_DOFS, 30);
    let plan = build_resource_plan(input).unwrap();
    // The regime under test: the work vectors outgrow the result's construction budget.
    assert!(plan.breakdown.workspace_bytes.0 > plan.breakdown.phase_resident_bytes.0);
}

#[test]
fn output_budget_below_the_retained_result_is_refused() {
    let mut input = sized_input(FINE_MESH_DOFS, 30);
    let phase = &mut operator_mut(&mut input).phase_resources;
    phase.resident_bytes_upper_bound = ByteCount(FINE_MESH_DOFS * 4 * 8 - 1);
    let error = build_resource_plan(input).unwrap_err().to_string();
    assert!(error.contains("below its scalar payload"), "{error}");
}

#[test]
fn study_larger_than_its_budget_is_refused() {
    let input = sized_input(FINE_MESH_DOFS, 300);
    let request = build_resource_plan(input.clone()).unwrap().request;
    let inventory = |memory_bytes| ResourceInventory {
        cpu_millicores: request.cpu_millicores,
        memory_bytes,
        scratch_bytes: request.scratch_bytes,
        accelerators: Vec::new(),
        capabilities: Default::default(),
    };
    assert!(matches!(
        admit_resource_plan(input.clone(), &inventory(request.memory_bytes)),
        ResourceAdmission::Admit { .. }
    ));
    assert!(matches!(
        admit_resource_plan(input, &inventory(request.memory_bytes - 1)),
        ResourceAdmission::Reject {
            reason: ResourcePlanningError::MemoryBudget { .. }
        }
    ));
}
