//! A standalone modal solid plan's memory from mesh counts alone, for a check-time estimate
//! before any mesh exists.
//!
//! The terms are the preconditioned LOBPCG plan's (the path a constrained budget selects): the
//! operator patterns, assembly contributions, prepared mesh and decoded plan every solid plan
//! holds, then the modal search the mesh-based planner sizes with the same formulas: the reduced
//! operators, the AMG preconditioner of K, the LOBPCG working set and the expanded candidates,
//! and the recovered modal fields. Constraints are not known before meshing, so the reduced
//! dimension is the full one. The factor-free inertia count needs the pencil's numerical
//! pattern; like the static estimate's factorization fill, it stays an execution-time term.
use runmat_analysis_core::ProcedureStep;
use runmat_meshing_core::SolidMeshCounts;

use super::{
    checked_add, modal_output_value_count, modal_phase_value_count, modal_result_payload_bytes,
    modal_workspace_bytes, sizing, ResourcePlanningError, FIXED_WORKER_MEMORY_BYTES,
    FIXED_WORKER_SCRATCH_BYTES,
};
use crate::planning::resource::preflight::{counted_solid_operator, CountedSolidOperator};

/// A count-based standalone modal solid estimate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CountedModalSolidEstimate {
    pub nodes: u64,
    pub elements: u64,
    /// The subspace the search holds: the requested modes plus the boundary allowance.
    pub subspace_dimension: u64,
    /// Worker resident memory of the LOBPCG plan, with the prepared mesh.
    pub memory_bytes: u64,
    /// Worker scratch of the LOBPCG plan.
    pub scratch_bytes: u64,
}

/// Bounds a standalone modal solid's LOBPCG plan from mesh counts, serial execution. `step` is
/// the authored modal step; `policy` is the planning policy its workload is planned with.
pub fn estimate_modal_solid_from_counts(
    counts: SolidMeshCounts,
    step: &ProcedureStep,
    policy: crate::study::StructuralStudyPlanningPolicy,
) -> Result<CountedModalSolidEstimate, ResourcePlanningError> {
    let invalid = |error: &dyn std::fmt::Display| ResourcePlanningError::Invalid(error.to_string());
    let overflow = ResourcePlanningError::Overflow;
    let operator = counted_solid_operator(counts)?;
    let CountedSolidOperator {
        nodes,
        elements,
        dofs,
        stiffness_nonzeros,
        mass_nonzeros,
        ..
    } = operator;
    let (requested, convergence) =
        crate::study::modal_search_policy(step, policy).map_err(|error| invalid(&error))?;
    let reduced = usize::try_from(dofs).map_err(|_| overflow("counted modal dimension"))?;
    let subspace = convergence
        .admitted_subspace_dimension(reduced, requested)
        .map_err(|error| invalid(&error))?;
    let subspace = u64::try_from(subspace).map_err(|_| overflow("counted modal subspace"))?;
    let preconditioner_bytes = runmat_sparse_solvers::estimate::amg_bytes(
        reduced,
        usize::try_from(stiffness_nonzeros).map_err(|_| overflow("counted modal nonzeros"))?,
        3,
    );
    let workspace = modal_workspace_bytes(
        sizing::ModalWorkspaceDimensions {
            full: dofs,
            reduced: dofs,
            subspace,
            residual_vectors: 0,
        },
        sizing::ModalSearchStorage {
            stiffness_nonzeros,
            mass_nonzeros,
            eigensolver_values: sizing::modal_lobpcg_working_values(dofs, subspace, convergence)?,
            inertia_bytes: 0,
            residency: sizing::ModalSearchResidency::Multigrid {
                preconditioner_bytes,
            },
        },
    )?;
    let output_values = modal_output_value_count(dofs, subspace, 0)?;
    let phase_values = modal_phase_value_count(output_values, dofs, subspace, nodes, elements)?;
    let phase = modal_result_payload_bytes(phase_values, 0)?;
    let numerical = crate::planning::resource::estimate::operator_peak_resident_bytes(
        operator.persistent_bytes,
        operator.mesh_bytes,
        operator.plan_decoded_bytes,
        operator.assembly_bytes,
        workspace,
        phase,
    )?;
    let memory_bytes = [operator.plan_transport_bytes, FIXED_WORKER_MEMORY_BYTES]
        .into_iter()
        .try_fold(numerical, |sum, bytes| {
            checked_add(sum, bytes, "counted modal memory")
        })?;
    let scratch_bytes = checked_add(
        operator.assembly_scratch_bytes.max(phase),
        FIXED_WORKER_SCRATCH_BYTES,
        "counted modal scratch",
    )?;
    Ok(CountedModalSolidEstimate {
        nodes,
        elements,
        subspace_dimension: subspace,
        memory_bytes,
        scratch_bytes,
    })
}
