//! Memory of the physical system that every response-spectrum and random-response task prepares.
//!
//! Each task assembles the operators to prove that its modal basis belongs to them, and keeps
//! them until its fields are recovered. Assembly tasks prepare the same system as solve tasks.
use runmat_analysis_core::{AnalysisModel, MechanicalDampingModel};
use runmat_meshing_core::SolverMeshArtifact;
use serde::{Deserialize, Serialize};

use crate::algebra::element_assembly::{element_batch_bytes, ElementOutputShape};

use super::{
    ByteCount, PhaseResourcePolicy, ResourcePlanningError, SolveResourcePolicy, SparseResourceFacts,
};

#[cfg(test)]
mod tests;

/// Two phases that run one after the other: `preparation_bytes` is released before the task
/// starts its own work, and `retained_bytes` stays until the task ends.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PreparedSystemResourceFacts {
    pub retained_bytes: ByteCount,
    pub preparation_bytes: ByteCount,
}

impl PreparedSystemResourceFacts {
    /// Workspace beside `output_bytes`, so that both together cover the larger phase.
    pub(super) fn workspace_beside(
        &self,
        task_workspace_bytes: u64,
        output_bytes: u64,
    ) -> Result<ByteCount, ResourcePlanningError> {
        let transient =
            task_workspace_bytes.max(self.preparation_bytes.0.saturating_sub(output_bytes));
        self.retained_bytes
            .0
            .checked_add(transient)
            .map(ByteCount)
            .ok_or(ResourcePlanningError::Overflow("prepared system workspace"))
    }
}

/// Memory of the element-output batch that fills the solid operators. The assembler that
/// allocates the batch supplies its size.
pub(super) fn solid_element_batch_bytes(
    model: &AnalysisModel,
    mesh: &SolverMeshArtifact,
) -> Result<u64, ResourcePlanningError> {
    let elements = &mesh.topology.volume_elements;
    let widest = elements
        .iter()
        .map(|element| element.node_ids.len() * 3)
        .max()
        .unwrap_or(0);
    let damped = model.materials.iter().any(|material| {
        !matches!(
            material.damping,
            None | Some(MechanicalDampingModel::Undamped)
        )
    });
    let shape = ElementOutputShape {
        matrices: if damped { 3 } else { 2 },
        vectors: 1,
        scalars: 1,
    };
    element_batch_bytes::<f64>(elements.len(), widest, shape)
        .and_then(|bytes| u64::try_from(bytes).ok())
        .ok_or(ResourcePlanningError::Overflow("element output batch"))
}

/// Row offsets, column indices and values of every operator.
pub(super) fn sparse_storage_bytes(
    sparse: &SparseResourceFacts,
) -> Result<u64, ResourcePlanningError> {
    let offsets = sparse.rows.0.checked_add(1);
    sparse
        .operator_nonzeros
        .iter()
        .try_fold(0_u64, |total, nonzeros| {
            let offsets = offsets?.checked_mul(8)?;
            total
                .checked_add(offsets)?
                .checked_add(nonzeros.0.checked_mul(16)?)
        })
        .ok_or(ResourcePlanningError::Overflow("prepared operator storage"))
}

/// Copy of the modal state that the prepared system keeps beside the decoded input.
pub(super) fn modal_state_copy_bytes(
    physical_dof_count: u64,
    mode_count: u64,
) -> Result<u64, ResourcePlanningError> {
    physical_dof_count
        .checked_mul(mode_count)
        .and_then(|values| values.checked_mul(8))
        .ok_or(ResourcePlanningError::Overflow("prepared modal state"))
}

/// Adds the retained modal state copy to both phases that follow the system preparation.
pub(super) fn retain_modal_state(
    copy_bytes: u64,
    solve_workspace_bytes: u64,
    phase_resources: &mut PhaseResourcePolicy,
) -> Result<SolveResourcePolicy, ResourcePlanningError> {
    let with_copy = |bytes: u64| {
        bytes
            .checked_add(copy_bytes)
            .map(ByteCount)
            .ok_or(ResourcePlanningError::Overflow("retained modal state"))
    };
    phase_resources.resident_bytes_upper_bound =
        with_copy(phase_resources.resident_bytes_upper_bound.0)?;
    Ok(SolveResourcePolicy::NoSolve {
        workspace_bytes_upper_bound: with_copy(solve_workspace_bytes)?,
    })
}
