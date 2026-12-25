//! Preserve physical assembly and preload semantics while capturing a local proof source once.
use super::*;
use crate::assembly::{
    assemble_structural_modal_system, assemble_structural_perturbation_system,
    assemble_structural_system_borrowed, StructuralFormulationRequirement,
};

pub(super) fn assemble(
    model: &AnalysisModel,
    excitations: &crate::excitation::RealizedExcitations,
    mesh: Option<&SolverMeshArtifact>,
    preload: Option<&crate::pipeline::structural_linearization::StructuralLinearizationArtifact>,
    capture: &mut SolidEnergyPreparation,
) -> Result<crate::assembly::AssemblySummary, FeaRunError> {
    if let Some(preload) = preload {
        // A geometric tangent is not certified by the elastic local source.
        assemble_structural_perturbation_system(
            model,
            excitations,
            mesh.cloned(),
            StructuralFormulationRequirement::SyntheticOperator,
            preload.elastic_temperature(),
        )
    } else if SolidEnergyPreparation::supports_model(model) {
        assemble_structural_modal_system(model, excitations, mesh, capture)
    } else {
        assemble_structural_system_borrowed(
            model,
            excitations,
            mesh,
            StructuralFormulationRequirement::SyntheticOperator,
        )
    }
    // Keep an accounting or cancellation cause typed; other failures keep their text.
    .map_err(FeaRunError::from)
}
