//! Capture host publication authority before original-input authentication/copying.
use crate::analysis::{configuration, storage};
use runmat_execution::Digest;
use std::sync::Arc;

pub(in crate::analysis) struct PublicationPreparation {
    pub(in crate::analysis) staging: storage::AnalysisPublicationBuilder,
    pub(in crate::analysis) store: Arc<dyn storage::AnalysisArtifactStore>,
    pub(in crate::analysis) retained_input: storage::publication::PreparationReservation,
}
impl PublicationPreparation {
    /// Persist mesh objects only after the captured publication ceiling admits
    /// their codec and immutable-collision workspaces.
    pub(in crate::analysis) fn persist_mesh(
        &self,
        mesh: &runmat_meshing_core::SolverMeshArtifact,
        evidence: &runmat_meshing_core::MeshingEvidence,
    ) -> Result<crate::analysis::meshing::ResolvedStudyMesh, storage::AnalysisPublicationError>
    {
        self.staging.admit_mesh_persistence(mesh, evidence)?;
        crate::analysis::meshing::persist_mesh_borrowed(mesh, evidence)
            .map_err(storage::AnalysisPublicationError::from)
    }

    pub(in crate::analysis) fn capture(
        definition: Digest,
        input: &impl serde::Serialize,
    ) -> Result<Self, storage::AnalysisPublicationError> {
        let maximum = configuration::publication_staging_budget()?;
        Self::capture_with_budget(definition, input, maximum)
    }

    /// Keep admission and failure diagnostics under the same captured host ceiling.
    pub(in crate::analysis) fn capture_with_budget(
        definition: Digest,
        input: &impl serde::Serialize,
        maximum: u64,
    ) -> Result<Self, storage::AnalysisPublicationError> {
        let mut staging = storage::AnalysisPublicationBuilder::new(definition, maximum)?;
        let retained_input = staging.admit_preparation(input)?;
        Ok(Self {
            staging,
            store: storage::capture_artifact_store()?,
            retained_input,
        })
    }
    /// Reserve typed completion owners separately from the retained original.
    pub(in crate::analysis) fn capture_with_completion_storage(
        definition: Digest,
        original_bytes: u64,
        copy_bytes: u64,
        maximum: u64,
    ) -> Result<(Self, storage::publication::OwnedCopyReservation), storage::AnalysisPublicationError>
    {
        let mut staging = storage::AnalysisPublicationBuilder::new(definition, maximum)?;
        let (retained_input, copies) =
            staging.admit_completion_storage(original_bytes, copy_bytes)?;
        Ok((
            Self {
                staging,
                store: storage::capture_artifact_store()?,
                retained_input,
            },
            copies,
        ))
    }

    pub(in crate::analysis) fn capture_catalog(
        definition: Digest,
        input: &impl serde::Serialize,
        catalog: &runmat_execution::value::PublishedObjectCatalog,
    ) -> Result<Self, storage::AnalysisPublicationError> {
        let mut prepared = Self::capture(definition, input)?;
        prepared.staging.admit_source_objects(&catalog.objects)?;
        Ok(prepared)
    }

    pub(in crate::analysis) fn admit_structural_sources(
        &mut self,
        result: &crate::analysis::StructuralStudyNumericalResult,
    ) -> Result<(), storage::AnalysisPublicationError> {
        use crate::analysis::StructuralStudyNumericalResult as Result;
        match result {
            Result::ThermalPrestress {
                thermal,
                thermal_source,
                structural,
                ..
            } => {
                thermal_source.admit_publication(thermal, &mut self.staging)?;
                self.admit_structural_sources(structural)
            }
            Result::StructuralFrequency(frequency) => self
                .staging
                .admit_source_objects(&frequency.object_catalog.objects),
            Result::StructuralPrestressedFrequency(result) => self
                .staging
                .admit_source_objects(&result.frequency.object_catalog.objects),
            Result::StructuralModalFrequency(result) => self
                .staging
                .admit_source_objects(&result.frequency.object_catalog.objects),
            Result::LinearSequence(_)
            | Result::StructuralModal(_)
            | Result::StructuralModalTransient(_)
            | Result::StructuralModalResponseSpectrum(_)
            | Result::StructuralRandomResponse(_)
            | Result::StructuralBuckling(_)
            | Result::StructuralPrestressedModal(_)
            | Result::StructuralTransient(_) => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests;
