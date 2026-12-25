//! A thermal catalog checked once against its workload and mesh, for every sample it holds.
use super::*;
use crate::results::observation::source::{require_no_face_topology, ThermalFieldSourceAuthority};

/// A thermal field catalog whose manifest matches its producing workload and one canonical
/// mesh. Only [`ObservationFieldCatalog::admit_thermal_source`] makes one, so a holder selects
/// the fields of each sample without checking the complete history again.
#[derive(Clone, Debug, PartialEq)]
pub struct ThermalObservationAuthority {
    catalog: ObservationFieldCatalog,
    projection_digest: Digest,
}

impl ObservationFieldCatalog {
    /// Check a thermal catalog against its producing workload and mesh.
    pub fn admit_thermal_source(
        self,
        workload: &ThermalWorkload,
        mesh: &SolverMeshArtifact,
    ) -> AnalysisExecutionResult<ThermalObservationAuthority> {
        self.validate()?;
        let ObservationFieldCatalogSource::Thermal { manifest } = &self.source else {
            return Err(invalid("expected thermal catalog"));
        };
        let projection_digest =
            ThermalFieldSourceAuthority::new(workload, manifest, mesh)?.projection_digest();
        Ok(ThermalObservationAuthority {
            catalog: self,
            projection_digest,
        })
    }
}

impl ThermalObservationAuthority {
    pub fn catalog(&self) -> &ObservationFieldCatalog {
        &self.catalog
    }

    pub fn manifest(&self) -> &ThermalSolverResultManifest {
        let ObservationFieldCatalogSource::Thermal { manifest } = &self.catalog.source else {
            unreachable!("only a thermal catalog is admitted")
        };
        manifest
    }

    /// The fields `plan` reads from one sample.
    pub fn select(
        &self,
        plan: &ResolvedObservationPlan,
        ordinal: usize,
    ) -> AnalysisExecutionResult<ObservationFieldSelection> {
        require_no_face_topology(plan)?;
        let fields = self.catalog.canonical_selected_fields(
            plan,
            ObservationSelectionCoordinate::ThermalSample { ordinal },
        )?;
        ObservationFieldSelection::thermal_validated_metadata(
            self.manifest(),
            self.projection_digest,
            ordinal,
            fields,
        )
    }
}
