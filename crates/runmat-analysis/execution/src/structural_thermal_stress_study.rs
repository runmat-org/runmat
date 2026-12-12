//! Thermal stress: a retained thermal state feeding a terminal thermomechanical preload.
//!
//! The authored study is `thermal steady` followed by `thermomechanical preload` with no
//! prestress consumer. The shared prestress producer owns the preload solve and its declared
//! geometric-stiffness publication, so the static result and its states carry the same lineage
//! as the preload of a prestressed modal, buckling or harmonic study.
use std::collections::BTreeSet;

use runmat_analysis_fea::execution::{AnalysisTaskIdentity, StructuralStudyWorkloads};
use runmat_analysis_fea::planning::resource::LocalExecutionPlan;
use runmat_execution::{resource::AcceleratorRequest, Digest, ProgramRevision};
use runmat_execution_artifact::{
    cache::CacheImport, object::ObjectInventoryLimits, ArtifactAccess, ProgramExecutionResponse,
};
use runmat_meshing_core::SolverMeshArtifact;

use crate::structural_prestress_producer::{
    StructuralPrestressProducerCoordinator, StructuralPrestressProducerPreparation,
};
use crate::{
    AnalysisBridgeError, AnalysisBridgeResult, AnalysisCapabilityRequirement,
    ImportedSemanticState, ImportedStructuralLinearResult, PreparedSemanticStatePublication,
    PreparedStructuralLinearProgram, ThermalPrestressSource,
};

/// Placement-neutral inputs for an authored thermal → terminal preload study.
pub struct StructuralThermalStressStudyPreparation {
    pub authored_study_digest: Digest,
    pub frozen_project_digest: Option<Digest>,
    pub workloads: StructuralStudyWorkloads,
    pub mesh: SolverMeshArtifact,
    pub artifact_access: ArtifactAccess,
    pub program_revision: ProgramRevision,
    pub chunk_bytes: usize,
    pub inventory_limits: ObjectInventoryLimits,
    pub required_capabilities: BTreeSet<AnalysisCapabilityRequirement>,
    pub accelerator_requests: Vec<AcceleratorRequest>,
    pub local_execution: LocalExecutionPlan,
}

/// Runs the preload of a thermal stress study against its authenticated thermal source.
pub struct StructuralThermalStressStudyCoordinator {
    producer: StructuralPrestressProducerCoordinator,
}

impl StructuralThermalStressStudyCoordinator {
    pub fn new(
        preparation: StructuralThermalStressStudyPreparation,
        source: ThermalPrestressSource,
    ) -> AnalysisBridgeResult<Self> {
        preparation.workloads.validate()?;
        let prefix = preparation.workloads.prestress_prefix()?;
        let thermal = prefix
            .thermal
            .ok_or_else(|| invalid("thermal stress coordination requires a thermal producer"))?;
        if !prefix.consumer_step_ids.is_empty() {
            return Err(invalid(
                "thermal stress coordination requires a terminal preload without consumers",
            ));
        }
        let producer = StructuralPrestressProducerCoordinator::new(
            StructuralPrestressProducerPreparation {
                thermal_workload: Some(thermal.clone()),
                authored_study_digest: preparation.authored_study_digest,
                frozen_project_digest: preparation.frozen_project_digest,
                preload_workload: prefix.preload.clone(),
                mesh: preparation.mesh,
                artifact_access: preparation.artifact_access,
                program_revision: preparation.program_revision,
                chunk_bytes: preparation.chunk_bytes,
                inventory_limits: preparation.inventory_limits,
                required_capabilities: preparation.required_capabilities,
                accelerator_requests: preparation.accelerator_requests,
                local_execution: preparation.local_execution,
            },
            Some(source),
        )?;
        Ok(Self { producer })
    }

    pub fn preload_dependencies(&self) -> Vec<AnalysisTaskIdentity> {
        self.producer.preload_dependencies()
    }

    pub fn prepare_preload(&mut self) -> AnalysisBridgeResult<PreparedStructuralLinearProgram> {
        self.producer.prepare_preload()
    }

    pub fn complete_preload(
        &mut self,
        source: &impl CacheImport,
        response: ProgramExecutionResponse,
        prepared: &PreparedStructuralLinearProgram,
    ) -> AnalysisBridgeResult<()> {
        self.producer.complete_preload(source, response, prepared)
    }

    pub fn prepare_state(&mut self) -> AnalysisBridgeResult<PreparedSemanticStatePublication> {
        self.producer.prepare_state()
    }

    pub fn complete_state(
        &mut self,
        source: &impl CacheImport,
        response: ProgramExecutionResponse,
        prepared: &PreparedSemanticStatePublication,
    ) -> AnalysisBridgeResult<()> {
        self.producer.complete_state(source, response, prepared)
    }

    pub fn preload_task_identity(&self) -> Option<AnalysisTaskIdentity> {
        self.producer.preload_task_identity()
    }

    pub fn state_task_identity(&self) -> Option<AnalysisTaskIdentity> {
        self.producer.state_task_identity()
    }

    pub fn preload_result(&self) -> Option<&ImportedStructuralLinearResult> {
        self.producer.preload_result()
    }

    pub fn semantic_state(&self) -> Option<&ImportedSemanticState> {
        self.producer.semantic_state()
    }
}

fn invalid(message: impl Into<String>) -> AnalysisBridgeError {
    AnalysisBridgeError::Invalid(message.into())
}
