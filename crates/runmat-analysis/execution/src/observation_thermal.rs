//! Admission of observations over the accepted samples of an already published thermal solve.
use super::*;
use runmat_analysis_fea::planning::resource::ObservationPartitionSourceWorkspace;
use runmat_analysis_fea::results::field::RecoveredFieldDefinition;
use runmat_analysis_fea::results::observation::{
    resolve_observation_plan, ThermalObservationAuthority,
};
use runmat_analysis_fea::topology::AnalysisProjection;

/// The samples of one solve share its workload, mesh and complete history, so these are checked
/// once; the plan and the fields of a sample are its own. The checks serve another sample only
/// while every input of them is still equal; any difference repeats all of them.
pub(crate) struct ThermalHistoryAdmission {
    inputs: HistoryInputs,
    workload: AdmittedObservationWorkload,
    mesh: SolverMeshArtifact,
    authority: ThermalObservationAuthority,
    projection: AnalysisProjection,
    field_catalog: PreparedAnalysisObjects,
    source_workspace: ObservationPartitionSourceWorkspace,
}

/// Every input of the checks except the manifest, which the admitted catalog holds.
struct HistoryInputs {
    source_host: AnalysisHostWorkload,
    output: AnalysisOutputRoot,
    access: ArtifactAccess,
    source_workload: ObservationWorkloadSource,
    mesh: Option<PreparedAnalysisObjects>,
    sequence: SequenceIdentity,
    step: ProcedureStep,
    limits: ObservationLimits,
    chunk_bytes: usize,
    inventory_limits: ObjectInventoryLimits,
}

struct ThermalSample<'a> {
    manifest: &'a ThermalSolverResultManifest,
    output: &'a AnalysisOutputRoot,
    access: &'a ArtifactAccess,
    ordinal: usize,
}

impl<'a> ThermalSample<'a> {
    fn of(preparation: &'a ObservationPreparation) -> AnalysisBridgeResult<Self> {
        let ObservationPublishedSource::Thermal {
            manifest,
            output,
            access,
            sample_ordinal,
        } = &preparation.source
        else {
            return Err(AnalysisBridgeError::Identity(
                "thermal observation requires thermal source",
            ));
        };
        Ok(Self {
            manifest,
            output,
            access,
            ordinal: *sample_ordinal,
        })
    }

    fn definitions(&self) -> AnalysisBridgeResult<Vec<RecoveredFieldDefinition>> {
        let fields =
            self.manifest
                .fields
                .get(self.ordinal)
                .ok_or(AnalysisBridgeError::Identity(
                    "thermal observation sample absent",
                ))?;
        Ok(fields
            .iter()
            .map(|entry| entry.definition.clone())
            .collect())
    }
}

pub(super) fn admit_thermal(
    preparation: &ObservationPreparation,
) -> AnalysisBridgeResult<AdmittedObservation> {
    ThermalHistoryAdmission::new(preparation)?.sample(preparation)
}

/// Admit a sample with the checks `retained` holds, or with new ones where an input differs.
pub(super) fn admit_thermal_retained(
    preparation: &ObservationPreparation,
    retained: &mut Option<ThermalHistoryAdmission>,
) -> AnalysisBridgeResult<AdmittedObservation> {
    if let Some(history) = retained {
        if history.serves(preparation)? {
            return history.sample(preparation);
        }
    }
    // A refused source leaves nothing behind that a later sample could use.
    *retained = None;
    retained
        .insert(ThermalHistoryAdmission::new(preparation)?)
        .sample(preparation)
}

impl ThermalHistoryAdmission {
    /// Whether the checks hold for `preparation`: every input of them is equal.
    pub(crate) fn serves(
        &self,
        preparation: &ObservationPreparation,
    ) -> AnalysisBridgeResult<bool> {
        let sample = ThermalSample::of(preparation)?;
        let inputs = &self.inputs;
        Ok(inputs.source_host == preparation.source_host
            && &inputs.output == sample.output
            && &inputs.access == sample.access
            && inputs.sequence == preparation.sequence
            && inputs.step == preparation.step
            && inputs.limits == preparation.limits
            && inputs.chunk_bytes == preparation.chunk_bytes
            && inputs.inventory_limits == preparation.inventory_limits
            && inputs.source_workload == preparation.source_workload
            && inputs.mesh == preparation.mesh
            && self.authority.manifest() == sample.manifest)
    }

    fn new(preparation: &ObservationPreparation) -> AnalysisBridgeResult<Self> {
        let sample = ThermalSample::of(preparation)?;
        let manifest = sample.manifest;
        preparation.source_host.validate()?;
        manifest.validate()?;
        if preparation.source_host.workload.kind != AnalysisWorkKind::SolveThermal
            || preparation.source_host.workload.outputs
                != vec![
                    AnalysisNumericalObjectKind::SolverResult,
                    AnalysisNumericalObjectKind::NumericalReceipt,
                    AnalysisNumericalObjectKind::StatePublicationProfiles,
                ]
            || sample.output.kind != AnalysisNumericalObjectKind::SolverResult
            || sample.output.logical_identity != manifest.identity().digest()
            || preparation.source_host.workload.step != manifest.producer
            || sample.access != &preparation.source_host.artifact_access
            || preparation.chunk_bytes == 0
        {
            return Err(AnalysisBridgeError::Identity(
                "thermal observation source differs from completed solve",
            ));
        }
        let workload = preparation.source_workload.decode()?;
        let AdmittedObservationWorkload::Thermal(thermal) = &workload else {
            return Err(AnalysisBridgeError::Identity(
                "thermal observation requires thermal workload",
            ));
        };
        let workload_objects = preparation.source_workload.objects();
        let workload_input = unique_workload_input(
            &preparation.source_host,
            AnalysisNumericalObjectKind::ThermalWorkload,
        )?;
        if workload_input.logical_identity != thermal.identity()?.digest()
            || workload_input.logical_identity != workload_objects.manifest.logical_identity
            || workload_input.payload_digest != workload_objects.manifest.payload_digest
            || workload_input.manifest_digest != workload_objects.root.digest
        {
            return Err(AnalysisBridgeError::Identity(
                "thermal observation workload differs from producing task",
            ));
        }
        let mesh_objects = preparation
            .mesh
            .as_ref()
            .ok_or(AnalysisBridgeError::Identity(
                "thermal observations require canonical mesh",
            ))?;
        let mesh_input =
            unique_workload_input(&preparation.source_host, AnalysisNumericalObjectKind::Mesh)?;
        if mesh_objects.manifest.kind != AnalysisNumericalObjectKind::Mesh
            || mesh_input.logical_identity != mesh_objects.manifest.logical_identity
            || mesh_input.payload_digest != mesh_objects.manifest.payload_digest
            || mesh_input.manifest_digest != mesh_objects.root.digest
        {
            return Err(AnalysisBridgeError::Identity(
                "thermal observation mesh differs from producing task",
            ));
        }
        let invalid =
            |error: &dyn std::fmt::Display| AnalysisBridgeError::Invalid(error.to_string());
        let mesh = SolverMeshArtifact::canonical_decode(&mesh_objects.payload())
            .map_err(|error| invalid(&error))?;
        let projection = AnalysisProjection::derive(&mesh).map_err(|error| invalid(&error))?;
        if StepIdentity::from_solver_contract(preparation.sequence, &preparation.step)?
            != manifest.producer
            || !thermal
                .model
                .sequence
                .steps
                .iter()
                .any(|step| step == &preparation.step)
        {
            return Err(AnalysisBridgeError::Identity(
                "thermal observation step differs from authored source",
            ));
        }
        let authority = ObservationFieldCatalog::thermal(manifest.clone())?
            .admit_thermal_source(thermal, &mesh)?;
        let catalog = authority.catalog();
        let field_catalog = prepare_analysis_objects(
            AnalysisNumericalObjectKind::ObservationFieldCatalog,
            catalog.identity(),
            &catalog.canonical_bytes()?,
            preparation.chunk_bytes,
            ObjectNamespace::InputValue,
            preparation.inventory_limits,
        )?;
        let source_workspace =
            ObservationPartitionSourceWorkspace::thermal_history(thermal, manifest, &mesh)
                .map_err(|error| invalid(&error))?;
        Ok(Self {
            inputs: HistoryInputs {
                source_host: preparation.source_host.clone(),
                output: sample.output.clone(),
                access: sample.access.clone(),
                source_workload: preparation.source_workload.clone(),
                mesh: preparation.mesh.clone(),
                sequence: preparation.sequence,
                step: preparation.step.clone(),
                limits: preparation.limits,
                chunk_bytes: preparation.chunk_bytes,
                inventory_limits: preparation.inventory_limits,
            },
            workload,
            mesh,
            authority,
            projection,
            field_catalog,
            source_workspace,
        })
    }

    fn sample(
        &self,
        preparation: &ObservationPreparation,
    ) -> AnalysisBridgeResult<AdmittedObservation> {
        let sample = ThermalSample::of(preparation)?;
        // A field is named after its saved time, so each sample has its own plan.
        let definitions = sample.definitions()?;
        let plan = resolve_observation_plan(
            &preparation.step,
            &self.projection,
            &definitions,
            preparation.limits,
        )
        .map_err(|error| AnalysisBridgeError::Invalid(error.to_string()))?;
        let selection = self.authority.select(&plan, sample.ordinal)?;
        let request = ObservationEvaluationRequest::new(selection.clone(), plan)?;
        for accelerator in &preparation.accelerator_requests {
            accelerator
                .validate()
                .map_err(|error| AnalysisBridgeError::Invalid(error.to_string()))?;
        }
        Ok(AdmittedObservation {
            request,
            selection,
            field_catalog: self.field_catalog.clone(),
            workload: self.workload.clone(),
            mesh: Some(self.mesh.clone()),
            accelerator_requests: preparation.accelerator_requests.clone(),
            volume_mesh: None,
            source_workspace: self.source_workspace,
        })
    }
}
