//! Physics-neutral whole-study evidence envelope shared by typed publication adapters.
use super::AnalysisStudyRunData;
use runmat_analysis_fea::study::CompiledAnalysisStudy;
use runmat_execution::Digest;
use runmat_meshing_core::{MeshingEvidence, SolverMeshArtifact, StableDigest};

/// The format of a saved study.
const STUDY_RESULT_SCHEMA_VERSION: u16 = 1;

/// The generic axes retain each physics owner's actual workload and numerical evidence schema.
/// Field names and ordering preserve the existing structural typed-result JSON contract.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct StudyResultManifest<Workloads, NumericalEvidence> {
    schema_version: u16,
    study_definition_digest: Digest,
    compiled: CompiledAnalysisStudy,
    workload_digest: Digest,
    workloads: Workloads,
    solver_mesh_digest: StableDigest,
    meshing_evidence: MeshingEvidence,
    numerical_evidence: NumericalEvidence,
    public_run: AnalysisStudyRunData,
}

/// The runs of a saved study, read without its plans and numerical evidence.
#[derive(serde::Deserialize)]
struct SavedStudyRuns {
    public_run: SavedStudySteps,
}

#[derive(serde::Deserialize)]
struct SavedStudySteps {
    steps: Vec<SavedStudyStep>,
}

#[derive(serde::Deserialize)]
struct SavedStudyStep {
    run_id: String,
}

pub(super) fn load_for_reassessment(
    definition: Digest,
    path: &std::path::Path,
) -> Result<
    (CompiledAnalysisStudy, AnalysisStudyRunData),
    super::structural_study::StudyEvidenceReadError,
> {
    let payload = load_payload(path)?;
    // Before the study itself is read: this version may not know every entry of an earlier one,
    // and a study without criteria is refused as well.
    let saved = <SavedStudyRuns as serde::Deserialize>::deserialize(&payload)
        .map_err(|error| error.to_string())?;
    for step in &saved.public_run.steps {
        if let Some(origin) = super::storage::saved_record_origin(&step.run_id)? {
            origin.admit(&step.run_id, super::storage::ResultUse::Assess)?;
        }
    }
    decode(definition, payload)
}

/// A manifest grows with the mesh and the stored times, so it is read within the memory this
/// process may use, the authority that bounded saving it.
fn load_payload(
    path: &std::path::Path,
) -> Result<serde_json::Value, super::structural_study::StudyEvidenceReadError> {
    let maximum_bytes = super::configuration::publication_staging_budget()?;
    let payload = super::storage::capture_artifact_store()?
        .load_publication_manifest_path(path, maximum_bytes)
        .map_err(super::structural_study::StudyEvidenceReadError::from)?;
    // Its checksums fit, so a number above the known one is a later version's format.
    if super::storage::record_format::is_newer_number(
        payload.get("schema_version"),
        STUDY_RESULT_SCHEMA_VERSION,
    ) {
        return Err(super::storage::SAVED_BY_A_NEWER_VERSION.into());
    }
    Ok(payload)
}

pub(super) fn decode(
    definition: Digest,
    payload: serde_json::Value,
) -> Result<
    (CompiledAnalysisStudy, AnalysisStudyRunData),
    super::structural_study::StudyEvidenceReadError,
> {
    // Opaque family-owned numerical values are not duplicated into an assessment input. The
    // evidence envelope authenticates them; scalar lookup uses the individual run's store.
    let manifest: StudyResultManifest<serde::de::IgnoredAny, serde::de::IgnoredAny> =
        serde_json::from_value(payload).map_err(|error| error.to_string())?;
    if manifest.schema_version != STUDY_RESULT_SCHEMA_VERSION
        || manifest.study_definition_digest != definition
        || manifest
            .compiled
            .definition_digest()
            .map_err(|error| error.to_string())?
            != definition
        || manifest.public_run.study_fingerprint != definition.to_string()
        || manifest.public_run.study_id != manifest.compiled.study_id
        || manifest.public_run.model_id != manifest.compiled.model.model_id.0
        || manifest.solver_mesh_digest != manifest.compiled.solver_mesh_digest
    {
        return Err("saved study publication differs from its compiled revision".into());
    }
    for step in &manifest.public_run.steps {
        // Only a result that is recorded as another release's may hold unchecked plans.
        if has_unchecked_usage(step)
            && !super::storage::record_origin(&step.run_id)?.is_some_and(|origin| origin.view_only)
        {
            return Err(format!(
                "the memory plans of result `{}` differ from the plans of this version",
                step.run_id
            )
            .into());
        }
    }
    Ok((manifest.compiled, manifest.public_run))
}

fn has_unchecked_usage(step: &super::AnalysisStudyStepRunData) -> bool {
    use super::{AnalysisStudyStepNumericalResultData as Data, PublishedResourceUsage::Unchecked};
    match &step.numerical_result {
        Data::StructuralResponseSpectrum(result) => matches!(result.resource_usage, Unchecked(_)),
        Data::StructuralRandomResponse(result) => matches!(result.resource_usage, Unchecked(_)),
        Data::Standard | Data::AcousticFrequency(_) | Data::StructuralFrequency(_) => false,
    }
}

impl<Workloads, NumericalEvidence> StudyResultManifest<Workloads, NumericalEvidence> {
    pub(super) fn compiled(&self) -> &CompiledAnalysisStudy {
        &self.compiled
    }
    pub(super) fn set_public_run(&mut self, public_run: AnalysisStudyRunData) {
        self.public_run = public_run;
    }
    pub(super) fn new(
        study: runmat_analysis_fea::study::AnalysisStudyDefinition<'_>,
        workload_digest: Digest,
        workloads: &Workloads,
        mesh: &SolverMeshArtifact,
        meshing_evidence: &MeshingEvidence,
        numerical_evidence: NumericalEvidence,
        publication: &mut super::structural_study::publication::DeferredStudyRun,
    ) -> Result<
        (Self, super::storage::publication::OwnedCopyReservation),
        super::storage::AnalysisPublicationError,
    >
    where
        Workloads: serde::Serialize + Clone,
        NumericalEvidence: serde::Serialize,
    {
        let compiled = study.compiled();
        let public_run = &publication.published.data;
        let reservation = publication.staging.admit_compiled_manifest_copy(
            compiled,
            &(workloads, meshing_evidence, &numerical_evidence, public_run),
        )?;
        let definition = study.digest();
        if public_run.study_fingerprint != definition.to_string() {
            return Err("study result manifest differs from published definition identity".into());
        }
        Ok((
            Self {
                schema_version: STUDY_RESULT_SCHEMA_VERSION,
                study_definition_digest: definition,
                compiled: compiled.clone(),
                workload_digest,
                workloads: workloads.clone(),
                solver_mesh_digest: mesh.canonical_digest,
                meshing_evidence: meshing_evidence.clone(),
                numerical_evidence,
                public_run: public_run.clone(),
            },
            reservation,
        ))
    }
}

/// Read the original authenticated publication for saved-result presentation.
/// This does not execute, reassess, or qualify it under a newer implementation.
pub fn read_saved_study_publication(
    definition: Digest,
    path: &std::path::Path,
) -> Result<AnalysisStudyRunData, String> {
    load_payload(path)
        .and_then(|payload| decode(definition, payload))
        .map(|(_, publication)| publication)
        .map_err(|error| match error {
            super::structural_study::StudyEvidenceReadError::Invalid(message)
                if message == super::storage::SAVED_BY_A_NEWER_VERSION =>
            {
                message
            }
            error => error.to_string(),
        })
}

/// A solver state held by reference. The state itself is persisted once as canonical binary in
/// the run's state store; the record keeps its header, whose identity it can re-derive.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PersistedStateEvidence {
    pub producer: runmat_analysis_fea::execution::StepIdentity,
    pub state_id: runmat_analysis_core::StateId,
    pub kind: runmat_analysis_core::StateKind,
    pub completeness: runmat_analysis_core::StateCompleteness,
    pub persistence: runmat_analysis_core::StatePersistence,
    pub identity: runmat_analysis_fea::execution::StateIdentity,
    pub content_digest: Digest,
    pub topology_digest: Digest,
    pub source_result: runmat_analysis_fea::execution::SolverResultIdentity,
    pub artifact_path: String,
}

impl PersistedStateEvidence {
    pub(super) fn persist(
        state: &runmat_analysis_fea::execution::CanonicalSemanticState,
        study_digest: Digest,
        staging: &super::storage::AnalysisPublicationBuilder,
    ) -> Result<Self, super::storage::AnalysisPublicationError> {
        Self::persist_in(&study_digest.to_string(), state, staging)
    }

    pub(super) fn persist_in(
        study_fingerprint: &str,
        state: &runmat_analysis_fea::execution::CanonicalSemanticState,
        staging: &super::storage::AnalysisPublicationBuilder,
    ) -> Result<Self, super::storage::AnalysisPublicationError> {
        Ok(Self {
            artifact_path: staging.persist_state(study_fingerprint, state)?,
            producer: state.producer,
            state_id: state.state_id.clone(),
            kind: state.kind,
            completeness: state.completeness,
            persistence: state.persistence,
            identity: state.identity,
            content_digest: state.content_digest,
            topology_digest: state.topology_digest,
            source_result: state.source_result,
        })
    }

    /// Re-derive the identity from the recorded header and content digest.
    pub fn verify_identity(&self) -> Result<(), String> {
        let derived = runmat_analysis_fea::execution::CanonicalSemanticState::identity_for(
            self.producer,
            &self.state_id,
            self.kind,
            self.completeness,
            self.persistence,
            self.topology_digest,
            self.source_result,
            self.content_digest,
        )
        .map_err(|error| error.to_string())?;
        if derived != self.identity || self.artifact_path.trim().is_empty() {
            return Err("persisted state reference differs from its header".into());
        }
        Ok(())
    }
}
