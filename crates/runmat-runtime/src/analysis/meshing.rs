//! Runtime composition boundary for canonical study meshing.

use std::path::{Path, PathBuf};

use runmat_meshing_core::CanonicalMeshingContract;
use sha2::{Digest as _, Sha256};

#[path = "meshing/persistence.rs"]
mod persistence;
#[path = "meshing/authority.rs"]
mod authority;
pub(crate) use authority::MeshFilesystemAuthority;

use super::{
    atomic_write_bytes, current_fea_runtime_config, default_fea_artifact_root,
    solver_mesh_artifact, AnalysisStudySpec,
};

pub(crate) struct ResolvedStudyMesh {
    pub artifact_path: Option<String>,
    pub evidence_path: Option<String>,
    pub native_locations: Vec<runmat_value::FeaMeshLocation>,
}

pub(super) enum StudyMeshingError {
    Message(String),
    Execution(crate::meshing::MeshingExecutionError),
}

pub(super) fn resolve_study_mesh(
    spec: &AnalysisStudySpec,
) -> Result<ResolvedStudyMesh, StudyMeshingError> {
    if let Some(path) = spec.solver_mesh_artifact_path.as_deref() {
        solver_mesh_artifact::load_solver_mesh_artifact(Path::new(path))
            .map_err(|error| StudyMeshingError::Message(error.to_string()))?;
        return Ok(ResolvedStudyMesh {
            artifact_path: Some(path.to_owned()),
            evidence_path: spec.meshing_evidence_artifact_path.clone(),
            native_locations: Vec::new(),
        });
    }
    let Some(request) = study_meshing_request(spec).map_err(StudyMeshingError::Message)? else {
        return Ok(ResolvedStudyMesh {
            artifact_path: None,
            evidence_path: None,
            native_locations: Vec::new(),
        });
    };
    let output = crate::meshing::execute_meshing(&request).map_err(StudyMeshingError::Execution)?;
    validate_and_persist_mesh(&output).map_err(StudyMeshingError::Message)
}

/// Resolve the same original request through the host's owned async mesher.
pub(super) async fn resolve_study_mesh_async(
    spec: &AnalysisStudySpec,
    context: &crate::operations::OperationContext,
) -> Result<ResolvedStudyMesh, crate::operations::OperationErrorEnvelope> {
    let rejected = |message| {
        super::operation_error(
            super::ANALYSIS_RUN_STUDY_OPERATION,
            super::ANALYSIS_RUN_STUDY_OP_VERSION,
            context,
            super::OperationErrorSpec {
                error_code: "RM.FEA.RUN_STUDY.MESHING_FAILED",
                error_type: super::OperationErrorType::Backend,
                retryable: false,
                severity: super::OperationErrorSeverity::Error,
            },
            message,
            std::collections::BTreeMap::new(),
        )
    };
    if let Some(path) = &spec.solver_mesh_artifact_path {
        // The caller reads and canonically validates this original input through
        // its async provider before topology construction and numerical work.
        return Ok(ResolvedStudyMesh {
            artifact_path: Some(path.clone()),
            evidence_path: spec.meshing_evidence_artifact_path.clone(),
            native_locations: Vec::new(),
        });
    }
    let Some(request) = study_meshing_request(spec).map_err(rejected)? else {
        return Ok(ResolvedStudyMesh {
            artifact_path: None,
            evidence_path: None,
            native_locations: Vec::new(),
        });
    };
    let output = crate::meshing::execute_meshing_async(&request)
        .await
        .map_err(|error| async_meshing_error(error, context))?;
    super::storage::with_artifact_access(true, |_| {
        super::fea_run_admission::FeaRunScope::check_publication_for_operation(
            super::ANALYSIS_RUN_STUDY_OPERATION,
            super::ANALYSIS_RUN_STUDY_OP_VERSION,
            context,
        )?;
        output
            .evidence
            .validate(&output.artifact)
            .map_err(|error| {
                rejected(format!(
                    "meshing provider returned invalid evidence: {error}"
                ))
            })?;
        persist_mesh_borrowed_typed(&output.artifact, &output.evidence)
            .map_err(|error| super::study_step_execution::study_artifact_error(error, context))
    })
    .await
    .map_err(|error| super::study_step_execution::study_artifact_error(error, context))?
}

pub(super) fn async_meshing_error(
    error: crate::meshing::MeshingExecutionError,
    context: &crate::operations::OperationContext,
) -> crate::operations::OperationErrorEnvelope {
    use crate::meshing::MeshingExecutionError;
    match error {
        MeshingExecutionError::Admission(denied) => denied.into_operation_error(
            super::ANALYSIS_RUN_STUDY_OPERATION,
            super::ANALYSIS_RUN_STUDY_OP_VERSION,
            context,
        ),
        MeshingExecutionError::WithLeaseFailure { primary, lease } => {
            super::fea_run_admission::entrypoints::merge_lease_error::<()>(
                Err(async_meshing_error(*primary, context)),
                Some(lease.into_operation_error(
                    super::ANALYSIS_RUN_STUDY_OPERATION,
                    super::ANALYSIS_RUN_STUDY_OP_VERSION,
                    context,
                )),
            )
            .expect_err("the original meshing operation failed")
        }
        MeshingExecutionError::Provider(
            crate::meshing::MeshingExecutionProviderError::Failure(failure),
        ) if failure.accounting_error.is_some() => {
            let cause = failure
                .accounting_error
                .expect("accounting cause checked above");
            super::fea_run_admission::FeaRunDenied::Accounting(cause).into_operation_error(
                super::ANALYSIS_RUN_STUDY_OPERATION,
                super::ANALYSIS_RUN_STUDY_OP_VERSION,
                context,
            )
        }
        MeshingExecutionError::Provider(error) => super::operation_error(
            super::ANALYSIS_RUN_STUDY_OPERATION,
            super::ANALYSIS_RUN_STUDY_OP_VERSION,
            context,
            super::OperationErrorSpec {
                error_code: "RM.FEA.RUN_STUDY.MESHING_FAILED",
                error_type: if crate::interrupt::is_cancelled() {
                    super::OperationErrorType::Cancelled
                } else {
                    super::OperationErrorType::Backend
                },
                retryable: false,
                severity: super::OperationErrorSeverity::Error,
            },
            error.to_string(),
            std::collections::BTreeMap::new(),
        ),
    }
}

fn study_meshing_request(
    spec: &AnalysisStudySpec,
) -> Result<Option<crate::meshing::MeshingExecutionRequest>, String> {
    let Some(settings) = spec.meshing_settings.clone() else {
        return Ok(None);
    };
    Ok(Some(crate::meshing::MeshingExecutionRequest {
        source_path: PathBuf::from(&spec.geometry.source.path),
        source_units: match &spec.geometry.source.unit_evidence {
            runmat_geometry_core::physical::LengthUnitEvidence::ExplicitFallback {
                declaration,
                ..
            } => Some(declaration.unit),
            _ => None,
        },
        expected_source_sha256: crate::meshing::parse_source_sha256(&spec.geometry.source.sha256)?,
        settings,
        contact_definitions: meshing_contact_definitions(spec),
    }))
}

fn validate_and_persist_mesh(
    output: &crate::meshing::MeshingExecutionOutput,
) -> Result<ResolvedStudyMesh, String> {
    output
        .evidence
        .validate(&output.artifact)
        .map_err(|error| format!("meshing provider returned invalid evidence: {error}"))?;
    persist_mesh_output(output)
}

pub(super) fn meshing_contact_definitions(
    spec: &AnalysisStudySpec,
) -> Vec<crate::meshing::MeshingContactDefinition> {
    meshing_contact_definitions_for_model(&spec.model).collect()
}

pub(super) fn meshing_contact_definitions_for_model(
    model: &runmat_analysis_core::AnalysisModel,
) -> impl Iterator<Item = crate::meshing::MeshingContactDefinition> + '_ {
    model
        .interfaces
        .iter()
        .filter(|interface| {
            matches!(
                interface.kind,
                runmat_analysis_core::AnalysisInterfaceKind::Contact(_)
            )
        })
        .map(|interface| crate::meshing::MeshingContactDefinition {
            side_a_face_selectors: vec![interface.primary.region_id.clone()],
            side_b_face_selectors: vec![interface.secondary.region_id.clone()],
        })
}

pub(crate) fn persist_mesh_output(
    output: &crate::meshing::MeshingExecutionOutput,
) -> Result<ResolvedStudyMesh, String> {
    persist_mesh_borrowed(&output.artifact, &output.evidence)
}

/// Persist a supplied mesh under the original invocation's filesystem.
/// This is mesh preparation, not admission to mesh or solve a study.
pub(crate) async fn persist_supplied_mesh(
    output: &crate::meshing::MeshingExecutionOutput,
) -> Result<ResolvedStudyMesh, super::storage::AnalysisPublicationError> {
    use super::storage;
    let logical = mesh_artifact_directory();
    let (selection, mut roots) = MeshFilesystemAuthority::capture(&[&logical])?;
    let root = roots.pop().expect("exactly one captured mesh directory");
    let provider = selection.provider();
    let maximum = super::configuration::publication_staging_budget()?;
    let namespace = provider.path_namespace();
    let virtual_root = namespace == runmat_filesystem::FsPathNamespace::VirtualRooted;
    let root = if virtual_root {
        runmat_filesystem::normalize_virtual_path(&root)?
    } else {
        root
    };
    if !namespace.is_absolute(&root) {
        return Err("the selected filesystem did not resolve the mesh directory".into());
    }
    // Only an explicitly absolute native root and a selected virtual path may
    // become durable descriptors. A private native CWD stays in the live value.
    let retain_native = !virtual_root && !namespace.is_absolute(&logical);
    let descriptor_directory = if retain_native { &logical } else { &root };
    if descriptor_directory.to_str().is_none() {
        return Err("the supplied mesh directory cannot be represented as text".into());
    }
    let pair = EncodedMeshPair::new(&output.artifact, &output.evidence, &selection)?;
    let mut descriptor = pair.descriptor(descriptor_directory);
    if retain_native {
        for (name, _) in &pair.files {
            descriptor.native_locations.push(
                selection.bind_native_location(descriptor_directory.join(name), root.join(name))?,
            );
        }
    }
    let persist = |access: &dyn runmat_filesystem::workspace_access::WorkspaceAccess,
                   pair: EncodedMeshPair| {
        persistence::publish_supplied_pair(
            access,
            pair.files,
            &pair.digests,
            MESH_PAIR_IDENTITIES,
            maximum,
            &|| selection.check(),
        )
    };
    // An enclosing artifact operation already owns the private stage.
    if let Some(scoped) = storage::scoped_artifact_provider() {
        let access = persistence::MeshPersistence::for_workspace(
            scoped.workspace_access(&root, true, maximum)?,
        )?;
        pair.stage(descriptor_directory, &access, &|| selection.check())?;
        return Ok(descriptor);
    }
    selection.check()?;
    match provider.workspace_access(&root, true, maximum) {
        Ok(scope) => {
            persist(scope.as_ref(), pair)?;
            return Ok(descriptor);
        }
        Err(error) if error.kind() == std::io::ErrorKind::Unsupported => {}
        Err(error) => return Err(error.into()),
    }
    storage::with_workspace_artifact_transaction(
        root.clone(),
        provider.clone(),
        true,
        maximum,
        || selection.check_owner(),
        |store| {
            let (_, staged) = store
                .filesystem_scope()
                .ok_or("mesh transaction did not provide its staged filesystem")?;
            let access = persistence::MeshPersistence::for_workspace(
                staged.workspace_access(&root, true, maximum)?,
            )?;
            pair.stage(descriptor_directory, &access, &|| selection.check())
        },
    )
    .await??;
    Ok(descriptor)
}

/// Persist original admitted inventories without constructing a second mesh owner.
pub(crate) fn persist_mesh_borrowed(
    artifact: &runmat_meshing_core::SolverMeshArtifact,
    evidence: &runmat_meshing_core::MeshingEvidence,
) -> Result<ResolvedStudyMesh, String> {
    persist_mesh_borrowed_typed(artifact, evidence).map_err(|error| error.to_string())
}

fn persist_mesh_borrowed_typed(
    artifact: &runmat_meshing_core::SolverMeshArtifact,
    evidence: &runmat_meshing_core::MeshingEvidence,
) -> Result<ResolvedStudyMesh, super::storage::AnalysisPublicationError> {
    let root = mesh_artifact_directory();
    let access = persistence::MeshPersistence::capture_typed(&root)?;
    persist_mesh_in(artifact, evidence, &root, &access)
}

fn mesh_artifact_directory() -> PathBuf {
    current_fea_runtime_config()
        .artifact_root
        .or_else(|| {
            std::env::var("RUNMAT_FEA_ARTIFACT_ROOT")
                .ok()
                .map(PathBuf::from)
        })
        .unwrap_or_else(default_fea_artifact_root)
        .join("meshes")
}

fn persist_mesh_in(
    artifact: &runmat_meshing_core::SolverMeshArtifact,
    evidence: &runmat_meshing_core::MeshingEvidence,
    root: &Path,
    access: &persistence::MeshPersistence,
) -> Result<ResolvedStudyMesh, super::storage::AnalysisPublicationError> {
    let pair = EncodedMeshPair::new(artifact, evidence, &MeshPersistenceCancellation)?;
    pair.stage(root, access, &|| Ok(()))?;
    Ok(pair.descriptor(root))
}

/// How each file of an [`EncodedMeshPair`] is identified when one is already stored: the solver
/// mesh by its decoded canonical digest, the evidence by the SHA-256 of its bytes.
const MESH_PAIR_IDENTITIES: [&dyn Fn(&[u8]) -> Option<String>; 2] =
    [&solver_mesh_digest, &content_sha256];

struct EncodedMeshPair {
    files: [(PathBuf, Vec<u8>); 2],
    /// The canonical digest that names each file, in `files` order.
    digests: [String; 2],
}

impl EncodedMeshPair {
    fn new(
        artifact: &runmat_meshing_core::SolverMeshArtifact,
        evidence: &runmat_meshing_core::MeshingEvidence,
        cancellation: &dyn runmat_meshing_core::MeshingCancellationSignal,
    ) -> Result<Self, super::storage::AnalysisPublicationError> {
        let artifact_digest = encode_digest(artifact.canonical_digest.bytes());
        let artifact_bytes = artifact
            .canonical_encode_with_cancellation(cancellation)
            .map_err(|error| error.to_string())?;
        let evidence_bytes = evidence
            .canonical_encode()
            .map_err(|error| error.to_string())?;
        let evidence_digest = encode_digest(&Sha256::digest(&evidence_bytes).into());
        Ok(Self {
            files: [
                (
                    format!("{artifact_digest}.solver-mesh.cbor").into(),
                    artifact_bytes,
                ),
                (
                    format!("{artifact_digest}-{evidence_digest}.meshing-evidence.cbor").into(),
                    evidence_bytes,
                ),
            ],
            digests: [artifact_digest, evidence_digest],
        })
    }

    fn descriptor(&self, root: &Path) -> ResolvedStudyMesh {
        ResolvedStudyMesh {
            artifact_path: Some(runmat_filesystem::logical_path_string(
                &root.join(&self.files[0].0),
            )),
            evidence_path: Some(runmat_filesystem::logical_path_string(
                &root.join(&self.files[1].0),
            )),
            native_locations: Vec::new(),
        }
    }

    fn stage(
        &self,
        root: &Path,
        access: &persistence::MeshPersistence,
        check: &impl Fn() -> std::io::Result<()>,
    ) -> Result<(), super::storage::AnalysisPublicationError> {
        for (((name, bytes), digest), identify) in self
            .files
            .iter()
            .zip(&self.digests)
            .zip(MESH_PAIR_IDENTITIES)
        {
            check()?;
            access.persist_typed(&persistence::MeshObject {
                path: &root.join(name),
                bytes,
                digest,
                identify,
            })?;
        }
        Ok(())
    }
}

/// Decode a stored solver mesh and return the canonical digest recomputed from its content.
fn solver_mesh_digest(bytes: &[u8]) -> Option<String> {
    runmat_meshing_core::SolverMeshArtifact::canonical_decode_with_cancellation(
        bytes,
        &MeshPersistenceCancellation,
    )
    .ok()
    .map(|artifact| encode_digest(artifact.canonical_digest.bytes()))
}

/// Meshing evidence is named by the SHA-256 of its canonical bytes.
fn content_sha256(bytes: &[u8]) -> Option<String> {
    Some(encode_digest(&Sha256::digest(bytes).into()))
}

struct MeshPersistenceCancellation;
impl runmat_meshing_core::MeshingCancellationSignal for MeshPersistenceCancellation {
    fn is_cancelled(&self) -> bool {
        crate::interrupt::is_cancelled()
    }
}

/// How an existing object relates to the one being saved.
#[derive(Debug, PartialEq, Eq)]
enum Reconciled {
    /// The stored bytes are the bytes being saved.
    Current,
    /// The stored object is stale or corrupt and is replaced.
    Stale,
}

/// A stored object larger than this cannot be an encoding of the incoming
/// object; it is replaced without being read.
fn stored_object_read_limit(incoming: &[u8]) -> u64 {
    (incoming.len() as u64).saturating_mul(2).max(1024 * 1024)
}

/// Compare an existing object with the one being saved. `existing` is `None`
/// when the stored object was too large to read. Equal bytes are current.
/// Otherwise the stored bytes are decoded and their canonical digest is
/// recomputed: a different digest, or bytes that do not decode, is a stale or
/// corrupt object. The same digest with different bytes means the encoder did
/// not produce one encoding for one digest, which is a defect and an error.
fn reconcile_existing(
    object: &persistence::MeshObject<'_>,
    existing: Option<&[u8]>,
) -> Result<Reconciled, String> {
    if crate::interrupt::is_cancelled() {
        return Err("meshing persistence cancelled".into());
    }
    let Some(existing) = existing else {
        return Ok(Reconciled::Stale);
    };
    if existing == object.bytes {
        return Ok(Reconciled::Current);
    }
    match (object.identify)(existing) {
        Some(digest) if digest == object.digest => Err(format!(
            "canonical meshing output at {} has canonical digest {} in both the stored and the new object, but their bytes differ (stored sha256 {}, new sha256 {}): the mesh encoder did not produce one encoding for one digest",
            object.path.display(),
            object.digest,
            encode_digest(&Sha256::digest(existing).into()),
            encode_digest(&Sha256::digest(object.bytes).into()),
        )),
        Some(_) | None => Ok(Reconciled::Stale),
    }
}

/// Save one canonical object through the host filesystem of an in-memory result store.
fn persist_canonical(object: &persistence::MeshObject<'_>) -> Result<(), String> {
    let path = object.path;
    // Only an authoritative NotFound permits creating a new immutable artifact.
    let existing_len = match runmat_filesystem::metadata(path) {
        Ok(metadata) => Some(metadata.len()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
        Err(error) => return Err(format!("failed to inspect {}: {error}", path.display())),
    };
    if let Some(existing_len) = existing_len {
        if crate::interrupt::is_cancelled() {
            return Err("meshing persistence cancelled".into());
        }
        // A pinned execution refuses synchronous opens; every provider supports read.
        let existing = if existing_len <= stored_object_read_limit(object.bytes) {
            Some(
                runmat_filesystem::read(path)
                    .map_err(|error| format!("failed to open {}: {error}", path.display()))?,
            )
        } else {
            None
        };
        if reconcile_existing(object, existing.as_deref())? == Reconciled::Current {
            return Ok(());
        }
    }
    if crate::interrupt::is_cancelled() {
        return Err("meshing persistence cancelled".into());
    }
    atomic_write_bytes(&path.to_path_buf(), object.bytes)
}

pub(super) fn encode_digest(bytes: &[u8; 32]) -> String {
    use std::fmt::Write as _;

    let mut encoded = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        write!(&mut encoded, "{byte:02x}").expect("writing to a string cannot fail");
    }
    encoded
}

#[cfg(test)]
#[path = "meshing/persistence_tests.rs"]
mod persistence_tests;
