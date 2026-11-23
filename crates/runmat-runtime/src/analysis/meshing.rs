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
        persistence::publish_supplied_pair(access, pair.files, maximum, &|| selection.check())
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
    let descriptor = pair.descriptor(root);
    for (name, bytes) in &pair.files {
        access.persist_typed(&root.join(name), bytes)?;
    }
    Ok(descriptor)
}

struct EncodedMeshPair {
    files: [(PathBuf, Vec<u8>); 2],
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
        })
    }

    fn descriptor(&self, root: &Path) -> ResolvedStudyMesh {
        ResolvedStudyMesh {
            artifact_path: Some(root.join(&self.files[0].0).display().to_string()),
            evidence_path: Some(root.join(&self.files[1].0).display().to_string()),
            native_locations: Vec::new(),
        }
    }

    fn stage(
        &self,
        root: &Path,
        access: &persistence::MeshPersistence,
        check: &impl Fn() -> std::io::Result<()>,
    ) -> Result<(), super::storage::AnalysisPublicationError> {
        for (name, bytes) in &self.files {
            check()?;
            access.persist_typed(&root.join(name), bytes)?;
        }
        Ok(())
    }
}

struct MeshPersistenceCancellation;
impl runmat_meshing_core::MeshingCancellationSignal for MeshPersistenceCancellation {
    fn is_cancelled(&self) -> bool {
        crate::interrupt::is_cancelled()
    }
}

fn persist_canonical(path: &Path, bytes: &[u8]) -> Result<(), String> {
    // The browser's artifacts belong to the installed provider, not std::fs.
    // Only an authoritative NotFound permits creating a new immutable artifact.
    let existing_len = match runmat_filesystem::metadata(path) {
        Ok(metadata) => Some(metadata.len()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
        Err(error) => return Err(format!("failed to inspect {}: {error}", path.display())),
    };
    if let Some(existing_len) = existing_len {
        // A different length is a collision without reading it. An equal
        // length is read through the provider's own read, which every provider
        // supports; a pinned execution refuses synchronous opens.
        if existing_len != bytes.len() as u64 {
            return Err(format!(
                "canonical meshing output collision at {}",
                path.display()
            ));
        }
        let existing = runmat_filesystem::read(path)
            .map_err(|error| format!("failed to open {}: {error}", path.display()))?;
        return compare_canonical(path, bytes, &mut std::io::Cursor::new(existing));
    }
    atomic_write_bytes(&path.to_path_buf(), bytes)
}

fn compare_canonical(
    path: &Path,
    bytes: &[u8],
    existing: &mut impl std::io::Read,
) -> Result<(), String> {
    let mut offset = 0;
    let mut buffer = [0_u8; 8192];
    while offset < bytes.len() {
        if crate::interrupt::is_cancelled() {
            return Err("meshing persistence cancelled".into());
        }
        let count = buffer.len().min(bytes.len() - offset);
        let read = std::io::Read::read(existing, &mut buffer[..count])
            .map_err(|error| format!("failed to read {}: {error}", path.display()))?;
        if read == 0 || buffer[..read] != bytes[offset..offset + read] {
            break;
        }
        offset += read;
    }
    if offset == bytes.len()
        && std::io::Read::read(existing, &mut buffer[..1])
            .map_err(|error| format!("failed to read {}: {error}", path.display()))?
            == 0
    {
        return Ok(());
    }
    Err(format!(
        "canonical meshing output collision at {}",
        path.display()
    ))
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
