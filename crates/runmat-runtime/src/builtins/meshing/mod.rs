use std::path::{Path, PathBuf};

use runmat_macros::runtime_builtin;
#[cfg(test)]
use runmat_meshing_core::ElementOrder;
use runmat_meshing_core::{CanonicalMeshingContract, MeshingEvidence, SolverMeshArtifact};
#[cfg(test)]
use runmat_value::IntegerStorage;
use runmat_value::Value;

use crate::{build_runtime_error, BuiltinResult};

mod inspection;
mod object;
mod options;
#[cfg(test)]
use inspection::quality_value;
pub(crate) use object::execution_output_from_value;
use object::{evidence_object, mesh_object, payload_from_value, MeshPayload};
pub use object::{EVIDENCE_CLASS, MESH_CLASS};
#[cfg(feature = "plot-core")]
use options::parse_display_options;
use options::{parse_force_option, parse_settings, text};

const GENERATE_NAME: &str = "meshing.generate";
const LOAD_NAME: &str = "meshing.load";
const SAVE_NAME: &str = "meshing.save";
const NODES_NAME: &str = "meshing.nodes";
const ELEMENTS_NAME: &str = "meshing.elements";
const BOUNDARY_FACES_NAME: &str = "meshing.boundaryFaces";
const REGIONS_NAME: &str = "meshing.regions";
const QUALITY_NAME: &str = "meshing.quality";
const EVIDENCE_NAME: &str = "meshing.evidence";
const MESH_METHOD_NAME: &str = "__runmat_meshing_mesh";

fn meshing_runtime_error(failure: crate::meshing::MeshingExecutionError) -> crate::RuntimeError {
    use crate::meshing::MeshingExecutionError;
    match failure {
        MeshingExecutionError::Admission(denied) => build_runtime_error(denied.to_string())
            .with_builtin(GENERATE_NAME)
            .with_identifier(denied.error_code())
            .build(),
        MeshingExecutionError::Provider(source) => {
            let accounting_cause = match &source {
                crate::meshing::MeshingExecutionProviderError::Failure(failure)
                    if failure.category
                        == runmat_meshing_core::MeshingFailureCategory::NumericalAccounting =>
                {
                    failure.accounting_error
                }
                _ => None,
            };
            let identifier = accounting_cause.map_or("RunMat:meshing:InvalidInput", |cause| {
                crate::analysis::fea_run_admission::FeaRunDenied::Accounting(cause).error_code()
            });
            build_runtime_error(format!("{GENERATE_NAME}: {source}"))
                .with_builtin(GENERATE_NAME)
                .with_identifier(identifier)
                .with_source(source)
                .build()
        }
        MeshingExecutionError::WithLeaseFailure { primary, lease } => {
            crate::runtime_error::complete_with_cleanup::<()>(
                Err(meshing_runtime_error(*primary)),
                Err(meshing_runtime_error(MeshingExecutionError::Admission(
                    lease,
                ))),
            )
            .expect_err("an original mesh failure remains an error")
        }
    }
}

#[runtime_builtin(
    name = "meshing.generate",
    binding_variant = "default",
    builtin_path = "crate::builtins::meshing"
)]
pub async fn generate_builtin(args: crate::call::BuiltinArguments) -> BuiltinResult<Value> {
    let args: Vec<Value> = args.into_iter().collect();
    let (asset_value, options) = args
        .split_first()
        .ok_or_else(|| error(GENERATE_NAME, "expected a geometry.Asset"))?;
    let asset = crate::builtins::geometry::geometry_asset_from_value_with_error(
        asset_value,
        GENERATE_NAME,
        &runmat_builtins::MESHING_ERROR_INVALID,
    )?;
    let settings = parse_settings(options)?;
    let request = crate::meshing::MeshingExecutionRequest {
        source_path: PathBuf::from(&asset.source.path),
        source_units: match &asset.source.unit_evidence {
            runmat_geometry_core::physical::LengthUnitEvidence::ExplicitFallback {
                declaration,
                ..
            } => Some(declaration.unit),
            _ => None,
        },
        expected_source_sha256: crate::meshing::parse_source_sha256(&asset.source.sha256)
            .map_err(|message| error(GENERATE_NAME, message))?,
        settings,
        contact_definitions: Vec::new(),
    };
    let output = crate::analysis::fea_run_admission::async_host::run(
        crate::analysis::fea_run_admission::FeaRunKind::Meshing,
        runmat_execution::Digest::from_bytes(request.expected_source_sha256),
        async {
            crate::meshing::execute_meshing_async(&request)
                .await
                .map_err(meshing_runtime_error)
        },
        |failure| {
            let code = match &failure {
                crate::analysis::fea_run_admission::FeaRunExecutionError::Cancelled => {
                    "RM.FEA.Cancelled"
                }
                crate::analysis::fea_run_admission::FeaRunExecutionError::Denied(denied) => {
                    denied.error_code()
                }
            };
            build_runtime_error(failure.to_string())
                .with_builtin(GENERATE_NAME)
                .with_identifier(code)
                .build()
        },
        |result, lease_error| crate::runtime_error::complete_with_cleanup(result, Err(lease_error)),
    )
    .await?;
    output
        .evidence
        .validate(&output.artifact)
        .map_err(|cause| error(GENERATE_NAME, cause.to_string()))?;
    mesh_object(MeshPayload::from(output))
}

#[runtime_builtin(
    name = "meshing.load",
    binding_variant = "default",
    builtin_path = "crate::builtins::meshing"
)]
pub async fn load_binding(args: crate::call::BuiltinArguments) -> BuiltinResult<Value> {
    let args: Vec<Value> = args.into_iter().collect();
    let [mesh_path, evidence_path] = args.as_slice() else {
        return Err(error(
            LOAD_NAME,
            format!(
                "expected a mesh path and an evidence path, got {} arguments",
                args.len()
            ),
        ));
    };
    load_builtin(text(LOAD_NAME, mesh_path)?, text(LOAD_NAME, evidence_path)?).await
}

/// Load a canonical mesh/evidence pair written by `meshing.save` or `runmat mesh`.
/// Shared by the binding and FEA unit tests.
pub async fn load_builtin(mesh_path: String, evidence_path: String) -> BuiltinResult<Value> {
    // Both halves use the same admitted provider and working directory,
    // even when the first read has to yield to the browser filesystem broker.
    let (selection, paths) = crate::analysis::meshing::MeshFilesystemAuthority::capture(&[
        Path::new(&mesh_path),
        Path::new(&evidence_path),
    ])
    .map_err(|cause| {
        error(
            LOAD_NAME,
            format!("failed to select mesh and evidence: {cause}"),
        )
    })?;
    let read = async |path: &Path, name: &str, maximum| {
        selection
            .read(path, maximum)
            .await
            .map_err(|cause| error(LOAD_NAME, format!("failed to read {name}: {cause}")))
    };
    let [mesh, evidence] = paths.as_slice() else {
        unreachable!("exactly the two input paths were captured");
    };
    let mesh_bytes = read(
        mesh,
        &mesh_path,
        SolverMeshArtifact::LIMITS.maximum_encoded_bytes as u64,
    )
    .await?;
    let evidence_bytes = read(
        evidence,
        &evidence_path,
        MeshingEvidence::LIMITS.maximum_encoded_bytes as u64,
    )
    .await?;
    let artifact = SolverMeshArtifact::canonical_decode_with_cancellation(&mesh_bytes, &selection)
        .map_err(|cause| error(LOAD_NAME, cause.to_string()))?;
    let evidence = MeshingEvidence::canonical_decode(&evidence_bytes)
        .map_err(|cause| error(LOAD_NAME, cause.to_string()))?;
    evidence
        .validate_publication_closure(
            &artifact.geometry,
            &artifact.resolved_request,
            artifact.canonical_digest,
            mesh_bytes.len() as u64,
        )
        .map_err(|cause| error(LOAD_NAME, cause.to_string()))?;
    if evidence.resources.generated_nodes != artifact.topology.nodes.len() as u64
        || evidence.resources.generated_elements != artifact.generated_element_count()
    {
        return Err(error(
            LOAD_NAME,
            "meshing evidence does not match the mesh entity counts",
        ));
    }
    selection
        .check()
        .map_err(|cause| error(LOAD_NAME, cause.to_string()))?;
    mesh_object(MeshPayload { artifact, evidence })
}

#[runtime_builtin(
    name = "meshing.save",
    binding_variant = "default",
    builtin_path = "crate::builtins::meshing"
)]
pub async fn save_builtin(args: crate::call::BuiltinArguments) -> BuiltinResult<bool> {
    let args: Vec<Value> = args.into_iter().collect();
    let [mesh, mesh_path, evidence_path, options @ ..] = args.as_slice() else {
        return Err(error(
            SAVE_NAME,
            "expected mesh, mesh path, evidence path, and optional Name, Value options",
        ));
    };
    let mesh_path = text(SAVE_NAME, mesh_path)?;
    let evidence_path = text(SAVE_NAME, evidence_path)?;
    if mesh_path == evidence_path {
        return Err(error(SAVE_NAME, "mesh and evidence paths must be distinct"));
    }
    let force = parse_force_option(options)?;
    let payload = payload_from_value(SAVE_NAME, mesh)?;
    let mesh_bytes = payload
        .artifact
        .canonical_encode()
        .map_err(|cause| error(SAVE_NAME, cause.to_string()))?;
    let evidence_bytes = payload
        .evidence
        .canonical_encode()
        .map_err(|cause| error(SAVE_NAME, cause.to_string()))?;
    crate::meshing::write_canonical_artifacts(
        &[
            (std::path::Path::new(&mesh_path), &mesh_bytes),
            (std::path::Path::new(&evidence_path), &evidence_bytes),
        ],
        force,
    )
    .map_err(|cause| error(SAVE_NAME, cause))?;
    Ok(true)
}

fn single_mesh(builtin: &'static str, args: Vec<Value>) -> BuiltinResult<Value> {
    let mut args = args.into_iter();
    match (args.next(), args.next()) {
        (Some(mesh), None) => Ok(mesh),
        _ => Err(error(builtin, "expected exactly one meshing.Mesh")),
    }
}

#[runtime_builtin(
    name = "meshing.nodes",
    binding_variant = "default",
    builtin_path = "crate::builtins::meshing"
)]
pub async fn nodes_builtin(args: crate::call::BuiltinArguments) -> BuiltinResult<Value> {
    let args: Vec<Value> = args.into_iter().collect();
    let mesh = single_mesh(NODES_NAME, args)?;
    inspection::nodes(mesh)
}

#[runtime_builtin(
    name = "meshing.elements",
    binding_variant = "default",
    builtin_path = "crate::builtins::meshing"
)]
pub async fn elements_builtin(args: crate::call::BuiltinArguments) -> BuiltinResult<Value> {
    let args: Vec<Value> = args.into_iter().collect();
    let mesh = single_mesh(ELEMENTS_NAME, args)?;
    inspection::elements(mesh)
}

#[runtime_builtin(
    name = "meshing.boundaryFaces",
    binding_variant = "default",
    builtin_path = "crate::builtins::meshing"
)]
pub async fn boundary_faces_builtin(args: crate::call::BuiltinArguments) -> BuiltinResult<Value> {
    let args: Vec<Value> = args.into_iter().collect();
    let mesh = single_mesh(BOUNDARY_FACES_NAME, args)?;
    inspection::boundary_faces(mesh)
}

#[runtime_builtin(
    name = "meshing.regions",
    binding_variant = "default",
    builtin_path = "crate::builtins::meshing"
)]
pub async fn regions_builtin(args: crate::call::BuiltinArguments) -> BuiltinResult<Value> {
    let args: Vec<Value> = args.into_iter().collect();
    let mesh = single_mesh(REGIONS_NAME, args)?;
    inspection::regions(mesh)
}

#[runtime_builtin(
    name = "meshing.quality",
    binding_variant = "default",
    builtin_path = "crate::builtins::meshing"
)]
pub async fn quality_builtin(args: crate::call::BuiltinArguments) -> BuiltinResult<Value> {
    let args: Vec<Value> = args.into_iter().collect();
    let mesh = single_mesh(QUALITY_NAME, args)?;
    inspection::quality(mesh)
}

#[runtime_builtin(
    name = "meshing.evidence",
    binding_variant = "default",
    builtin_path = "crate::builtins::meshing"
)]
pub async fn evidence_builtin(args: crate::call::BuiltinArguments) -> BuiltinResult<Value> {
    let args: Vec<Value> = args.into_iter().collect();
    let mesh = single_mesh(EVIDENCE_NAME, args)?;
    evidence_object(payload_from_value(EVIDENCE_NAME, &mesh)?.evidence)
}

#[runtime_builtin(
    name = "__runmat_meshing_mesh",
    binding_variant = "default",
    builtin_path = "crate::builtins::meshing"
)]
pub async fn mesh_method_builtin(args: crate::call::BuiltinArguments) -> BuiltinResult<Value> {
    let args: Vec<Value> = args.into_iter().collect();
    #[cfg(feature = "plot-core")]
    {
        let (mesh, options) = args
            .split_first()
            .ok_or_else(|| error("mesh", "expected a meshing.Mesh"))?;
        let payload = payload_from_value("mesh", mesh)?;
        let display = parse_display_options(options)?;
        let figure = crate::meshing::solver_mesh_figure(&payload.artifact, "Solver mesh", display)
            .map_err(|message| error("mesh", message))?;
        let handle = crate::builtins::plotting::import_runtime_figure(figure);
        Ok(Value::Num(f64::from(handle)))
    }
    #[cfg(not(feature = "plot-core"))]
    {
        let _ = args;
        Err(error(
            "mesh",
            "mesh display requires the plot-core runtime feature",
        ))
    }
}

fn error(builtin: &'static str, message: impl Into<String>) -> crate::RuntimeError {
    build_runtime_error(format!("{builtin}: {}", message.into()))
        .with_builtin(builtin)
        .with_identifier("RunMat:meshing:InvalidInput")
        .build()
}

#[cfg(test)]
mod tests;
