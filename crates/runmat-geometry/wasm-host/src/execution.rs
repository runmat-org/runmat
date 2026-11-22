//! Exact preparation in the browser sidecar uses the shared production host.
use runmat_analysis_execution::PreparedFeaGeometry;
use runmat_analysis_execution::{materialize_and_mesh_serial, occt_geometry_provider_profile};
use runmat_execution::Digest;
use runmat_execution_artifact::{
    cache::{CacheExport, MemoryObjectStore},
    object::ObjectInventoryLimits,
    LogicalObject, ProgramExecutionRequest,
};
use runmat_meshing_core::{MeshingRequestSettings, PlatformBuildIdentity, StableDigest};
use serde::Deserialize;

const MAX_REQUEST_BYTES: usize = 64 << 20;
// Track link-library edits in Cargo's dependency info as well as Rust edits.
#[cfg(target_os = "emscripten")]
const _: &str = include_str!("browser_callbacks.js");

#[derive(Deserialize)]
#[serde(tag = "operation", rename_all = "snake_case", deny_unknown_fields)]
enum Request {
    Profile,
    MaterializeAndMesh {
        program: Box<ProgramExecutionRequest>,
        objects: Vec<LogicalObject>,
        settings: MeshingRequestSettings,
    },
    MeshImportedSource {
        request: Box<runmat_analysis_execution::ImportedSourceMeshingRequest>,
    },
    /// Materialize one study's geometry and return its display preview with study regions.
    MaterializePreview {
        program: Box<ProgramExecutionRequest>,
        objects: Vec<LogicalObject>,
        display_name: String,
        options: runmat_geometry_io::GeometryImportOptions,
    },
}
struct Cancellation;
impl runmat_meshing_core::MeshingCancellationSignal for Cancellation {
    fn is_cancelled(&self) -> bool {
        #[cfg(target_os = "emscripten")]
        {
            unsafe extern "C" {
                fn runmat_fea_is_cancelled() -> std::ffi::c_int;
            }
            // SAFETY: the linked host callback takes no arguments and returns 0 or 1.
            unsafe { runmat_fea_is_cancelled() != 0 }
        }
        #[cfg(not(target_os = "emscripten"))]
        false
    }
}
/// Runs one exact execution request. While a request meshes, its live work counts go to
/// `progress` (see [`crate::progress`]).
pub fn execute(
    json: &str,
    progress: Option<runmat_analysis_fea::progress::FeaProgressHandler>,
) -> Result<String, runmat_analysis_execution::SerialGeometryMeshingError> {
    if json.len() > MAX_REQUEST_BYTES {
        return Err("Geometry preparation exceeds this host's input allowance.".into());
    }
    let request: Request = serde_json::from_str(json).map_err(|e| e.to_string())?;
    let profile = occt_geometry_provider_profile()
        .ok_or_else(|| "Exact CAD execution is unavailable.".to_owned())?;
    // One measurement per request bounds both the meshing ceilings and the run-data inventory.
    let memory_bytes = request_memory_bytes();
    let inventory = ObjectInventoryLimits::admitted(memory_bytes);
    match request {
        Request::Profile => serde_json::to_string(&profile).map_err(|e| e.to_string().into()),
        Request::MeshImportedSource { request } => {
            let _progress = progress.map(crate::progress::MeshingProgressBridge::install);
            // The surrounding owned-worker JS host validates the original
            // parent delegation before this call and before returning bytes.
            let ceilings = runmat_meshing_core::MeshingExecutionCeilings::for_host(
                memory_bytes,
                &request.settings.limits,
            );
            let platform = browser_platform(profile.kernel_abi);
            let mut store = MemoryObjectStore::new(inventory).map_err(|error| error.to_string())?;
            let context =
                runmat_geometry_io::GeometryImportContext::with_cancellation_probe(|| {
                    runmat_meshing_core::MeshingCancellationSignal::is_cancelled(&Cancellation)
                });
            let result = runmat_analysis_execution::mesh_imported_source_serial(
                *request,
                &mut store,
                &context,
                ceilings,
                platform,
                inventory,
                &Cancellation,
                &mut runmat_meshing_execution::NoopMeshingProgress,
            )?;
            serde_json::to_string(&result).map_err(|error| error.to_string().into())
        }
        Request::MaterializePreview {
            program,
            objects,
            display_name,
            options,
        } => {
            runmat_execution_artifact::object::validate_inventory(&objects, inventory)
                .map_err(|e| e.to_string())?;
            let mut store = MemoryObjectStore::new(inventory).map_err(|e| e.to_string())?;
            for object in objects {
                store.write_verified(&object).map_err(|e| e.to_string())?;
            }
            let context =
                runmat_geometry_io::GeometryImportContext::with_cancellation_probe(|| {
                    runmat_meshing_core::MeshingCancellationSignal::is_cancelled(&Cancellation)
                });
            let preview = runmat_analysis_execution::materialize_preview_serial(
                &program,
                &mut store,
                browser_platform(profile.kernel_abi),
                inventory,
                &display_name,
                options,
                &context,
            )?;
            serde_json::to_string(&preview).map_err(|e| e.to_string().into())
        }
        Request::MaterializeAndMesh {
            program,
            objects,
            settings,
        } => {
            settings.validate().map_err(|e| e.to_string())?;
            let _progress = progress.map(crate::progress::MeshingProgressBridge::install);
            let ceilings = runmat_meshing_core::MeshingExecutionCeilings::for_host(
                memory_bytes,
                &settings.limits,
            );
            // Validate the complete transferred inventory before retaining copies.
            runmat_execution_artifact::object::validate_inventory(&objects, inventory)
                .map_err(|e| e.to_string())?;
            let mut store = MemoryObjectStore::new(inventory).map_err(|e| e.to_string())?;
            for object in objects {
                store.write_verified(&object).map_err(|e| e.to_string())?;
            }
            let platform = browser_platform(profile.kernel_abi);
            let completed = materialize_and_mesh_serial(
                &program,
                &mut store,
                settings,
                ceilings,
                platform,
                inventory,
                &Cancellation,
                &mut runmat_meshing_execution::NoopMeshingProgress,
            )?;
            serde_json::to_string(&PreparedFeaGeometry {
                geometry: completed.geometry,
                mesh: completed.meshing.artifact,
                meshing_evidence: completed.meshing.evidence,
            })
            .map_err(|e| e.to_string().into())
        }
    }
}

/// The memory one request may use: what this module can still grow into, measured when the
/// request starts ([`crate::memory`]). A mesh that needs more stops at this ceiling with a
/// typed meshing resource failure, and run data past it with an inventory capacity error.
/// Browser requests carry no admitted memory budget, so the measured headroom is the ceiling.
fn request_memory_bytes() -> u64 {
    crate::memory::meshing_memory_bytes(crate::memory::HostMemory::measure(), None)
}

fn browser_platform(kernel_abi: String) -> PlatformBuildIdentity {
    PlatformBuildIdentity {
        capability_cohort: "browser-serial-occt".into(),
        target_triple: "wasm32-unknown-emscripten".into(),
        build_digest: StableDigest::from_bytes(
            *Digest::sha256(concat!("runmat-exact-browser:", env!("CARGO_PKG_VERSION"))).bytes(),
        ),
        exact_kernel_abi: Some(kernel_abi),
    }
}
