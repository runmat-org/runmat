//! Local-worker adapter for meshing-owned subtask identities and accepted payloads.
use crate::meshing_blob_cache::{BoundedMeshingBlobCache, CacheError, MAXIMUM_ENTRY_BYTES};
use runmat_geometry_core::GeometryEvaluationControl;
use runmat_meshing_core::{MeshingStageKind, StableDigest};
use runmat_meshing_execution::{
    MeshingSubtaskCacheEntry, MeshingSubtaskCacheError, MeshingSubtaskCacheStore,
};
use std::{path::PathBuf, sync::Arc};

#[derive(Debug)]
struct NativeMeshingSubtaskCache {
    backend: BoundedMeshingBlobCache,
    implementation: StableDigest,
    volume_implementation: Option<StableDigest>,
    refresh: bool,
}

/// Set to `1` in a worker's environment when its subtask cache root lies inside its session's
/// own store, which the session removes when it ends.
pub(crate) const NATIVE_MESHING_SUBTASK_CACHE_SESSION_SCOPED_ENV: &str =
    "RUNMAT_EXECUTION_MESHING_SUBTASK_CACHE_SESSION_SCOPED";

fn cache_mode() -> String {
    std::env::var("RUNMAT_MESHING_CACHE_MODE").unwrap_or_else(|_| "reuse".into())
}

/// `RUNMAT_MESHING_CACHE_MODE=off` turns off reuse across runs. The stages of one run still
/// share their prepared sizing and unchanged face meshes through a cache inside the session's
/// store: a surface round after curve splits then meshes again only the faces whose boundary
/// changed, and each stage restores the sizing the first stage derived.
pub(crate) fn session_scoped_only() -> bool {
    cache_mode() == "off"
}

/// Environment entries that hand a worker its subtask cache root.
pub(crate) fn worker_environment(
    root: &std::path::Path,
    session_store_root: &std::path::Path,
) -> [(String, String); 2] {
    [
        (
            crate::process_provider::NATIVE_MESHING_SUBTASK_CACHE_ROOT_ENV.into(),
            root.to_string_lossy().into_owned(),
        ),
        (
            NATIVE_MESHING_SUBTASK_CACHE_SESSION_SCOPED_ENV.into(),
            if root.starts_with(session_store_root) {
                "1"
            } else {
                "0"
            }
            .into(),
        ),
    ]
}

pub(crate) fn native_subtask_cache() -> Option<Arc<dyn MeshingSubtaskCacheStore>> {
    let mode = cache_mode();
    let session_scoped = std::env::var_os(NATIVE_MESHING_SUBTASK_CACHE_SESSION_SCOPED_ENV)
        .is_some_and(|value| value == "1");
    // Mode `off` never reads entries another run wrote: only a cache its own session owns.
    if mode == "off" && !session_scoped {
        return None;
    }
    if mode != "reuse" && mode != "refresh" && mode != "off" {
        return None;
    }
    // The execution host grants this directory explicitly. Direct/remote callers
    // without that capability compute normally and do not write a user-global cache.
    let root = PathBuf::from(std::env::var_os(
        crate::process_provider::NATIVE_MESHING_SUBTASK_CACHE_ROOT_ENV,
    )?);
    if !root.is_absolute() {
        return None;
    }
    let implementation =
        crate::meshing_cache_identity::implementation(MeshingStageKind::SurfaceMesh)?;
    Some(Arc::new(NativeMeshingSubtaskCache {
        backend: BoundedMeshingBlobCache::new(root.join("cache.sqlite")),
        implementation: StableDigest::from_bytes(*implementation.bytes()),
        volume_implementation: crate::meshing_cache_identity::implementation(
            MeshingStageKind::Tetrahedralization,
        )
        .map(|identity| StableDigest::from_bytes(*identity.bytes())),
        refresh: mode == "refresh",
    }))
}

impl MeshingSubtaskCacheStore for NativeMeshingSubtaskCache {
    fn volume_implementation_identity(&self) -> Option<StableDigest> {
        self.volume_implementation
    }
    fn implementation_identity(&self) -> StableDigest {
        self.implementation
    }
    fn maximum_entry_bytes(&self) -> u64 {
        MAXIMUM_ENTRY_BYTES
    }
    fn admit(
        &self,
        control: &dyn GeometryEvaluationControl,
    ) -> Result<bool, MeshingSubtaskCacheError> {
        self.backend.admit(control).map_err(map_error)
    }
    fn read<'a>(
        &self,
        key: StableDigest,
        control: &'a dyn GeometryEvaluationControl,
    ) -> Result<Option<MeshingSubtaskCacheEntry<'a>>, MeshingSubtaskCacheError> {
        if self.refresh {
            return Ok(None);
        }
        self.backend
            .read(key.bytes(), control)
            .map(|entry| {
                entry.map(|entry| MeshingSubtaskCacheEntry {
                    bytes: entry.bytes,
                    storage: entry.storage,
                    materialization_resident_bytes: entry.materialization_resident_bytes,
                })
            })
            .map_err(map_error)
    }
    fn write(
        &self,
        key: StableDigest,
        bytes: &[u8],
        workspace: u64,
        control: &dyn GeometryEvaluationControl,
    ) -> Result<bool, MeshingSubtaskCacheError> {
        self.backend
            .write(key.bytes(), bytes, workspace, control)
            .map_err(map_error)
    }
}

fn map_error(error: CacheError) -> MeshingSubtaskCacheError {
    match error {
        CacheError::Control(error) => MeshingSubtaskCacheError::Control(error),
        CacheError::Storage(reason) => MeshingSubtaskCacheError::Storage(reason),
    }
}
