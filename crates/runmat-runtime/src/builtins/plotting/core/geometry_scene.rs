#[cfg(all(feature = "plot-core", target_arch = "wasm32"))]
use std::cell::RefCell;
use std::collections::HashMap;
#[cfg(feature = "plot-core")]
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(feature = "plot-core")]
use std::sync::Arc;
#[cfg(all(feature = "plot-core", not(target_arch = "wasm32")))]
use std::sync::{Mutex, OnceLock};

use super::import_registry::{register_imported_geometry_scene, take_imported_geometry_scene};

#[cfg(all(feature = "plot-core", not(target_arch = "wasm32")))]
type GeometrySceneRegistry = Mutex<HashMap<u32, Arc<runmat_plot::GeometryScene>>>;

#[cfg(feature = "plot-core")]
static NEXT_GEOMETRY_SCENE_HANDLE: AtomicU64 = AtomicU64::new(1);

#[cfg(all(feature = "plot-core", target_arch = "wasm32"))]
thread_local! {
    static GEOMETRY_SCENE_REGISTRY: RefCell<HashMap<u32, Arc<runmat_plot::GeometryScene>>> =
        RefCell::new(HashMap::new());
}

#[cfg(feature = "plot-core")]
pub fn import_geometry_scene_payload(bytes: &[u8]) -> crate::BuiltinResult<Option<u32>> {
    let scene = crate::replay::scene::decode_figure_scene_payload_with_limits(
        bytes,
        geometry_scene_limits(),
    )?;
    let hash = geometry_scene_payload_hash(bytes);
    let scene_id = format!("geometry-scene-payload:{hash:016x}");
    let scene = scene.into_geometry_scene(scene_id, hash).map_err(|err| {
        crate::replay_error_with_source(
            crate::ReplayErrorKind::ImportRejected,
            "invalid geometry scene content",
            std::io::Error::new(std::io::ErrorKind::InvalidData, err),
        )
    })?;
    import_geometry_scene(scene).map(Some)
}

#[cfg(feature = "plot-core")]
pub fn import_geometry_scene(scene: runmat_plot::GeometryScene) -> crate::BuiltinResult<u32> {
    let handle = NEXT_GEOMETRY_SCENE_HANDLE.fetch_add(1, Ordering::Relaxed) as u32;
    insert_geometry_scene(handle, scene)?;
    register_imported_geometry_scene(handle);
    Ok(handle)
}

/// An owned copy of a geometry scene, for a caller that edits it. A renderer that only draws
/// the scene takes [`shared_geometry_scene`] instead, which copies no geometry.
#[cfg(feature = "plot-core")]
pub fn clone_geometry_scene(handle: u32) -> Option<runmat_plot::GeometryScene> {
    get_geometry_scene(handle).map(Arc::unwrap_or_clone)
}

/// The registry's geometry scene, shared. Edits through this module replace the registry's
/// copy (copy-on-write), so a holder keeps the scene it was given.
#[cfg(feature = "plot-core")]
pub fn shared_geometry_scene(handle: u32) -> Option<Arc<runmat_plot::GeometryScene>> {
    get_geometry_scene(handle)
}

#[cfg(feature = "plot-core")]
pub fn replace_geometry_scene(
    handle: u32,
    scene: runmat_plot::GeometryScene,
) -> crate::BuiltinResult<()> {
    // Native renderers share scenes across threads. On wasm32 the WebGPU
    // handles a scene can hold are not Send or Sync, and there is one thread.
    #[cfg_attr(target_arch = "wasm32", allow(clippy::arc_with_non_send_sync))]
    let scene = Arc::new(scene);
    with_geometry_scene_mut(handle, |current| {
        *current = scene;
    })
}

#[cfg(feature = "plot-core")]
pub fn append_geometry_scene_chunks(
    handle: u32,
    chunks: Vec<runmat_plot::GeometrySceneChunk>,
    overlay: Option<runmat_plot::GeometrySceneOverlay>,
) -> crate::BuiltinResult<()> {
    with_geometry_scene_mut(handle, |scene| {
        // A renderer may hold the current scene; it keeps that one and the registry takes a
        // copy (copy-on-write). The next present hands the renderer the new scene.
        let scene = Arc::make_mut(scene);
        if !chunks.is_empty() {
            scene.append_chunks(chunks);
        }
        if let Some(overlay) = overlay {
            let merged = merge_geometry_scene_overlay(scene, overlay);
            scene.set_overlay(merged);
        }
    })
}

#[cfg(feature = "plot-core")]
pub fn close_geometry_scene(handle: u32) -> bool {
    remove_geometry_scene(handle)
}

#[cfg(feature = "plot-core")]
pub fn export_geometry_scene(handle: u32) -> crate::BuiltinResult<Option<Vec<u8>>> {
    let Some(scene) = shared_geometry_scene(handle) else {
        return Ok(None);
    };
    let scene = runmat_plot::event::FigureScene::from_geometry_scene(&scene);
    encode_geometry_figure_scene(&scene).map(Some)
}

/// Encodes a geometry figure scene under the configured scene-export budget (never below the
/// replay default), so a large solver mesh scene is limited by the same budget as every other
/// figure export rather than a fixed constant.
#[cfg(feature = "plot-core")]
pub fn encode_geometry_figure_scene(
    scene: &runmat_plot::event::FigureScene,
) -> crate::BuiltinResult<Vec<u8>> {
    crate::replay::export_figure_scene_payload_with_limits(scene, geometry_scene_limits())
}

/// The floor of a geometry scene payload (64 MiB). A geometry scene is a compiled model the host
/// built (an assembly's instanced prototypes with their levels of detail and edges), larger than
/// a figure: a 2,500-occurrence airliner's packed payload runs past the replay default of 16 MiB.
/// Decoding 64 MiB stays a few hundred MiB of peak memory in a browser worker; figure archives
/// on disk keep the replay default.
#[cfg(feature = "plot-core")]
pub const GEOMETRY_SCENE_PAYLOAD_BYTES: usize = 64 * 1024 * 1024;

/// Why a geometry scene could not be encoded for its consumer.
#[cfg(feature = "plot-core")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GeometrySceneEncodeErrorKind {
    /// The encoded payload is larger than the consumer accepts.
    PayloadTooLarge {
        required: usize,
        maximum: usize,
    },
    Encode,
}

/// Retains the original encoding cause inline, without an additional diagnostic allocation.
#[cfg(feature = "plot-core")]
#[derive(Debug)]
pub struct GeometrySceneEncodeError {
    kind: GeometrySceneEncodeErrorKind,
    cause: Option<crate::RuntimeError>,
}

#[cfg(feature = "plot-core")]
impl GeometrySceneEncodeError {
    pub fn kind(&self) -> GeometrySceneEncodeErrorKind {
        self.kind
    }

    fn encode(cause: crate::RuntimeError) -> Self {
        Self {
            kind: GeometrySceneEncodeErrorKind::Encode,
            cause: Some(cause),
        }
    }

    fn payload_too_large(required: usize, maximum: usize) -> Self {
        Self {
            kind: GeometrySceneEncodeErrorKind::PayloadTooLarge { required, maximum },
            cause: None,
        }
    }
}

#[cfg(feature = "plot-core")]
impl std::fmt::Display for GeometrySceneEncodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.kind {
            GeometrySceneEncodeErrorKind::PayloadTooLarge { required, maximum } => {
                write!(f, "figure scene payload is {required} bytes; its consumer accepts at most {maximum}")
            }
            GeometrySceneEncodeErrorKind::Encode => match &self.cause {
                Some(cause) => std::fmt::Display::fmt(cause, f),
                None => f.write_str("geometry figure scene encoding failed"),
            },
        }
    }
}

#[cfg(feature = "plot-core")]
impl std::error::Error for GeometrySceneEncodeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        self.cause
            .as_ref()
            .map(|cause| cause as &(dyn std::error::Error + 'static))
    }
}

/// Encodes a geometry figure scene for a consumer that accepts at most `maximum_bytes` (a
/// viewer's file limit, for example). A larger payload is refused with both sizes, so the
/// caller can draw a lighter scene sized to fit.
#[cfg(feature = "plot-core")]
pub fn encode_geometry_figure_scene_within(
    scene: &runmat_plot::event::FigureScene,
    maximum_bytes: usize,
) -> Result<Vec<u8>, GeometrySceneEncodeError> {
    let limits = crate::replay::limits::ReplayLimits {
        max_scene_payload_bytes: usize::MAX,
        ..geometry_scene_limits()
    };
    let bytes = crate::replay::export_figure_scene_payload_with_limits(scene, limits)
        .map_err(GeometrySceneEncodeError::encode)?;
    if bytes.len() > maximum_bytes {
        return Err(GeometrySceneEncodeError::payload_too_large(
            bytes.len(),
            maximum_bytes,
        ));
    }
    Ok(bytes)
}

/// Geometry scene payload limits: the configured scene budget, never below
/// [`GEOMETRY_SCENE_PAYLOAD_BYTES`].
#[cfg(feature = "plot-core")]
fn geometry_scene_limits() -> crate::replay::limits::ReplayLimits {
    let defaults = crate::replay::limits::ReplayLimits::default();
    crate::replay::limits::ReplayLimits {
        max_scene_payload_bytes: GEOMETRY_SCENE_PAYLOAD_BYTES
            .max(defaults.max_scene_payload_bytes)
            .max(super::perf::scene_export_budget_bytes()),
        ..defaults
    }
}

#[cfg(feature = "plot-core")]
pub fn present_geometry_scene_on_surface(surface_id: u32, handle: u32) -> crate::BuiltinResult<()> {
    let Some(scene) = shared_geometry_scene(handle) else {
        return Err(crate::build_runtime_error(format!(
            "geometry scene handle {handle} does not exist"
        ))
        .with_builtin("plot")
        .build());
    };
    super::web::present_geometry_scene_on_surface(surface_id, handle, scene)?;
    if take_imported_geometry_scene(handle) {
        log::info!("runmat-plot: imported geometry scene bound surface_id={surface_id} handle={handle} camera_reset=false");
    }
    Ok(())
}

#[cfg(all(feature = "plot-core", not(target_arch = "wasm32")))]
fn geometry_scene_registry() -> &'static GeometrySceneRegistry {
    static REGISTRY: OnceLock<GeometrySceneRegistry> = OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(HashMap::new()))
}

#[cfg(all(feature = "plot-core", not(target_arch = "wasm32")))]
fn insert_geometry_scene(
    handle: u32,
    scene: runmat_plot::GeometryScene,
) -> crate::BuiltinResult<()> {
    let mut guard = geometry_scene_registry().lock().map_err(|_| {
        crate::build_runtime_error("geometry scene registry lock poisoned")
            .with_builtin("plot")
            .build()
    })?;
    guard.insert(handle, Arc::new(scene));
    Ok(())
}

#[cfg(all(feature = "plot-core", target_arch = "wasm32"))]
fn insert_geometry_scene(
    handle: u32,
    scene: runmat_plot::GeometryScene,
) -> crate::BuiltinResult<()> {
    // The registry holds the same shared scene type as native builds; on wasm32
    // its WebGPU handles are not Send or Sync, and there is one thread.
    #[allow(clippy::arc_with_non_send_sync)]
    let scene = Arc::new(scene);
    GEOMETRY_SCENE_REGISTRY.with(|registry| {
        registry.borrow_mut().insert(handle, scene);
    });
    Ok(())
}

#[cfg(all(feature = "plot-core", not(target_arch = "wasm32")))]
fn get_geometry_scene(handle: u32) -> Option<Arc<runmat_plot::GeometryScene>> {
    geometry_scene_registry().lock().ok()?.get(&handle).cloned()
}

#[cfg(all(feature = "plot-core", target_arch = "wasm32"))]
fn get_geometry_scene(handle: u32) -> Option<Arc<runmat_plot::GeometryScene>> {
    GEOMETRY_SCENE_REGISTRY.with(|registry| registry.borrow().get(&handle).cloned())
}

#[cfg(all(feature = "plot-core", not(target_arch = "wasm32")))]
fn with_geometry_scene_mut(
    handle: u32,
    update: impl FnOnce(&mut Arc<runmat_plot::GeometryScene>),
) -> crate::BuiltinResult<()> {
    let mut guard = geometry_scene_registry().lock().map_err(|_| {
        crate::build_runtime_error("geometry scene registry lock poisoned")
            .with_builtin("plot")
            .build()
    })?;
    let scene = guard.get_mut(&handle).ok_or_else(|| {
        crate::build_runtime_error(format!("geometry scene handle {handle} does not exist"))
            .with_builtin("plot")
            .build()
    })?;
    update(scene);
    Ok(())
}

#[cfg(all(feature = "plot-core", target_arch = "wasm32"))]
fn with_geometry_scene_mut(
    handle: u32,
    update: impl FnOnce(&mut Arc<runmat_plot::GeometryScene>),
) -> crate::BuiltinResult<()> {
    GEOMETRY_SCENE_REGISTRY.with(|registry| {
        let mut registry = registry.borrow_mut();
        let scene = registry.get_mut(&handle).ok_or_else(|| {
            crate::build_runtime_error(format!("geometry scene handle {handle} does not exist"))
                .with_builtin("plot")
                .build()
        })?;
        update(scene);
        Ok(())
    })
}

#[cfg(all(feature = "plot-core", not(target_arch = "wasm32")))]
fn remove_geometry_scene(handle: u32) -> bool {
    geometry_scene_registry()
        .lock()
        .ok()
        .and_then(|mut guard| guard.remove(&handle))
        .is_some()
}

#[cfg(all(feature = "plot-core", target_arch = "wasm32"))]
fn remove_geometry_scene(handle: u32) -> bool {
    GEOMETRY_SCENE_REGISTRY.with(|registry| registry.borrow_mut().remove(&handle).is_some())
}

#[cfg(feature = "plot-core")]
fn geometry_scene_payload_hash(bytes: &[u8]) -> u64 {
    const FNV_OFFSET_BASIS: u64 = 0xcbf29ce484222325;
    const FNV_PRIME: u64 = 0x100000001b3;
    let mut hash = FNV_OFFSET_BASIS;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

#[cfg(feature = "plot-core")]
fn merge_geometry_scene_overlay(
    scene: &runmat_plot::GeometryScene,
    incoming: runmat_plot::GeometrySceneOverlay,
) -> runmat_plot::GeometrySceneOverlay {
    let Some(mut current) = scene.overlay.clone() else {
        let mut overlay = incoming;
        overlay.vertex_count = scene.vertex_count();
        overlay.triangle_count = scene.triangle_count();
        return overlay;
    };

    current.status = incoming.status;
    current.quality_label = incoming.quality_label.or(current.quality_label);
    current.format = incoming.format.or(current.format);
    current.source_label = incoming.source_label.or(current.source_label);
    current.allow_create_fea_study =
        current.allow_create_fea_study || incoming.allow_create_fea_study;
    current.byte_count = incoming.byte_count.or(current.byte_count);
    current.mesh_count = current.mesh_count.max(incoming.mesh_count);
    current.vertex_count = scene.vertex_count();
    current.triangle_count = scene.triangle_count();
    current.progress_percent = incoming.progress_percent;
    current.scalar_legend = incoming.scalar_legend.or(current.scalar_legend);

    if current.assembly_nodes.is_empty() {
        current.assembly_nodes = incoming.assembly_nodes;
    }

    merge_region_summaries(&mut current.regions, incoming.regions);
    current.region_count = current.regions.len();
    current.mapped_region_count = current.region_count;
    merge_warnings(&mut current.warnings, incoming.warnings);
    current
}

#[cfg(feature = "plot-core")]
fn merge_region_summaries(
    current: &mut Vec<runmat_plot::GeometrySceneRegionSummary>,
    incoming: Vec<runmat_plot::GeometrySceneRegionSummary>,
) {
    let mut positions = HashMap::<String, usize>::with_capacity(current.len() + incoming.len());
    for (index, region) in current.iter().enumerate() {
        positions.insert(region.region_id.clone(), index);
    }
    for region in incoming {
        if let Some(index) = positions.get(&region.region_id).copied() {
            current[index].triangle_count = current[index]
                .triangle_count
                .saturating_add(region.triangle_count);
        } else {
            positions.insert(region.region_id.clone(), current.len());
            current.push(region);
        }
    }
}

#[cfg(feature = "plot-core")]
fn merge_warnings(current: &mut Vec<String>, incoming: Vec<String>) {
    for warning in incoming {
        if !current.iter().any(|item| item == &warning) {
            current.push(warning);
        }
    }
}

#[cfg(all(test, feature = "plot-core"))]
mod limit_tests {
    use super::{GeometrySceneEncodeError, GeometrySceneEncodeErrorKind};
    use std::error::Error;

    #[test]
    fn scene_encoding_failures_retain_typed_causes_and_exact_payload_limits() {
        let cause = crate::build_runtime_error("encoding failed")
            .with_identifier("RunMat:Replay:Encoding")
            .build();
        let error = GeometrySceneEncodeError::encode(cause);
        assert_eq!(error.kind(), GeometrySceneEncodeErrorKind::Encode);
        assert_eq!(error.to_string(), "encoding failed");
        let original = error
            .source()
            .unwrap()
            .downcast_ref::<crate::RuntimeError>()
            .unwrap();
        assert_eq!(original.identifier(), Some("RunMat:Replay:Encoding"));

        let error = GeometrySceneEncodeError::payload_too_large(129, 128);
        assert_eq!(
            error.kind(),
            GeometrySceneEncodeErrorKind::PayloadTooLarge {
                required: 129,
                maximum: 128
            }
        );
        assert!(error.source().is_none());
        assert_eq!(
            error.to_string(),
            "figure scene payload is 129 bytes; its consumer accepts at most 128"
        );
    }
    #[test]
    fn geometry_scenes_import_past_the_replay_default() {
        let limits = super::geometry_scene_limits();
        assert!(limits.max_scene_payload_bytes >= super::GEOMETRY_SCENE_PAYLOAD_BYTES);
        assert!(
            limits.max_scene_payload_bytes
                > crate::replay::limits::ReplayLimits::default().max_scene_payload_bytes
        );
    }
}
