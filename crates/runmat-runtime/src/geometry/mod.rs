use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};

use self::capture::DEFAULT_SVG_CAPTURE_ADAPTER;
#[cfg(feature = "plot-core")]
use runmat_geometry_core::{AssemblyNode, DiagnosticSeverity};
use runmat_geometry_core::{
    EntityIdRange, EntityKind, EntityRef, GeometryAsset, GeometrySource, MeshKind, Region,
    SourceGeometry, SourceGeometryKind, TessellationProfile,
};
use runmat_geometry_io::{
    import::GeometryImportError, import_geometry_with_context, GeometryFormat,
    GeometryImportContext, GeometryImportOptions,
};
use runmat_geometry_ops::{compute_stats, find_region, GeometryStats, QueryError};
use serde::{Deserialize, Serialize};
use serde_json::Value as JsonValue;

use crate::operations::{
    operation_error, OperationContext, OperationEnvelope, OperationErrorEnvelope,
    OperationErrorSeverity, OperationErrorSpec, OperationErrorType,
};
use crate::{build_runtime_error, BuiltinResult};

const GEOMETRY_INSPECT_OPERATION: &str = "geometry.inspect";
const GEOMETRY_INSPECT_OP_VERSION: &str = "geometry.inspect/v1";
const GEOMETRY_LOAD_OPERATION: &str = "geometry.load";
const GEOMETRY_LOAD_OP_VERSION: &str = "geometry.load/v1";
const GEOMETRY_COMPUTE_STATS_OPERATION: &str = "geometry.compute_stats";
const GEOMETRY_COMPUTE_STATS_OP_VERSION: &str = "geometry.compute_stats/v1";
const GEOMETRY_LIST_REGIONS_OPERATION: &str = "geometry.list_regions";
const GEOMETRY_LIST_REGIONS_OP_VERSION: &str = "geometry.list_regions/v1";
const GEOMETRY_QUERY_ENTITIES_OPERATION: &str = "geometry.query_entities";
const GEOMETRY_QUERY_ENTITIES_OP_VERSION: &str = "geometry.query_entities/v1";
const GEOMETRY_CAPTURE_VIEW_OPERATION: &str = "geometry.capture_view";
const GEOMETRY_CAPTURE_VIEW_OP_VERSION: &str = "geometry.capture_view/v1";
const DEFAULT_QUERY_LIMIT: usize = 2048;
const DEFAULT_MAPPING_RANGE_PREVIEW_LIMIT: usize = 8;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GeometryInspectResult {
    pub format: String,
    pub byte_count: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GeometryRegionsResult {
    pub regions: Vec<Region>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GeometryEntityQuery {
    pub region_id: Option<String>,
    pub mesh_id: Option<String>,
    pub entity_kind: EntityKind,
    pub limit: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GeometryEntityQueryResult {
    pub entities: Vec<EntityRef>,
    pub truncated: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GeometryBoundsSummary {
    pub min: [f64; 3],
    pub max: [f64; 3],
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GeometryMeshSummary {
    pub mesh_id: String,
    pub kind: MeshKind,
    pub vertex_count: u64,
    pub element_count: u64,
    pub surface_vertex_count: Option<u64>,
    pub surface_triangle_count: Option<u64>,
    pub bounds: Option<GeometryBoundsSummary>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GeometryRegionMappingSummaryEntry {
    pub region_id: String,
    pub mesh_id: String,
    pub entity_kind: EntityKind,
    pub range_count: usize,
    pub entity_count: u64,
    pub range_preview: Vec<EntityIdRange>,
    pub truncated: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GeometryRegionMappingSummary {
    pub mapping_count: usize,
    pub mapped_region_count: usize,
    pub total_entity_count: u64,
    pub range_preview_limit: usize,
    pub entries: Vec<GeometryRegionMappingSummaryEntry>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GeometryCadRegionStatus {
    NotCad,
    MetadataOnly,
    GenericFaceTopology,
    SemanticRegions,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GeometryCadSummary {
    pub backend: Option<String>,
    pub source_format: Option<String>,
    pub face_region_count: usize,
    pub mapped_face_region_count: usize,
    pub semantic_region_count: usize,
    pub mapped_semantic_region_count: usize,
    pub region_status: GeometryCadRegionStatus,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GeometryAssetSummary {
    pub geometry_id: String,
    pub revision: u32,
    pub source: GeometrySource,
    pub source_geometry: SourceGeometry,
    pub tessellation_profile: TessellationProfile,
    pub coordinate_units: Option<
        runmat_geometry_core::physical::CoordinateUnits<
            runmat_geometry_core::physical::PreviewCoordinates,
        >,
    >,
    pub meshes: Vec<GeometryMeshSummary>,
    pub mapping_summary: GeometryRegionMappingSummary,
    pub cad: GeometryCadSummary,
}

#[derive(Debug, Clone, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct GeometryPreviewBudgetPayload {
    pub max_bytes: Option<u64>,
    pub max_triangles: Option<u64>,
    pub max_vertices: Option<u64>,
    pub timeout_ms: Option<u64>,
    pub budget_policy: Option<GeometryPreviewBudgetPolicyPayload>,
    pub tessellation_profile: Option<GeometryPreviewTessellationProfilePayload>,
    pub xray: Option<bool>,
    pub allow_create_fea_study: Option<bool>,
}

#[derive(Debug, Clone, Copy, Deserialize, Default, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum GeometryPreviewBudgetPolicyPayload {
    #[default]
    Truncate,
    Strict,
}

#[derive(Debug, Clone, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct GeometryPreviewTessellationProfilePayload {
    pub profile_id: Option<String>,
    pub chord_tolerance: Option<f64>,
    pub angle_tolerance_deg: Option<f64>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct GeometryStatsPayload {
    pub mesh_count: usize,
    pub total_vertices: u64,
    pub total_elements: u64,
    pub region_count: usize,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct GeometryInspectPayload {
    pub path: String,
    pub format: String,
    pub byte_count: u64,
    pub supported: bool,
    pub stats: Option<GeometryStatsPayload>,
    pub geometry_summary: Option<JsonValue>,
    pub regions: Vec<JsonValue>,
    pub diagnostics: Vec<JsonValue>,
    pub degraded_reason: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct GeometryPreviewPayload {
    #[serde(flatten)]
    pub inspect: GeometryInspectPayload,
    pub scene_kind: String,
    pub figure_handle: Option<u32>,
    pub geometry_scene_handle: Option<u32>,
    pub truncated: bool,
    pub preview_message: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GeometryCaptureViewSpec {
    pub format: String,
    pub width: u32,
    pub height: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GeometryCaptureViewResult {
    pub format: String,
    pub width: u32,
    pub height: u32,
    pub payload: Vec<u8>,
}

#[cfg(feature = "plot-core")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GeometryPreviewPresentation {
    Analysis,
    Cad,
}

#[cfg(feature = "plot-core")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct GeometryPreviewFigureOptions {
    pub edge_overlay_triangle_limit: usize,
    pub presentation: GeometryPreviewPresentation,
    pub xray: bool,
    pub allow_create_fea_study: bool,
}

#[cfg(feature = "plot-core")]
impl Default for GeometryPreviewFigureOptions {
    fn default() -> Self {
        Self {
            edge_overlay_triangle_limit: 250_000,
            presentation: GeometryPreviewPresentation::Analysis,
            xray: false,
            allow_create_fea_study: false,
        }
    }
}

#[cfg(feature = "plot-core")]
impl GeometryPreviewFigureOptions {
    pub fn cad_preview() -> Self {
        Self {
            edge_overlay_triangle_limit: 250_000,
            presentation: GeometryPreviewPresentation::Cad,
            xray: false,
            allow_create_fea_study: false,
        }
    }
}

#[cfg(feature = "plot-core")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct GeometryPreviewSceneOptions {
    pub triangles_per_chunk: usize,
    pub presentation: GeometryPreviewPresentation,
    pub xray: bool,
    pub allow_create_fea_study: bool,
}

#[cfg(feature = "plot-core")]
impl Default for GeometryPreviewSceneOptions {
    fn default() -> Self {
        Self {
            triangles_per_chunk: 128_000,
            presentation: GeometryPreviewPresentation::Cad,
            xray: false,
            allow_create_fea_study: false,
        }
    }
}

#[cfg(feature = "plot-core")]
const CAD_DEFAULT_FACE_COLOR: glam::Vec4 = glam::Vec4::new(0.66, 0.72, 0.80, 1.0);
#[cfg(feature = "plot-core")]
const CAD_FEATURE_EDGE_COLOR: glam::Vec4 = glam::Vec4::new(0.08, 0.10, 0.13, 1.0);
#[cfg(feature = "plot-core")]
const CAD_XRAY_FEATURE_EDGE_COLOR: glam::Vec4 = glam::Vec4::new(0.62, 0.78, 0.96, 1.0);
#[cfg(feature = "plot-core")]
const CAD_XRAY_FACE_ALPHA: f32 = 0.16;

pub trait GeometryViewCaptureAdapter {
    fn adapter_name(&self) -> &'static str;
    fn capture(
        &self,
        asset: &GeometryAsset,
        view_spec: &GeometryCaptureViewSpec,
    ) -> Result<GeometryCaptureViewResult, String>;
}

thread_local! {
    static GEOMETRY_CAPTURE_ADAPTER: RefCell<Option<&'static dyn GeometryViewCaptureAdapter>> =
        RefCell::new(None);
}

pub mod asset_cache;
mod capture;
mod design_load;
pub mod design_source;
pub use design_load::geometry_load_with_options_op_async;
mod inspect_payload;
pub use inspect_payload::geometry_inspect_payload_from_asset;

pub struct ThreadGeometryCaptureAdapterGuard {
    previous: Option<&'static dyn GeometryViewCaptureAdapter>,
}

impl ThreadGeometryCaptureAdapterGuard {
    pub fn set(adapter: Option<&'static dyn GeometryViewCaptureAdapter>) -> Self {
        let previous = GEOMETRY_CAPTURE_ADAPTER.with(|slot| slot.replace(adapter));
        Self { previous }
    }
}

impl Drop for ThreadGeometryCaptureAdapterGuard {
    fn drop(&mut self) {
        GEOMETRY_CAPTURE_ADAPTER.with(|slot| {
            slot.replace(self.previous.take());
        });
    }
}

pub fn geometry_inspect_op(
    path: &str,
    bytes: &[u8],
    context: OperationContext,
) -> Result<OperationEnvelope<GeometryInspectResult>, OperationErrorEnvelope> {
    let format = runmat_geometry_io::detect_geometry_format(path, bytes);
    let data = GeometryInspectResult {
        format: format_name(format).to_string(),
        byte_count: bytes.len(),
    };
    Ok(OperationEnvelope::new(
        GEOMETRY_INSPECT_OPERATION,
        GEOMETRY_INSPECT_OP_VERSION,
        &context,
        data,
    ))
}

pub fn native_cad_backend_was_used() -> bool {
    runmat_geometry_io::native_cad_backend_was_used()
}

pub fn geometry_inspect(path: &str, bytes: &[u8]) -> BuiltinResult<GeometryInspectResult> {
    let envelope =
        geometry_inspect_op(path, bytes, OperationContext::new(None, None)).map_err(|error| {
            build_runtime_error(error.message)
                .with_builtin(GEOMETRY_INSPECT_OPERATION)
                .with_identifier("RunMat:GeometryInspectFailed")
                .build()
        })?;
    Ok(envelope.data)
}

pub fn geometry_load_op(
    path: &str,
    bytes: &[u8],
    context: OperationContext,
) -> Result<OperationEnvelope<GeometryAsset>, OperationErrorEnvelope> {
    geometry_load_with_options_op(path, bytes, GeometryImportOptions::default(), context)
}

pub fn geometry_load_with_options_op(
    path: &str,
    bytes: &[u8],
    options: GeometryImportOptions,
    context: OperationContext,
) -> Result<OperationEnvelope<GeometryAsset>, OperationErrorEnvelope> {
    // A part or an assembly loads as the exact geometry its regeneration writes.
    let design;
    let bytes = if design_source::is_design_geometry(path) {
        design = design_source::design_geometry(
            std::path::Path::new(path),
            Some(bytes),
            &design_source::DiskDesignFiles,
        )
        .map_err(|message| design_load::design_load_error(path, &context, message))?;
        design.as_slice()
    } else {
        bytes
    };
    geometry_load_resolved_op(path, bytes, options, context)
}

/// [`geometry_load_with_options_op`] for a file that is not a part or an assembly, which also
/// stops as soon as `stop` returns true: a caller's deadline reaches into the CAD import and
/// tessellation, which otherwise run to the end before the caller looks at the clock.
pub fn geometry_load_exchange_with_stop_op(
    path: &str,
    bytes: &[u8],
    options: GeometryImportOptions,
    context: OperationContext,
    stop: impl Fn() -> bool + Send + Sync + 'static,
) -> Result<OperationEnvelope<GeometryAsset>, OperationErrorEnvelope> {
    let interrupt = crate::interrupt::current_interrupt();
    let import_context = GeometryImportContext::with_cancellation_probe(move || {
        stop() || interrupt.as_ref().is_some_and(|token| token.is_cancelled())
    });
    geometry_load_resolved_with_context_op(path, bytes, options, context, &import_context)
}

/// Loads geometry bytes that are already exchange geometry (a design's regenerated STEP).
fn geometry_load_resolved_op(
    path: &str,
    bytes: &[u8],
    options: GeometryImportOptions,
    context: OperationContext,
) -> Result<OperationEnvelope<GeometryAsset>, OperationErrorEnvelope> {
    let import_context = current_geometry_import_context();
    geometry_load_resolved_with_context_op(path, bytes, options, context, &import_context)
}

fn geometry_load_resolved_with_context_op(
    path: &str,
    bytes: &[u8],
    options: GeometryImportOptions,
    context: OperationContext,
    import_context: &GeometryImportContext,
) -> Result<OperationEnvelope<GeometryAsset>, OperationErrorEnvelope> {
    let mut imported = import_geometry_with_context(path, bytes, options, import_context)
        .map_err(|error| map_geometry_load_error(path, error, &context))?;
    imported.asset.source.sha256 = sha256_hex(bytes);
    Ok(OperationEnvelope::new(
        GEOMETRY_LOAD_OPERATION,
        GEOMETRY_LOAD_OP_VERSION,
        &context,
        imported.asset,
    ))
}

fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::{Digest as _, Sha256};

    Sha256::digest(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

pub fn geometry_load(path: &str, bytes: &[u8]) -> BuiltinResult<GeometryAsset> {
    let envelope =
        geometry_load_op(path, bytes, OperationContext::new(None, None)).map_err(|error| {
            build_runtime_error(error.message)
                .with_builtin(GEOMETRY_LOAD_OPERATION)
                .with_identifier("RunMat:GeometryLoadFailed")
                .build()
        })?;
    Ok(envelope.data)
}

fn current_geometry_import_context() -> GeometryImportContext {
    crate::interrupt::current_interrupt()
        .map(|token| GeometryImportContext::with_cancellation_probe(move || token.is_cancelled()))
        .unwrap_or_default()
}

pub fn geometry_compute_stats_op(
    asset: &GeometryAsset,
    context: OperationContext,
) -> Result<OperationEnvelope<GeometryStats>, OperationErrorEnvelope> {
    Ok(OperationEnvelope::new(
        GEOMETRY_COMPUTE_STATS_OPERATION,
        GEOMETRY_COMPUTE_STATS_OP_VERSION,
        &context,
        compute_stats(asset),
    ))
}

pub fn geometry_compute_stats(asset: &GeometryAsset) -> BuiltinResult<GeometryStats> {
    let envelope =
        geometry_compute_stats_op(asset, OperationContext::new(None, None)).map_err(|error| {
            build_runtime_error(error.message)
                .with_builtin(GEOMETRY_COMPUTE_STATS_OPERATION)
                .with_identifier("RunMat:GeometryStatsFailed")
                .build()
        })?;
    Ok(envelope.data)
}

pub fn geometry_asset_summary(asset: &GeometryAsset) -> GeometryAssetSummary {
    geometry_asset_summary_with_options(asset, DEFAULT_MAPPING_RANGE_PREVIEW_LIMIT)
}

pub fn geometry_asset_summary_with_options(
    asset: &GeometryAsset,
    range_preview_limit: usize,
) -> GeometryAssetSummary {
    GeometryAssetSummary {
        geometry_id: asset.geometry_id.clone(),
        revision: asset.revision,
        source: asset.source.clone(),
        source_geometry: asset.source_geometry.clone(),
        tessellation_profile: asset.tessellation_profile.clone(),
        coordinate_units: asset.coordinate_units,
        meshes: mesh_summaries(asset),
        mapping_summary: region_mapping_summary(asset, range_preview_limit),
        cad: cad_summary(asset),
    }
}

fn mesh_summaries(asset: &GeometryAsset) -> Vec<GeometryMeshSummary> {
    asset
        .meshes
        .iter()
        .map(|mesh| {
            let surface_mesh = asset
                .surface_meshes
                .iter()
                .find(|surface| surface.mesh_id == mesh.mesh_id);
            GeometryMeshSummary {
                mesh_id: mesh.mesh_id.clone(),
                kind: mesh.kind,
                vertex_count: mesh.vertex_count,
                element_count: mesh.element_count,
                surface_vertex_count: surface_mesh.map(|surface| surface.vertices.len() as u64),
                surface_triangle_count: surface_mesh.map(|surface| surface.triangles.len() as u64),
                bounds: surface_mesh.and_then(|surface| bounds_for_vertices(&surface.vertices)),
            }
        })
        .collect()
}

fn bounds_for_vertices(vertices: &[[f64; 3]]) -> Option<GeometryBoundsSummary> {
    let first = vertices.first().copied()?;
    let mut min = first;
    let mut max = first;
    for vertex in vertices.iter().skip(1) {
        for axis in 0..3 {
            min[axis] = min[axis].min(vertex[axis]);
            max[axis] = max[axis].max(vertex[axis]);
        }
    }
    Some(GeometryBoundsSummary { min, max })
}

fn region_mapping_summary(
    asset: &GeometryAsset,
    range_preview_limit: usize,
) -> GeometryRegionMappingSummary {
    let mut mapped_regions = BTreeSet::new();
    let mut total_entity_count = 0_u64;
    let entries = asset
        .region_entity_mappings
        .iter()
        .map(|mapping| {
            mapped_regions.insert(mapping.region_id.clone());
            let entity_count = mapping.entity_count();
            total_entity_count = total_entity_count.saturating_add(entity_count);
            let range_count = mapping.ranges.len();
            GeometryRegionMappingSummaryEntry {
                region_id: mapping.region_id.clone(),
                mesh_id: mapping.mesh_id.clone(),
                entity_kind: mapping.entity_kind,
                range_count,
                entity_count,
                range_preview: mapping
                    .ranges
                    .iter()
                    .take(range_preview_limit)
                    .copied()
                    .collect(),
                truncated: range_count > range_preview_limit,
            }
        })
        .collect();

    GeometryRegionMappingSummary {
        mapping_count: asset.region_entity_mappings.len(),
        mapped_region_count: mapped_regions.len(),
        total_entity_count,
        range_preview_limit,
        entries,
    }
}

fn cad_summary(asset: &GeometryAsset) -> GeometryCadSummary {
    let importer_parts = asset.source.importer_version.split('/').collect::<Vec<_>>();
    let backend = match importer_parts.as_slice() {
        ["cad", backend, ..] => Some((*backend).to_string()),
        ["step", ..] if asset.source_geometry.kind == SourceGeometryKind::Cad => {
            Some("metadata".to_string())
        }
        _ => None,
    };
    let source_format = match importer_parts.as_slice() {
        ["cad", _, format, ..] => Some((*format).to_string()),
        [format, ..] if asset.source_geometry.kind == SourceGeometryKind::Cad => {
            Some((*format).to_string())
        }
        _ => None,
    };
    let face_region_ids = asset
        .regions
        .iter()
        .filter(|region| region.tag.as_deref() == Some("occt_face"))
        .map(|region| region.region_id.as_str())
        .collect::<BTreeSet<_>>();
    let mapped_face_region_ids = asset
        .region_entity_mappings
        .iter()
        .filter_map(|mapping| {
            (mapping.entity_kind == EntityKind::Face
                && face_region_ids.contains(mapping.region_id.as_str()))
            .then_some(mapping.region_id.as_str())
        })
        .collect::<BTreeSet<_>>();
    let semantic_region_ids = asset
        .regions
        .iter()
        .filter(|region| {
            region.cad_ownership.is_some()
                && region
                    .tag
                    .as_deref()
                    .is_some_and(|tag| tag.starts_with("cad_"))
        })
        .map(|region| region.region_id.as_str())
        .collect::<BTreeSet<_>>();
    let mapped_semantic_region_ids = asset
        .region_entity_mappings
        .iter()
        .filter_map(|mapping| {
            (mapping.entity_kind == EntityKind::Face
                && semantic_region_ids.contains(mapping.region_id.as_str()))
            .then_some(mapping.region_id.as_str())
        })
        .collect::<BTreeSet<_>>();
    let region_status = if asset.source_geometry.kind != SourceGeometryKind::Cad {
        GeometryCadRegionStatus::NotCad
    } else if mapped_face_region_ids.is_empty() {
        GeometryCadRegionStatus::MetadataOnly
    } else if !mapped_semantic_region_ids.is_empty() {
        GeometryCadRegionStatus::SemanticRegions
    } else {
        GeometryCadRegionStatus::GenericFaceTopology
    };

    GeometryCadSummary {
        backend,
        source_format,
        face_region_count: face_region_ids.len(),
        mapped_face_region_count: mapped_face_region_ids.len(),
        semantic_region_count: semantic_region_ids.len(),
        mapped_semantic_region_count: mapped_semantic_region_ids.len(),
        region_status,
    }
}

pub fn geometry_list_regions_op(
    asset: &GeometryAsset,
    context: OperationContext,
) -> Result<OperationEnvelope<GeometryRegionsResult>, OperationErrorEnvelope> {
    Ok(OperationEnvelope::new(
        GEOMETRY_LIST_REGIONS_OPERATION,
        GEOMETRY_LIST_REGIONS_OP_VERSION,
        &context,
        GeometryRegionsResult {
            regions: asset.regions.clone(),
        },
    ))
}

pub fn geometry_list_regions(asset: &GeometryAsset) -> BuiltinResult<GeometryRegionsResult> {
    let envelope =
        geometry_list_regions_op(asset, OperationContext::new(None, None)).map_err(|error| {
            build_runtime_error(error.message)
                .with_builtin(GEOMETRY_LIST_REGIONS_OPERATION)
                .with_identifier("RunMat:GeometryListRegionsFailed")
                .build()
        })?;
    Ok(envelope.data)
}

pub fn geometry_query_entities_op(
    asset: &GeometryAsset,
    query: GeometryEntityQuery,
    context: OperationContext,
) -> Result<OperationEnvelope<GeometryEntityQueryResult>, OperationErrorEnvelope> {
    let requested_limit = query.limit.unwrap_or(DEFAULT_QUERY_LIMIT);
    if requested_limit == 0 {
        return Err(operation_error(
            GEOMETRY_QUERY_ENTITIES_OPERATION,
            GEOMETRY_QUERY_ENTITIES_OP_VERSION,
            &context,
            OperationErrorSpec {
                error_code: "RM.GEOMETRY.QUERY_ENTITIES.INVALID_LIMIT",
                error_type: OperationErrorType::Input,
                retryable: false,
                severity: OperationErrorSeverity::Error,
            },
            "entity query limit must be greater than zero",
            BTreeMap::new(),
        ));
    }

    if let Some(region_id) = query.region_id.as_ref() {
        find_region(asset, region_id)
            .map_err(|error| map_geometry_query_error(region_id, error, &context))?;
        return Ok(OperationEnvelope::new(
            GEOMETRY_QUERY_ENTITIES_OPERATION,
            GEOMETRY_QUERY_ENTITIES_OP_VERSION,
            &context,
            query_region_entities(asset, &query, region_id, requested_limit),
        ));
    }

    let mut entities = Vec::new();
    let mut produced_total = 0usize;

    for mesh in &asset.meshes {
        if query
            .mesh_id
            .as_ref()
            .is_some_and(|mesh_id| mesh_id != &mesh.mesh_id)
        {
            continue;
        }

        let count = match query.entity_kind {
            EntityKind::Node => mesh.vertex_count as usize,
            EntityKind::Element | EntityKind::Face => mesh.element_count as usize,
            EntityKind::Edge => 0,
        };

        produced_total += count;

        if entities.len() >= requested_limit {
            continue;
        }

        let remaining = requested_limit - entities.len();
        let emit = count.min(remaining);
        for entity_id in 0..emit {
            entities.push(EntityRef {
                geometry_id: asset.geometry_id.clone(),
                geometry_revision: asset.revision,
                mesh_id: mesh.mesh_id.clone(),
                entity_kind: query.entity_kind,
                entity_id: entity_id as u64,
            });
        }
    }

    Ok(OperationEnvelope::new(
        GEOMETRY_QUERY_ENTITIES_OPERATION,
        GEOMETRY_QUERY_ENTITIES_OP_VERSION,
        &context,
        GeometryEntityQueryResult {
            entities,
            truncated: produced_total > requested_limit,
        },
    ))
}

fn query_region_entities(
    asset: &GeometryAsset,
    query: &GeometryEntityQuery,
    region_id: &str,
    requested_limit: usize,
) -> GeometryEntityQueryResult {
    if query.entity_kind == EntityKind::Node {
        return query_region_nodes(asset, query, region_id, requested_limit);
    }

    let mut entities = Vec::new();
    let mut produced_total = 0usize;
    for mapping in asset.region_entity_mappings.iter().filter(|mapping| {
        mapping.region_id == region_id
            && query
                .mesh_id
                .as_ref()
                .is_none_or(|mesh_id| mesh_id == &mapping.mesh_id)
            && mapping_matches_query_kind(mapping.entity_kind, query.entity_kind)
    }) {
        let mapped_total = mapping.entity_count() as usize;
        produced_total = produced_total.saturating_add(mapped_total);
        if entities.len() >= requested_limit {
            continue;
        }
        for range in &mapping.ranges {
            let Some(end) = range.end_exclusive() else {
                continue;
            };
            for entity_id in range.start..end {
                if entities.len() >= requested_limit {
                    break;
                }
                entities.push(EntityRef {
                    geometry_id: asset.geometry_id.clone(),
                    geometry_revision: asset.revision,
                    mesh_id: mapping.mesh_id.clone(),
                    entity_kind: query.entity_kind,
                    entity_id,
                });
            }
        }
    }

    GeometryEntityQueryResult {
        entities,
        truncated: produced_total > requested_limit,
    }
}

fn query_region_nodes(
    asset: &GeometryAsset,
    query: &GeometryEntityQuery,
    region_id: &str,
    requested_limit: usize,
) -> GeometryEntityQueryResult {
    let mut node_refs = BTreeSet::<(String, u64)>::new();
    let mut truncated = false;

    for mapping in asset.region_entity_mappings.iter().filter(|mapping| {
        mapping.region_id == region_id
            && query
                .mesh_id
                .as_ref()
                .is_none_or(|mesh_id| mesh_id == &mapping.mesh_id)
            && mapping_matches_query_kind(mapping.entity_kind, EntityKind::Face)
    }) {
        let Some(surface_mesh) = asset
            .surface_meshes
            .iter()
            .find(|mesh| mesh.mesh_id == mapping.mesh_id)
        else {
            continue;
        };
        for range in &mapping.ranges {
            let Some(end) = range.end_exclusive() else {
                continue;
            };
            for face_id in range.start..end {
                let Some(triangle) = surface_mesh.triangles.get(face_id as usize) else {
                    continue;
                };
                for vertex_id in triangle {
                    node_refs.insert((mapping.mesh_id.clone(), *vertex_id as u64));
                    if node_refs.len() > requested_limit {
                        truncated = true;
                        break;
                    }
                }
                if truncated {
                    break;
                }
            }
            if truncated {
                break;
            }
        }
        if truncated {
            break;
        }
    }

    let entities = node_refs
        .into_iter()
        .take(requested_limit)
        .map(|(mesh_id, entity_id)| EntityRef {
            geometry_id: asset.geometry_id.clone(),
            geometry_revision: asset.revision,
            mesh_id,
            entity_kind: EntityKind::Node,
            entity_id,
        })
        .collect();

    GeometryEntityQueryResult {
        entities,
        truncated,
    }
}

fn mapping_matches_query_kind(mapping_kind: EntityKind, query_kind: EntityKind) -> bool {
    mapping_kind == query_kind
        || matches!(
            (mapping_kind, query_kind),
            (EntityKind::Face, EntityKind::Element) | (EntityKind::Element, EntityKind::Face)
        )
}

pub fn geometry_query_entities(
    asset: &GeometryAsset,
    query: GeometryEntityQuery,
) -> BuiltinResult<GeometryEntityQueryResult> {
    let envelope = geometry_query_entities_op(asset, query, OperationContext::new(None, None))
        .map_err(|error| {
            build_runtime_error(error.message)
                .with_builtin(GEOMETRY_QUERY_ENTITIES_OPERATION)
                .with_identifier("RunMat:GeometryQueryEntitiesFailed")
                .build()
        })?;
    Ok(envelope.data)
}

pub fn geometry_capture_view_op(
    asset: &GeometryAsset,
    view_spec: GeometryCaptureViewSpec,
    context: OperationContext,
) -> Result<OperationEnvelope<GeometryCaptureViewResult>, OperationErrorEnvelope> {
    if view_spec.width == 0 || view_spec.height == 0 {
        return Err(operation_error(
            GEOMETRY_CAPTURE_VIEW_OPERATION,
            GEOMETRY_CAPTURE_VIEW_OP_VERSION,
            &context,
            OperationErrorSpec {
                error_code: "RM.GEOMETRY.CAPTURE_VIEW.INVALID_SPEC",
                error_type: OperationErrorType::Input,
                retryable: false,
                severity: OperationErrorSeverity::Error,
            },
            "capture view dimensions must be greater than zero",
            BTreeMap::from([
                ("width".to_string(), view_spec.width.to_string()),
                ("height".to_string(), view_spec.height.to_string()),
            ]),
        ));
    }

    let adapter = GEOMETRY_CAPTURE_ADAPTER.with(|slot| *slot.borrow());
    if let Some(adapter) = adapter {
        let capture = adapter.capture(asset, &view_spec).map_err(|message| {
            operation_error(
                GEOMETRY_CAPTURE_VIEW_OPERATION,
                GEOMETRY_CAPTURE_VIEW_OP_VERSION,
                &context,
                OperationErrorSpec {
                    error_code: "RM.GEOMETRY.CAPTURE_VIEW.BACKEND_FAILED",
                    error_type: OperationErrorType::Backend,
                    retryable: true,
                    severity: OperationErrorSeverity::Error,
                },
                message,
                BTreeMap::from([
                    ("geometry_id".to_string(), asset.geometry_id.clone()),
                    ("adapter".to_string(), adapter.adapter_name().to_string()),
                ]),
            )
        })?;
        return Ok(OperationEnvelope::new(
            GEOMETRY_CAPTURE_VIEW_OPERATION,
            GEOMETRY_CAPTURE_VIEW_OP_VERSION,
            &context,
            capture,
        ));
    }

    if view_spec.format.eq_ignore_ascii_case("svg") {
        let capture = DEFAULT_SVG_CAPTURE_ADAPTER
            .capture(asset, &view_spec)
            .map_err(|message| {
                operation_error(
                    GEOMETRY_CAPTURE_VIEW_OPERATION,
                    GEOMETRY_CAPTURE_VIEW_OP_VERSION,
                    &context,
                    OperationErrorSpec {
                        error_code: "RM.GEOMETRY.CAPTURE_VIEW.BACKEND_FAILED",
                        error_type: OperationErrorType::Backend,
                        retryable: true,
                        severity: OperationErrorSeverity::Error,
                    },
                    message,
                    BTreeMap::from([
                        ("geometry_id".to_string(), asset.geometry_id.clone()),
                        (
                            "adapter".to_string(),
                            DEFAULT_SVG_CAPTURE_ADAPTER.adapter_name().to_string(),
                        ),
                    ]),
                )
            })?;
        return Ok(OperationEnvelope::new(
            GEOMETRY_CAPTURE_VIEW_OPERATION,
            GEOMETRY_CAPTURE_VIEW_OP_VERSION,
            &context,
            capture,
        ));
    }

    Err(operation_error(
        GEOMETRY_CAPTURE_VIEW_OPERATION,
        GEOMETRY_CAPTURE_VIEW_OP_VERSION,
        &context,
        OperationErrorSpec {
            error_code: "RM.GEOMETRY.CAPTURE_VIEW.UNSUPPORTED",
            error_type: OperationErrorType::Backend,
            retryable: false,
            severity: OperationErrorSeverity::Error,
        },
        "geometry view capture is not wired in runtime yet",
        BTreeMap::from([("geometry_id".to_string(), asset.geometry_id.clone())]),
    ))
}

pub fn geometry_capture_view(
    asset: &GeometryAsset,
    view_spec: GeometryCaptureViewSpec,
) -> BuiltinResult<GeometryCaptureViewResult> {
    let envelope = geometry_capture_view_op(asset, view_spec, OperationContext::new(None, None))
        .map_err(|error| {
            build_runtime_error(error.message)
                .with_builtin(GEOMETRY_CAPTURE_VIEW_OPERATION)
                .with_identifier("RunMat:GeometryCaptureViewFailed")
                .build()
        })?;
    Ok(envelope.data)
}

#[cfg(feature = "plot-core")]
pub fn geometry_preview_scene(
    asset: &GeometryAsset,
    title: impl Into<String>,
    options: GeometryPreviewSceneOptions,
) -> Result<runmat_plot::GeometryScene, String> {
    if asset.surface_meshes.is_empty() {
        return Err("geometry asset does not contain renderable surface mesh data".to_string());
    }

    let triangles_per_chunk = options.triangles_per_chunk.max(1);
    let cad_presentation = options.presentation == GeometryPreviewPresentation::Cad;
    let body_labels = cad_body_display_labels(asset);
    let mut chunks = Vec::new();

    for (mesh_index, surface_mesh) in asset.surface_meshes.iter().enumerate() {
        if surface_mesh.vertices.is_empty() || surface_mesh.triangles.is_empty() {
            continue;
        }
        let positions = surface_mesh
            .vertices
            .iter()
            .map(|position| {
                Ok([
                    f64_to_f32_coordinate(position[0])?,
                    f64_to_f32_coordinate(position[1])?,
                    f64_to_f32_coordinate(position[2])?,
                ])
            })
            .collect::<Result<Vec<_>, String>>()?;

        let presentation = cad_presentation.then(|| {
            cad_mesh_presentation(
                asset,
                &surface_mesh.mesh_id,
                surface_mesh.triangles.len(),
                surface_mesh.vertices.len(),
            )
        });
        let base_color = if cad_presentation {
            CAD_DEFAULT_FACE_COLOR
        } else {
            preview_mesh_color(mesh_index)
        };
        let alpha = if options.xray {
            CAD_XRAY_FACE_ALPHA
        } else {
            base_color.w
        };
        let mut material = runmat_plot::cad_default_material();
        material.albedo = glam::Vec4::new(base_color.x, base_color.y, base_color.z, alpha);
        if options.xray {
            material.alpha_mode = runmat_plot::core::AlphaMode::Blend;
        }

        let mut chunk_index = 0usize;
        let mut chunk_start_triangle = 0usize;
        while chunk_start_triangle < surface_mesh.triangles.len() {
            let owner_node_ids = presentation
                .as_ref()
                .map(|item| {
                    item.owner_node_ids_for_triangle(chunk_start_triangle)
                        .to_vec()
                })
                .unwrap_or_default();
            let mut chunk_end_triangle = chunk_start_triangle + 1;
            while chunk_end_triangle < surface_mesh.triangles.len()
                && chunk_end_triangle.saturating_sub(chunk_start_triangle) < triangles_per_chunk
            {
                let next_owner_node_ids = presentation
                    .as_ref()
                    .map(|item| item.owner_node_ids_for_triangle(chunk_end_triangle))
                    .unwrap_or(&[]);
                if next_owner_node_ids != owner_node_ids.as_slice() {
                    break;
                }
                chunk_end_triangle += 1;
            }
            let triangles = &surface_mesh.triangles[chunk_start_triangle..chunk_end_triangle];
            // A vertex shared by two CAD faces gets one copy per face, so each face's normals
            // average only its own triangles and a crease stays sharp, as in a CAD design scene.
            let face_groups = presentation
                .as_ref()
                .and_then(|item| item.feature_edge_groups.as_deref());
            let mut remap =
                std::collections::HashMap::<(u32, u64), u32>::with_capacity(triangles.len() * 3);
            let mut local_positions = Vec::<[f32; 3]>::new();
            let mut local_colors = Vec::<[f32; 4]>::new();
            let mut indices = Vec::<u32>::with_capacity(triangles.len() * 3);

            for (offset, triangle) in triangles.iter().enumerate() {
                let group = face_groups
                    .and_then(|groups| groups.get(chunk_start_triangle + offset))
                    .copied()
                    .unwrap_or(0);
                for source_index in triangle {
                    let key = (*source_index, group);
                    let local_index = if let Some(local_index) = remap.get(&key) {
                        *local_index
                    } else {
                        let source_index_usize = usize::try_from(*source_index).map_err(|_| {
                            format!(
                                "surface mesh '{}' has an invalid vertex index",
                                surface_mesh.mesh_id
                            )
                        })?;
                        let position = positions.get(source_index_usize).ok_or_else(|| {
                            format!(
                                "surface mesh '{}' references vertex {} outside {} vertices",
                                surface_mesh.mesh_id,
                                source_index,
                                positions.len()
                            )
                        })?;
                        let local_index = u32::try_from(local_positions.len()).map_err(|_| {
                            format!(
                                "surface mesh '{}' preview chunk exceeded u32 vertex indices",
                                surface_mesh.mesh_id
                            )
                        })?;
                        local_positions.push(*position);
                        let vertex_color = presentation
                            .as_ref()
                            .and_then(|item| item.vertex_colors.as_ref())
                            .and_then(|colors| colors.get(source_index_usize))
                            .copied()
                            .unwrap_or(base_color);
                        local_colors.push([vertex_color.x, vertex_color.y, vertex_color.z, alpha]);
                        remap.insert(key, local_index);
                        local_index
                    };
                    indices.push(local_index);
                }
            }

            let normals = local_vertex_normals(&local_positions, &indices);
            let vertices = local_positions
                .into_iter()
                .zip(local_colors)
                .zip(normals)
                .map(|((position, color), normal)| {
                    runmat_plot::geometry_scene_vertex(position, color, normal)
                })
                .collect::<Vec<_>>();
            let regions = geometry_scene_regions_for_surface_chunk(
                asset,
                &body_labels,
                &surface_mesh.mesh_id,
                chunk_start_triangle,
                triangles.len(),
            );
            let chunk = runmat_plot::GeometrySceneChunk::indexed_triangles(
                format!("{}:chunk_{chunk_index}", surface_mesh.mesh_id),
                vertices,
                indices,
                material.clone(),
            )
            .with_mesh_id(surface_mesh.mesh_id.clone())
            .with_label(format!(
                "{} chunk {}",
                surface_mesh.mesh_id,
                chunk_index + 1
            ))
            .with_regions(regions)
            .with_owner_node_ids(owner_node_ids);
            // The CAD import contains surface triangles but no line topology.
            // Keep explicit edges resident so wireframe and X-ray can draw the
            // solid even after the shaded triangles are suppressed. Feature edges draw in the CAD
            // design scenes' near-black, which reads over the shading in both themes.
            let edges = chunk.wireframe_edges(preview_feature_edge_color(options.xray));
            chunks.push(chunk);
            if let Some(edges) = edges {
                chunks.push(edges);
            }
            chunk_start_triangle = chunk_end_triangle;
            chunk_index += 1;
        }
    }

    if chunks.is_empty() {
        return Err("geometry asset did not contain renderable surface mesh triangles".to_string());
    }

    let scene =
        runmat_plot::GeometryScene::new(geometry_scene_id(asset), asset.revision as u64, chunks)
            .with_title(title);
    Ok(if let Some(coordinate_units) = asset.coordinate_units {
        scene.with_physical_context(runmat_plot::geometry_scene::GeometryPhysicalContext {
            coordinate_units,
            source_unit_evidence: asset.source.unit_evidence.clone(),
        })
    } else {
        scene
    })
}

#[cfg(feature = "plot-core")]
pub fn geometry_preview_scene_overlay(
    asset: &GeometryAsset,
    source_name: Option<String>,
    status: runmat_plot::GeometrySceneCompleteness,
    quality_label: impl Into<String>,
    format: Option<String>,
    byte_count: Option<u64>,
    allow_create_fea_study: bool,
) -> runmat_plot::GeometrySceneOverlay {
    let mapping_summary = region_mapping_summary(asset, DEFAULT_MAPPING_RANGE_PREVIEW_LIMIT);
    let source_label = Some(format!(
        "{} / {}",
        source_geometry_kind_label(asset.source_geometry.kind),
        asset.source.importer_version
    ));
    let warnings = asset
        .diagnostics
        .iter()
        .filter(|diagnostic| {
            matches!(
                diagnostic.severity,
                DiagnosticSeverity::Warning | DiagnosticSeverity::Error
            )
        })
        .take(4)
        .map(|diagnostic| diagnostic.message.clone())
        .collect();

    runmat_plot::GeometrySceneOverlay {
        source_name,
        status,
        quality_label: Some(quality_label.into()),
        format,
        source_label,
        allow_create_fea_study,
        byte_count,
        mesh_count: asset.meshes.len(),
        vertex_count: asset
            .surface_meshes
            .iter()
            .map(|mesh| mesh.vertices.len())
            .sum(),
        triangle_count: asset
            .surface_meshes
            .iter()
            .map(|mesh| mesh.triangles.len())
            .sum(),
        progress_percent: None,
        scalar_legend: None,
        region_count: asset.regions.len(),
        mapped_region_count: mapping_summary.mapped_region_count,
        assembly_nodes: asset
            .source_geometry
            .assembly
            .as_ref()
            .map(|node| vec![geometry_scene_assembly_node(node)])
            .unwrap_or_default(),
        regions: geometry_scene_region_summaries(asset),
        warnings,
    }
}

#[cfg(feature = "plot-core")]
fn geometry_scene_assembly_node(node: &AssemblyNode) -> runmat_plot::GeometrySceneAssemblyNode {
    runmat_plot::GeometrySceneAssemblyNode {
        node_id: node.node_id.clone(),
        label: node.label.clone(),
        children: node
            .children
            .iter()
            .map(geometry_scene_assembly_node)
            .collect(),
    }
}

#[cfg(feature = "plot-core")]
fn geometry_scene_region_summaries(
    asset: &GeometryAsset,
) -> Vec<runmat_plot::GeometrySceneRegionSummary> {
    let mut triangle_counts: BTreeMap<String, usize> = BTreeMap::new();
    for mapping in &asset.region_entity_mappings {
        if !matches!(mapping.entity_kind, EntityKind::Face | EntityKind::Element) {
            continue;
        }
        let count = mapping
            .ranges
            .iter()
            .filter_map(|range| {
                range
                    .end_exclusive()
                    .map(|end| end.saturating_sub(range.start))
            })
            .map(|count| usize::try_from(count).unwrap_or(usize::MAX))
            .fold(0usize, |total, count| total.saturating_add(count));
        triangle_counts
            .entry(mapping.region_id.clone())
            .and_modify(|total| *total = total.saturating_add(count))
            .or_insert(count);
    }

    asset
        .regions
        .iter()
        .map(|region| runmat_plot::GeometrySceneRegionSummary {
            region_id: region.region_id.clone(),
            label: region.name.clone(),
            tag: region.tag.clone(),
            kind: region
                .cad_ownership
                .as_ref()
                .and_then(|ownership| ownership.label.as_ref())
                .map(|label| format!("{:?}", label.kind).to_ascii_lowercase()),
            triangle_count: triangle_counts
                .get(&region.region_id)
                .copied()
                .unwrap_or_default(),
        })
        .collect()
}

#[cfg(feature = "plot-core")]
fn source_geometry_kind_label(kind: SourceGeometryKind) -> &'static str {
    match kind {
        SourceGeometryKind::Mesh => "mesh",
        SourceGeometryKind::Cad => "cad",
    }
}

#[cfg(feature = "plot-core")]
pub fn geometry_preview_figure(
    asset: &GeometryAsset,
    title: impl Into<String>,
    options: GeometryPreviewFigureOptions,
) -> Result<runmat_plot::plots::Figure, String> {
    if asset.surface_meshes.is_empty() {
        return Err("geometry asset does not contain renderable surface mesh data".to_string());
    }

    let cad_presentation = options.presentation == GeometryPreviewPresentation::Cad;
    let mut figure = if cad_presentation {
        runmat_plot::plots::Figure::new()
            .with_grid(false)
            .with_legend(false)
            .with_axis_equal(true)
    } else {
        let mut figure = runmat_plot::plots::Figure::new()
            .with_title(title)
            .with_labels("X", "Y")
            .with_grid(true)
            .with_axis_equal(true);
        figure.z_label = Some("Z".to_string());
        figure
    };
    if cad_presentation {
        figure.set_axes_view(0, -38.0, 24.0);
    }

    for (index, surface_mesh) in asset.surface_meshes.iter().enumerate() {
        let vertices = surface_mesh
            .vertices
            .iter()
            .map(|vertex| {
                Ok(glam::Vec3::new(
                    f64_to_f32_coordinate(vertex[0])?,
                    f64_to_f32_coordinate(vertex[1])?,
                    f64_to_f32_coordinate(vertex[2])?,
                ))
            })
            .collect::<Result<Vec<_>, String>>()?;
        let mut mesh = runmat_plot::plots::MeshPlot::new(vertices, surface_mesh.triangles.clone())?;
        mesh.set_mesh_id(Some(surface_mesh.mesh_id.clone()));
        mesh.set_regions(mesh_regions_for_surface(asset, &surface_mesh.mesh_id));
        if !cad_presentation {
            mesh.set_label(Some(format!(
                "{}: {} triangles",
                surface_mesh.mesh_id,
                surface_mesh.triangles.len()
            )));
        }

        if cad_presentation {
            let presentation = cad_mesh_presentation(
                asset,
                &surface_mesh.mesh_id,
                surface_mesh.triangles.len(),
                surface_mesh.vertices.len(),
            );
            mesh.set_face_color(CAD_DEFAULT_FACE_COLOR);
            mesh.set_edge_color(if options.xray {
                CAD_XRAY_FEATURE_EDGE_COLOR
            } else {
                CAD_FEATURE_EDGE_COLOR
            });
            mesh.set_face_alpha(if options.xray {
                CAD_XRAY_FACE_ALPHA
            } else {
                1.0
            });
            mesh.set_edge_alpha(if options.xray { 1.0 } else { 0.72 });
            if let Some(colors) = presentation.vertex_colors {
                mesh.set_vertex_colors(Some(colors))?;
            }
            if let Some(groups) = presentation.feature_edge_groups {
                mesh.set_feature_edge_groups(Some(groups))?;
                mesh.set_edge_mode(runmat_plot::plots::MeshEdgeMode::Feature);
                mesh.set_edge_width(if options.xray { 1.05 } else { 0.85 });
            } else if surface_mesh.triangles.len() > options.edge_overlay_triangle_limit {
                mesh.set_edge_mode(runmat_plot::plots::MeshEdgeMode::None);
                mesh.set_edge_width(0.0);
            } else {
                mesh.set_edge_mode(runmat_plot::plots::MeshEdgeMode::All);
                mesh.set_edge_width(0.28);
            }
        } else {
            let color = preview_mesh_color(index);
            mesh.set_face_color(color);
            mesh.set_edge_color(glam::Vec4::new(0.86, 0.91, 1.0, 0.82));
            mesh.set_face_alpha(0.92);
            if surface_mesh.triangles.len() > options.edge_overlay_triangle_limit {
                mesh.set_edge_width(0.0);
            } else {
                mesh.set_edge_width(0.35);
            }
        }
        figure.add_mesh_plot(mesh);
    }

    Ok(figure)
}

#[cfg(feature = "plot-core")]
#[derive(Debug, Default)]
struct CadMeshPresentation {
    feature_edge_groups: Option<Vec<u64>>,
    vertex_colors: Option<Vec<glam::Vec4>>,
    owner_paths: Vec<Vec<String>>,
    triangle_owner_path_indices: Option<Vec<Option<usize>>>,
}

#[cfg(feature = "plot-core")]
impl CadMeshPresentation {
    fn owner_node_ids_for_triangle(&self, triangle_index: usize) -> &[String] {
        self.triangle_owner_path_indices
            .as_ref()
            .and_then(|indices| indices.get(triangle_index))
            .and_then(|index| index.and_then(|index| self.owner_paths.get(index)))
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }
}

#[cfg(feature = "plot-core")]
fn cad_mesh_presentation(
    asset: &GeometryAsset,
    mesh_id: &str,
    triangle_count: usize,
    vertex_count: usize,
) -> CadMeshPresentation {
    if triangle_count == 0 {
        return CadMeshPresentation::default();
    }

    let prefer_face_mappings = asset.source_geometry.kind == SourceGeometryKind::Cad;
    let mut feature_edge_groups = vec![0_u64; triangle_count];
    let mut vertex_colors = vec![CAD_DEFAULT_FACE_COLOR; vertex_count];
    let mut triangle_owner_path_indices = vec![None; triangle_count];
    let mut owner_paths = Vec::<Vec<String>>::new();
    let mut owner_path_indices = BTreeMap::<Vec<String>, usize>::new();
    let mut group_ids_by_region = BTreeMap::<String, u64>::new();
    let mut assigned_groups = false;
    let mut assigned_colors = false;
    let mut assigned_owner_paths = false;
    let surface_triangles = asset
        .surface_meshes
        .iter()
        .find(|surface_mesh| surface_mesh.mesh_id == mesh_id)
        .map(|surface_mesh| surface_mesh.triangles.as_slice());

    for mapping in asset.region_entity_mappings.iter().filter(|mapping| {
        mapping.mesh_id == mesh_id
            && matches!(mapping.entity_kind, EntityKind::Face | EntityKind::Element)
    }) {
        let Some(region) = asset
            .regions
            .iter()
            .find(|region| region.region_id == mapping.region_id)
        else {
            continue;
        };
        let face_id = region
            .cad_ownership
            .as_ref()
            .and_then(|ownership| ownership.face_id);
        if prefer_face_mappings && face_id.is_none() {
            continue;
        }
        let group_id = face_id
            .map(|face_id| face_id.saturating_add(1))
            .unwrap_or_else(|| {
                if let Some(group_id) = group_ids_by_region.get(&mapping.region_id) {
                    *group_id
                } else {
                    let group_id = group_ids_by_region.len() as u64 + 1;
                    group_ids_by_region.insert(mapping.region_id.clone(), group_id);
                    group_id
                }
            });
        let color = cad_region_color(region);
        let owner_node_ids = cad_region_owner_node_ids(region);
        let owner_path_index = if owner_node_ids.is_empty() {
            None
        } else if let Some(index) = owner_path_indices.get(&owner_node_ids) {
            Some(*index)
        } else {
            let index = owner_paths.len();
            owner_path_indices.insert(owner_node_ids.clone(), index);
            owner_paths.push(owner_node_ids);
            Some(index)
        };
        for range in &mapping.ranges {
            for triangle_index in bounded_range(range, triangle_count) {
                feature_edge_groups[triangle_index] = group_id;
                assigned_groups = true;
                if let Some(owner_path_index) = owner_path_index {
                    triangle_owner_path_indices[triangle_index] = Some(owner_path_index);
                    assigned_owner_paths = true;
                }
                if let Some(color) = color {
                    assigned_colors |= color_vertices_for_triangle(
                        surface_triangles,
                        triangle_index,
                        color,
                        &mut vertex_colors,
                    );
                }
            }
        }
    }

    CadMeshPresentation {
        feature_edge_groups: assigned_groups.then_some(feature_edge_groups),
        vertex_colors: assigned_colors.then_some(vertex_colors),
        owner_paths,
        triangle_owner_path_indices: assigned_owner_paths.then_some(triangle_owner_path_indices),
    }
}

#[cfg(feature = "plot-core")]
fn cad_region_owner_node_ids(region: &Region) -> Vec<String> {
    let Some(ownership) = region.cad_ownership.as_ref() else {
        return Vec::new();
    };
    let mut ids = Vec::new();
    // Render chunk ownership drives assembly-tree visibility. Face labels remain
    // region metadata so picking/selectors can stay face-level without forcing
    // one GPU draw item per face.
    for owner in &ownership.owner_path {
        push_unique_owner_node_id(&mut ids, &owner.label_entry);
    }
    ids
}

#[cfg(feature = "plot-core")]
fn push_unique_owner_node_id(ids: &mut Vec<String>, candidate: &str) {
    let candidate = candidate.trim();
    if candidate.is_empty() || ids.iter().any(|existing| existing == candidate) {
        return;
    }
    ids.push(candidate.to_string());
}

#[cfg(feature = "plot-core")]
fn bounded_range(range: &EntityIdRange, upper_bound: usize) -> std::ops::Range<usize> {
    let start = usize::try_from(range.start).unwrap_or(usize::MAX);
    let count = usize::try_from(range.count).unwrap_or(usize::MAX);
    let start = start.min(upper_bound);
    let end = start.saturating_add(count).min(upper_bound);
    start..end
}

#[cfg(feature = "plot-core")]
fn color_vertices_for_triangle(
    triangles: Option<&[[u32; 3]]>,
    triangle_index: usize,
    color: glam::Vec4,
    vertex_colors: &mut [glam::Vec4],
) -> bool {
    let Some(triangle) = triangles.and_then(|triangles| triangles.get(triangle_index)) else {
        return false;
    };
    let mut colored = false;
    for vertex_id in triangle {
        if let Some(slot) = vertex_colors.get_mut(*vertex_id as usize) {
            *slot = color;
            colored = true;
        }
    }
    colored
}

#[cfg(feature = "plot-core")]
fn cad_region_color(region: &Region) -> Option<glam::Vec4> {
    region
        .cad_ownership
        .as_ref()
        .and_then(|ownership| ownership.color.as_ref())
        .and_then(|color| parse_cad_hex_rgba(&color.hex_rgba))
        .map(cad_display_color)
}

#[cfg(feature = "plot-core")]
fn parse_cad_hex_rgba(value: &str) -> Option<glam::Vec4> {
    let value = value.trim().trim_start_matches('#');
    if value.len() != 6 && value.len() != 8 {
        return None;
    }
    let r = u8::from_str_radix(&value[0..2], 16).ok()? as f32 / 255.0;
    let g = u8::from_str_radix(&value[2..4], 16).ok()? as f32 / 255.0;
    let b = u8::from_str_radix(&value[4..6], 16).ok()? as f32 / 255.0;
    let a = if value.len() == 8 {
        u8::from_str_radix(&value[6..8], 16).ok()? as f32 / 255.0
    } else {
        1.0
    };
    Some(glam::Vec4::new(r, g, b, a))
}

#[cfg(feature = "plot-core")]
fn cad_display_color(color: glam::Vec4) -> glam::Vec4 {
    let rgb = glam::Vec3::new(color.x, color.y, color.z);
    let gray = glam::Vec3::splat((rgb.x + rgb.y + rgb.z) / 3.0);
    let softened = rgb
        .lerp(gray, 0.18)
        .lerp(CAD_DEFAULT_FACE_COLOR.truncate(), 0.16);
    glam::Vec4::new(softened.x, softened.y, softened.z, color.w.max(0.2))
}

#[cfg(feature = "plot-core")]
fn mesh_regions_for_surface(
    asset: &GeometryAsset,
    mesh_id: &str,
) -> Vec<runmat_plot::plots::MeshRegion> {
    asset
        .region_entity_mappings
        .iter()
        .filter(|mapping| {
            mapping.mesh_id == mesh_id
                && matches!(mapping.entity_kind, EntityKind::Face | EntityKind::Element)
        })
        .filter_map(|mapping| {
            let triangle_ranges = mapping
                .ranges
                .iter()
                .filter_map(|range| {
                    let start = u32::try_from(range.start).ok()?;
                    let count = u32::try_from(range.count).ok()?;
                    if count == 0 {
                        None
                    } else {
                        Some(runmat_plot::plots::MeshTriangleRange::new(start, count))
                    }
                })
                .collect::<Vec<_>>();
            if triangle_ranges.is_empty() {
                return None;
            }
            let region = asset
                .regions
                .iter()
                .find(|region| region.region_id == mapping.region_id);
            Some(runmat_plot::plots::MeshRegion::new(
                mapping.region_id.clone(),
                region.map(|region| region.name.clone()),
                region.and_then(|region| region.tag.clone()),
                triangle_ranges,
            ))
        })
        .collect()
}

#[cfg(feature = "plot-core")]
fn geometry_scene_id(asset: &GeometryAsset) -> String {
    format!(
        "{}:{}:{}",
        asset.geometry_id, asset.source.sha256, asset.tessellation_profile.profile_id
    )
}

/// The labels the viewer shows for CAD bodies that share a name: every occurrence of a repeated
/// part (or every body of one product) reads its name and its place among them, "Screw (2)", so
/// each one can be told apart. Region names stay as authored, so `select name` still matches
/// them all; a body with a unique name has no entry and reads its name.
#[cfg(feature = "plot-core")]
fn cad_body_display_labels(asset: &GeometryAsset) -> BTreeMap<&str, String> {
    let bodies = || {
        asset
            .regions
            .iter()
            .filter(|region| region.tag.as_deref() == Some("cad_body"))
    };
    let mut counts = BTreeMap::<&str, usize>::new();
    for body in bodies() {
        *counts.entry(body.name.as_str()).or_default() += 1;
    }
    let mut seen = BTreeMap::<&str, usize>::new();
    bodies()
        .filter(|body| counts[body.name.as_str()] > 1)
        .map(|body| {
            let occurrence = seen.entry(body.name.as_str()).or_default();
            *occurrence += 1;
            (
                body.region_id.as_str(),
                format!("{} ({occurrence})", body.name),
            )
        })
        .collect()
}

#[cfg(feature = "plot-core")]
fn geometry_scene_regions_for_surface_chunk(
    asset: &GeometryAsset,
    body_labels: &BTreeMap<&str, String>,
    mesh_id: &str,
    chunk_start_triangle: usize,
    chunk_triangle_count: usize,
) -> Vec<runmat_plot::GeometrySceneRegion> {
    if chunk_triangle_count == 0 {
        return Vec::new();
    }
    let chunk_start = chunk_start_triangle as u64;
    let chunk_end = chunk_start.saturating_add(chunk_triangle_count as u64);
    asset
        .region_entity_mappings
        .iter()
        .filter(|mapping| {
            mapping.mesh_id == mesh_id
                && matches!(mapping.entity_kind, EntityKind::Face | EntityKind::Element)
        })
        .filter_map(|mapping| {
            let triangle_ranges = mapping
                .ranges
                .iter()
                .filter_map(|range| {
                    let range_end = range.end_exclusive()?;
                    let start = range.start.max(chunk_start);
                    let end = range_end.min(chunk_end);
                    if end <= start {
                        return None;
                    }
                    let local_start = u32::try_from(start - chunk_start).ok()?;
                    let count = u32::try_from(end - start).ok()?;
                    Some(runmat_plot::GeometrySceneTriangleRange::new(
                        local_start,
                        count,
                    ))
                })
                .collect::<Vec<_>>();
            if triangle_ranges.is_empty() {
                return None;
            }
            let region = asset
                .regions
                .iter()
                .find(|region| region.region_id == mapping.region_id);
            let label = body_labels
                .get(mapping.region_id.as_str())
                .cloned()
                .or_else(|| region.map(|region| region.name.clone()));
            Some(runmat_plot::GeometrySceneRegion::new(
                mapping.region_id.clone(),
                label,
                region.and_then(|region| region.tag.clone()),
                triangle_ranges,
            ))
        })
        .collect()
}

#[cfg(feature = "plot-core")]
fn local_vertex_normals(positions: &[[f32; 3]], indices: &[u32]) -> Vec<[f32; 3]> {
    let mut normals = vec![[0.0, 0.0, 0.0]; positions.len()];
    for triangle in indices.chunks_exact(3) {
        let a = triangle[0] as usize;
        let b = triangle[1] as usize;
        let c = triangle[2] as usize;
        if a >= positions.len() || b >= positions.len() || c >= positions.len() {
            continue;
        }
        let normal = face_normal(positions[a], positions[b], positions[c]);
        accumulate_normal(&mut normals[a], normal);
        accumulate_normal(&mut normals[b], normal);
        accumulate_normal(&mut normals[c], normal);
    }
    normals.into_iter().map(normalize_or_default).collect()
}

/// A preview scene's feature-edge color: the CAD design scenes' edge color, or the X-ray edge
/// color when the faces are see-through.
#[cfg(feature = "plot-core")]
pub(crate) fn preview_feature_edge_color(xray: bool) -> [f32; 4] {
    if xray {
        CAD_XRAY_FEATURE_EDGE_COLOR.to_array()
    } else {
        CAD_FEATURE_EDGE_COLOR.to_array()
    }
}

/// A triangle's unit normal, independent of its size: a part in metres has triangles whose
/// cross product is far below f32 epsilon, and those still get their true direction. Only a
/// degenerate triangle falls back to +Z.
#[cfg(feature = "plot-core")]
fn face_normal(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> [f32; 3] {
    let ab = [0, 1, 2].map(|k| f64::from(b[k]) - f64::from(a[k]));
    let ac = [0, 1, 2].map(|k| f64::from(c[k]) - f64::from(a[k]));
    let cross = [
        ab[1] * ac[2] - ab[2] * ac[1],
        ab[2] * ac[0] - ab[0] * ac[2],
        ab[0] * ac[1] - ab[1] * ac[0],
    ];
    let length = (cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2]).sqrt();
    if !length.is_finite() || length <= f64::MIN_POSITIVE {
        return [0.0, 0.0, 1.0];
    }
    cross.map(|value| (value / length) as f32)
}

#[cfg(feature = "plot-core")]
fn accumulate_normal(target: &mut [f32; 3], normal: [f32; 3]) {
    target[0] += normal[0];
    target[1] += normal[1];
    target[2] += normal[2];
}

#[cfg(feature = "plot-core")]
fn normalize_or_default(value: [f32; 3]) -> [f32; 3] {
    let length_squared = value[0] * value[0] + value[1] * value[1] + value[2] * value[2];
    if length_squared <= f32::EPSILON || !length_squared.is_finite() {
        return [0.0, 0.0, 1.0];
    }
    let inv_length = length_squared.sqrt().recip();
    [
        value[0] * inv_length,
        value[1] * inv_length,
        value[2] * inv_length,
    ]
}

#[cfg(feature = "plot-core")]
fn f64_to_f32_coordinate(value: f64) -> Result<f32, String> {
    if !value.is_finite() {
        return Err("geometry preview mesh contains a non-finite coordinate".to_string());
    }
    if value < f32::MIN as f64 || value > f32::MAX as f64 {
        return Err("geometry preview mesh coordinate exceeds f32 render range".to_string());
    }
    Ok(value as f32)
}

#[cfg(feature = "plot-core")]
fn preview_mesh_color(index: usize) -> glam::Vec4 {
    const PALETTE: [[f32; 4]; 6] = [
        [0.18, 0.48, 0.86, 1.0],
        [0.13, 0.62, 0.44, 1.0],
        [0.84, 0.43, 0.18, 1.0],
        [0.57, 0.38, 0.77, 1.0],
        [0.73, 0.62, 0.18, 1.0],
        [0.20, 0.62, 0.75, 1.0],
    ];
    glam::Vec4::from_array(PALETTE[index % PALETTE.len()])
}

fn format_name(format: GeometryFormat) -> &'static str {
    match format {
        runmat_geometry_io::GeometryFormat::Stl => "stl",
        runmat_geometry_io::GeometryFormat::Step => "step",
        runmat_geometry_io::GeometryFormat::Iges => "iges",
        runmat_geometry_io::GeometryFormat::Brep => "brep",
        runmat_geometry_io::GeometryFormat::Obj => "obj",
        runmat_geometry_io::GeometryFormat::Ply => "ply",
        runmat_geometry_io::GeometryFormat::Gltf => "gltf",
        runmat_geometry_io::GeometryFormat::Unknown => "unknown",
    }
}

fn map_geometry_load_error(
    path: &str,
    error: GeometryImportError,
    context: &OperationContext,
) -> OperationErrorEnvelope {
    let (error_code, error_type, retryable) = match &error {
        GeometryImportError::UnsupportedFormat => (
            "RM.GEOMETRY.LOAD.FORMAT_UNSUPPORTED",
            OperationErrorType::Input,
            false,
        ),
        GeometryImportError::ParseFailed(_) => (
            "RM.GEOMETRY.LOAD.PARSE_FAILED",
            OperationErrorType::Validation,
            false,
        ),
        GeometryImportError::CapacityExceeded { .. } => (
            "RM.GEOMETRY.LOAD.CAPACITY_LIMIT_EXCEEDED",
            OperationErrorType::Capacity,
            false,
        ),
        GeometryImportError::ExactRepresentationCapacityExceeded { .. } => (
            "RM.GEOMETRY.LOAD.EXACT_REPRESENTATION_LIMIT_EXCEEDED",
            OperationErrorType::Capacity,
            false,
        ),
        GeometryImportError::ExactEntityCapacityExceeded { .. } => (
            "RM.GEOMETRY.LOAD.EXACT_ENTITY_LIMIT_EXCEEDED",
            OperationErrorType::Capacity,
            false,
        ),
        GeometryImportError::ExactValidationBudgetExceeded(_) => (
            "RM.GEOMETRY.LOAD.EXACT_VALIDATION_BUDGET_EXCEEDED",
            OperationErrorType::Capacity,
            false,
        ),
        GeometryImportError::HealingLimitExceeded { .. } => (
            "RM.GEOMETRY.LOAD.HEALING_LIMIT_EXCEEDED",
            OperationErrorType::Validation,
            false,
        ),
        GeometryImportError::RevisionConflict { .. } => (
            "RM.GEOMETRY.LOAD.REVISION_CONFLICT",
            OperationErrorType::Validation,
            false,
        ),
        GeometryImportError::InvalidGeometry(_) => (
            "RM.GEOMETRY.LOAD.INVALID_GEOMETRY",
            OperationErrorType::Validation,
            false,
        ),
        GeometryImportError::InvalidOptions(_) => (
            "RM.GEOMETRY.LOAD.INVALID_OPTIONS",
            OperationErrorType::Input,
            false,
        ),
        GeometryImportError::UnresolvedUnits(_) => (
            "RM.GEOMETRY.LOAD.UNITS_UNRESOLVED",
            OperationErrorType::Input,
            false,
        ),
        GeometryImportError::BackendUnavailable(_) => (
            "RM.GEOMETRY.LOAD.BACKEND_UNAVAILABLE",
            OperationErrorType::Backend,
            false,
        ),
        GeometryImportError::Cancelled => (
            "RM.GEOMETRY.LOAD.CANCELLED",
            OperationErrorType::Cancelled,
            false,
        ),
        GeometryImportError::ExternalReferences => (
            "RM.GEOMETRY.LOAD.EXTERNAL_REFERENCES_REFUSED",
            OperationErrorType::Input,
            false,
        ),
    };
    operation_error(
        GEOMETRY_LOAD_OPERATION,
        GEOMETRY_LOAD_OP_VERSION,
        context,
        OperationErrorSpec {
            error_code,
            error_type,
            retryable,
            severity: OperationErrorSeverity::Error,
        },
        error.to_string(),
        BTreeMap::from([("path".to_string(), path.to_string())]),
    )
}

fn map_geometry_query_error(
    region_id: &str,
    error: QueryError,
    context: &OperationContext,
) -> OperationErrorEnvelope {
    match error {
        QueryError::RegionNotFound => operation_error(
            GEOMETRY_QUERY_ENTITIES_OPERATION,
            GEOMETRY_QUERY_ENTITIES_OP_VERSION,
            context,
            OperationErrorSpec {
                error_code: "RM.GEOMETRY.QUERY_ENTITIES.REGION_NOT_FOUND",
                error_type: OperationErrorType::Validation,
                retryable: false,
                severity: OperationErrorSeverity::Error,
            },
            format!("region '{region_id}' does not exist"),
            BTreeMap::from([("region_id".to_string(), region_id.to_string())]),
        ),
    }
}

#[cfg(test)]
mod tests;

#[cfg(all(test, feature = "plot-core"))]
mod preview_scene_tests;

#[cfg(all(test, feature = "plot-core", feature = "occt-native"))]
mod section_cap_tests;
