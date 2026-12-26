use crate::{
    import::{GeometryImportContext, GeometryImportError, GeometryImportOptions},
    sniff::GeometryFormat,
};
use runmat_geometry_core::{AssemblyNode, CadRegionOwnership};
#[cfg(any(
    all(
        any(not(target_arch = "wasm32"), target_os = "emscripten"),
        feature = "occt-native"
    ),
    all(target_arch = "wasm32", feature = "occt-wasm-host")
))]
use runmat_geometry_core::{
    CadColorEvidence, CadLabelRef, CadPhysicalMaterialEvidence, CadSemanticKind,
};
#[cfg(any(
    all(
        any(not(target_arch = "wasm32"), target_os = "emscripten"),
        feature = "occt-native"
    ),
    all(target_arch = "wasm32", feature = "occt-wasm-host")
))]
use std::collections::BTreeMap;

#[cfg(all(
    any(not(target_arch = "wasm32"), target_os = "emscripten"),
    feature = "occt-native"
))]
pub(crate) mod evaluator;
#[cfg(all(
    any(not(target_arch = "wasm32"), target_os = "emscripten"),
    feature = "occt-native"
))]
mod evaluator_bindings;
#[cfg(all(
    any(not(target_arch = "wasm32"), target_os = "emscripten"),
    feature = "occt-native"
))]
mod evaluator_mass;
#[cfg(all(
    any(not(target_arch = "wasm32"), target_os = "emscripten"),
    feature = "occt-native"
))]
mod evaluator_pcurve;
#[cfg(all(
    any(not(target_arch = "wasm32"), target_os = "emscripten"),
    feature = "occt-native"
))]
mod evaluator_surface;
#[cfg(all(
    any(not(target_arch = "wasm32"), target_os = "emscripten"),
    feature = "occt-native"
))]
mod evaluator_trim;
#[cfg(all(
    any(not(target_arch = "wasm32"), target_os = "emscripten"),
    feature = "occt-native"
))]
mod edge_tolerance_admission;
#[cfg(all(
    any(not(target_arch = "wasm32"), target_os = "emscripten"),
    feature = "occt-native"
))]
mod brep_text;
#[cfg(all(
    any(not(target_arch = "wasm32"), target_os = "emscripten"),
    feature = "occt-native"
))]
mod exact_healing_projection;
#[cfg(all(
    any(not(target_arch = "wasm32"), target_os = "emscripten"),
    feature = "occt-native"
))]
mod exact_persistent_names;
#[cfg(all(
    any(not(target_arch = "wasm32"), target_os = "emscripten"),
    feature = "occt-native"
))]
mod exact_projection;
#[cfg(all(
    any(not(target_arch = "wasm32"), target_os = "emscripten"),
    feature = "occt-native"
))]
mod exact_projection_evaluators;
#[cfg(all(
    any(not(target_arch = "wasm32"), target_os = "emscripten"),
    feature = "occt-native"
))]
mod exact_projection_identity;
#[cfg(all(
    any(not(target_arch = "wasm32"), target_os = "emscripten"),
    feature = "occt-native"
))]
mod exact_projection_interfaces;
#[cfg(all(
    any(not(target_arch = "wasm32"), target_os = "emscripten"),
    feature = "occt-native"
))]
mod exact_projection_occurrence;
#[cfg(all(
    any(not(target_arch = "wasm32"), target_os = "emscripten"),
    feature = "occt-native"
))]
pub(crate) mod feature;
#[cfg(all(
    any(not(target_arch = "wasm32"), target_os = "emscripten"),
    feature = "occt-native"
))]
mod feature_history;
#[cfg(all(test, not(target_arch = "wasm32"), feature = "occt-native"))]
mod feature_profile_tests;
#[cfg(all(test, not(target_arch = "wasm32"), feature = "occt-native"))]
mod feature_tests;
#[cfg(all(
    any(not(target_arch = "wasm32"), target_os = "emscripten"),
    feature = "occt-native"
))]
mod ffi;
#[cfg(all(
    any(not(target_arch = "wasm32"), target_os = "emscripten"),
    feature = "occt-native"
))]
mod import_validation;
/// K1: the geometry engine (`runmat-geometry-kernel` contract) on OCCT. Without the native
/// backend every operation reports `NotSupported`.
pub mod kernel;
#[cfg(all(
    any(not(target_arch = "wasm32"), target_os = "emscripten"),
    feature = "occt-kernel"
))]
mod kernel_ffi;
#[cfg(all(
    any(not(target_arch = "wasm32"), target_os = "emscripten"),
    feature = "occt-native"
))]
mod native;
#[cfg(all(target_arch = "wasm32", feature = "occt-wasm-host"))]
mod wasm;

#[cfg(all(
    any(not(target_arch = "wasm32"), target_os = "emscripten"),
    feature = "occt-native"
))]
pub(crate) fn exact_kernel_abi() -> String {
    ffi::bridge::exact_kernel_abi()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum OcctCadFormat {
    Step,
    Iges,
    Brep,
}

impl OcctCadFormat {
    pub(crate) fn from_geometry_format(format: GeometryFormat) -> Option<Self> {
        match format {
            GeometryFormat::Step => Some(Self::Step),
            GeometryFormat::Iges => Some(Self::Iges),
            GeometryFormat::Brep => Some(Self::Brep),
            _ => None,
        }
    }

    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Step => "step",
            Self::Iges => "iges",
            Self::Brep => "brep",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct OcctCadFace {
    pub face_id: u64,
    pub name: String,
    pub ownership: Option<CadRegionOwnership>,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct OcctCadTopology {
    pub backend: String,
    pub format_name: String,
    pub truncated: bool,
    pub triangle_budget: Option<u64>,
    pub vertices: Vec<[f64; 3]>,
    pub triangles: Vec<[u32; 3]>,
    pub triangle_face_ids: Vec<u64>,
    pub faces: Vec<OcctCadFace>,
    pub face_evaluation_samples: Vec<OcctRawFaceEvaluationSample>,
    pub assembly: Option<AssemblyNode>,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct OcctCadPreviewSessionStart {
    pub session_id: u64,
    pub face_count: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct OcctCadPreviewSessionChunk {
    pub session_id: u64,
    pub done: bool,
    pub face_cursor: u64,
    pub face_count: u64,
    pub topology: OcctCadTopology,
}

#[cfg(any(
    all(
        any(not(target_arch = "wasm32"), target_os = "emscripten"),
        feature = "occt-native"
    ),
    all(target_arch = "wasm32", feature = "occt-wasm-host")
))]
pub(crate) struct OcctRawTopology {
    pub backend: String,
    pub format_name: String,
    pub truncated: bool,
    pub triangle_budget: u64,
    pub vertices: Vec<f64>,
    pub triangles: Vec<u32>,
    pub triangle_face_ids: Vec<u64>,
    pub face_ids: Vec<u64>,
    pub face_names: Vec<String>,
    pub face_semantics: Vec<OcctRawFaceSemantic>,
    pub face_evaluation_samples: Vec<OcctRawFaceEvaluationSample>,
    pub assembly_nodes: Vec<OcctRawAssemblyNode>,
    pub warnings: Vec<String>,
}

#[cfg(any(
    all(
        any(not(target_arch = "wasm32"), target_os = "emscripten"),
        feature = "occt-native"
    ),
    all(target_arch = "wasm32", feature = "occt-wasm-host")
))]
pub(crate) struct OcctRawFaceSemantic {
    pub face_id: u64,
    pub label_entry: String,
    pub label_name: String,
    pub label_kind: String,
    pub owner_entries: Vec<String>,
    pub owner_names: Vec<String>,
    pub owner_kinds: Vec<String>,
    pub layer_names: Vec<String>,
    pub color_type: String,
    pub color_hex_rgba: String,
    pub material_label_entry: String,
    pub material_name: String,
    pub material_description: String,
    pub material_density: String,
    pub material_density_name: String,
    pub material_density_value_type: String,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct OcctRawFaceEvaluationSample {
    pub face_id: u64,
    pub u: f64,
    pub v: f64,
    pub point_m: [f64; 3],
    pub unit_normal: [f64; 3],
    pub projection_error_m: f64,
}

#[cfg(any(
    all(
        any(not(target_arch = "wasm32"), target_os = "emscripten"),
        feature = "occt-native"
    ),
    all(target_arch = "wasm32", feature = "occt-wasm-host")
))]
pub(crate) struct OcctRawAssemblyNode {
    pub node_id: String,
    pub parent_node_id: String,
    pub label: String,
}

#[cfg(all(
    any(not(target_arch = "wasm32"), target_os = "emscripten"),
    feature = "occt-native"
))]
pub(crate) fn native_cad_backend_was_used() -> bool {
    native::native_cad_backend_was_used()
}

#[cfg(all(
    any(not(target_arch = "wasm32"), target_os = "emscripten"),
    feature = "occt-native"
))]
pub(crate) fn import_cad_topology(
    path: &str,
    bytes: &[u8],
    format: OcctCadFormat,
    options: &GeometryImportOptions,
    context: &GeometryImportContext,
) -> Result<Option<OcctCadTopology>, GeometryImportError> {
    native::import_cad_topology(path, bytes, format, options, context).map(Some)
}

#[cfg(all(
    any(not(target_arch = "wasm32"), target_os = "emscripten"),
    feature = "occt-native"
))]
pub(crate) fn import_exact_cad_shape(
    path: &str,
    bytes: &[u8],
    format: OcctCadFormat,
    options: &crate::exact::ExactCadImportOptions,
    context: &GeometryImportContext,
) -> Result<crate::exact::ImportedExactCad, GeometryImportError> {
    native::import_exact_cad_shape(path, bytes, format, options, context)
}

#[cfg(all(
    target_arch = "wasm32",
    feature = "occt-wasm-host",
    not(feature = "occt-native")
))]
pub(crate) use wasm::{import_exact_cad_shape, import_geometry_host};

#[cfg(not(any(
    all(
        any(not(target_arch = "wasm32"), target_os = "emscripten"),
        feature = "occt-native"
    ),
    all(target_arch = "wasm32", feature = "occt-wasm-host")
)))]
pub(crate) fn import_exact_cad_shape(
    path: &str,
    bytes: &[u8],
    format: OcctCadFormat,
    options: &crate::exact::ExactCadImportOptions,
    context: &GeometryImportContext,
) -> Result<crate::exact::ImportedExactCad, GeometryImportError> {
    let _ = (path, bytes, format, options, context);
    Err(GeometryImportError::BackendUnavailable(
        "exact CAD import requires a native OCCT host".into(),
    ))
}

#[cfg(all(target_arch = "wasm32", feature = "occt-wasm-host"))]
pub(crate) fn import_cad_topology(
    path: &str,
    bytes: &[u8],
    format: OcctCadFormat,
    options: &GeometryImportOptions,
    context: &GeometryImportContext,
) -> Result<Option<OcctCadTopology>, GeometryImportError> {
    wasm::import_cad_topology(path, bytes, format, options, context).map(Some)
}

#[cfg(not(any(
    all(
        any(not(target_arch = "wasm32"), target_os = "emscripten"),
        feature = "occt-native"
    ),
    all(target_arch = "wasm32", feature = "occt-wasm-host")
)))]
pub(crate) fn import_cad_topology(
    path: &str,
    bytes: &[u8],
    format: OcctCadFormat,
    options: &GeometryImportOptions,
    context: &GeometryImportContext,
) -> Result<Option<OcctCadTopology>, GeometryImportError> {
    let _ = (path, bytes, format, options, context);
    Ok(None)
}

#[cfg(all(
    any(not(target_arch = "wasm32"), target_os = "emscripten"),
    feature = "occt-native"
))]
pub(crate) fn start_cad_preview_session(
    path: &str,
    bytes: &[u8],
    format: OcctCadFormat,
    options: &GeometryImportOptions,
    context: &GeometryImportContext,
) -> Result<OcctCadPreviewSessionStart, GeometryImportError> {
    native::start_cad_preview_session(path, bytes, format, options, context)
}

#[cfg(all(
    any(not(target_arch = "wasm32"), target_os = "emscripten"),
    feature = "occt-native"
))]
pub(crate) fn read_cad_preview_session_chunk(
    session_id: u64,
    target_triangles: u64,
    max_faces: u64,
    options: &GeometryImportOptions,
    context: &GeometryImportContext,
) -> Result<OcctCadPreviewSessionChunk, GeometryImportError> {
    native::read_cad_preview_session_chunk(
        session_id,
        target_triangles,
        max_faces,
        options,
        context,
    )
}

#[cfg(all(
    any(not(target_arch = "wasm32"), target_os = "emscripten"),
    feature = "occt-native"
))]
pub(crate) fn close_cad_preview_session(session_id: u64) {
    native::close_cad_preview_session(session_id);
}

#[cfg(all(target_arch = "wasm32", feature = "occt-wasm-host"))]
pub(crate) fn start_cad_preview_session(
    path: &str,
    bytes: &[u8],
    format: OcctCadFormat,
    options: &GeometryImportOptions,
    context: &GeometryImportContext,
) -> Result<OcctCadPreviewSessionStart, GeometryImportError> {
    let _ = (path, bytes, format, options, context);
    Err(GeometryImportError::BackendUnavailable(
        "persistent OCCT preview sessions are not available in the wasm sidecar yet".to_string(),
    ))
}

#[cfg(all(target_arch = "wasm32", feature = "occt-wasm-host"))]
pub(crate) fn read_cad_preview_session_chunk(
    session_id: u64,
    target_triangles: u64,
    max_faces: u64,
    options: &GeometryImportOptions,
    context: &GeometryImportContext,
) -> Result<OcctCadPreviewSessionChunk, GeometryImportError> {
    let _ = (session_id, target_triangles, max_faces, options, context);
    Err(GeometryImportError::BackendUnavailable(
        "persistent OCCT preview sessions are not available in the wasm sidecar yet".to_string(),
    ))
}

#[cfg(all(target_arch = "wasm32", feature = "occt-wasm-host"))]
pub(crate) fn close_cad_preview_session(_session_id: u64) {}

#[cfg(not(any(
    all(
        any(not(target_arch = "wasm32"), target_os = "emscripten"),
        feature = "occt-native"
    ),
    all(target_arch = "wasm32", feature = "occt-wasm-host")
)))]
pub(crate) fn start_cad_preview_session(
    path: &str,
    bytes: &[u8],
    format: OcctCadFormat,
    options: &GeometryImportOptions,
    context: &GeometryImportContext,
) -> Result<OcctCadPreviewSessionStart, GeometryImportError> {
    let _ = (path, bytes, format, options, context);
    Err(GeometryImportError::BackendUnavailable(
        "OCCT CAD preview sessions require the occt-native feature".to_string(),
    ))
}

#[cfg(not(any(
    all(
        any(not(target_arch = "wasm32"), target_os = "emscripten"),
        feature = "occt-native"
    ),
    all(target_arch = "wasm32", feature = "occt-wasm-host")
)))]
pub(crate) fn read_cad_preview_session_chunk(
    session_id: u64,
    target_triangles: u64,
    max_faces: u64,
    options: &GeometryImportOptions,
    context: &GeometryImportContext,
) -> Result<OcctCadPreviewSessionChunk, GeometryImportError> {
    let _ = (session_id, target_triangles, max_faces, options, context);
    Err(GeometryImportError::BackendUnavailable(
        "OCCT CAD preview sessions require the occt-native feature".to_string(),
    ))
}

#[cfg(not(any(
    all(
        any(not(target_arch = "wasm32"), target_os = "emscripten"),
        feature = "occt-native"
    ),
    all(target_arch = "wasm32", feature = "occt-wasm-host")
)))]
pub(crate) fn close_cad_preview_session(_session_id: u64) {}

#[cfg(any(
    all(
        any(not(target_arch = "wasm32"), target_os = "emscripten"),
        feature = "occt-native"
    ),
    all(target_arch = "wasm32", feature = "occt-wasm-host")
))]
pub(crate) fn topology_from_raw(
    payload: OcctRawTopology,
    options: &GeometryImportOptions,
    context: &GeometryImportContext,
) -> Result<OcctCadTopology, GeometryImportError> {
    context.check_cancelled()?;
    if !payload.vertices.len().is_multiple_of(3) {
        return Err(GeometryImportError::ParseFailed(
            "OCCT backend returned a vertex buffer whose length is not divisible by 3".to_string(),
        ));
    }
    if !payload.triangles.len().is_multiple_of(3) {
        return Err(GeometryImportError::ParseFailed(
            "OCCT backend returned an index buffer whose length is not divisible by 3".to_string(),
        ));
    }

    let triangle_count = payload.triangles.len() / 3;
    if payload.triangle_face_ids.len() != triangle_count {
        return Err(GeometryImportError::ParseFailed(format!(
            "OCCT backend returned {} face ids for {triangle_count} triangles",
            payload.triangle_face_ids.len()
        )));
    }

    crate::import::capacity_guard(triangle_count as u64, options)?;

    let vertices = payload
        .vertices
        .chunks_exact(3)
        .enumerate()
        .map(|(index, chunk)| {
            crate::import::check_cancelled_periodic(context, index)?;
            Ok([chunk[0], chunk[1], chunk[2]])
        })
        .collect::<Result<Vec<_>, GeometryImportError>>()?;

    context.check_cancelled()?;
    if vertices
        .iter()
        .flatten()
        .any(|coordinate| !coordinate.is_finite())
    {
        return Err(GeometryImportError::ParseFailed(
            "OCCT backend returned a non-finite vertex coordinate".to_string(),
        ));
    }

    let triangles = payload
        .triangles
        .chunks_exact(3)
        .enumerate()
        .map(|(index, chunk)| {
            crate::import::check_cancelled_periodic(context, index)?;
            Ok([chunk[0], chunk[1], chunk[2]])
        })
        .collect::<Result<Vec<_>, GeometryImportError>>()?;
    let vertex_count = vertices.len();
    if triangles
        .iter()
        .flatten()
        .any(|index| *index as usize >= vertex_count)
    {
        return Err(GeometryImportError::ParseFailed(
            "OCCT backend returned a triangle index outside the vertex buffer".to_string(),
        ));
    }

    context.check_cancelled()?;
    let ownership_by_face_id = face_ownership_by_id(payload.face_semantics, context)?;
    let faces = payload
        .face_ids
        .iter()
        .enumerate()
        .map(|(index, face_id)| {
            crate::import::check_cancelled_periodic(context, index)?;
            let fallback = format!("Face {}", index + 1);
            Ok(OcctCadFace {
                face_id: *face_id,
                name: payload
                    .face_names
                    .get(index)
                    .filter(|name| !name.trim().is_empty())
                    .cloned()
                    .unwrap_or(fallback),
                ownership: ownership_by_face_id.get(face_id).cloned(),
            })
        })
        .collect::<Result<Vec<_>, GeometryImportError>>()?;
    let assembly = build_assembly(payload.assembly_nodes, context)?;

    Ok(OcctCadTopology {
        backend: payload.backend,
        format_name: payload.format_name,
        truncated: payload.truncated,
        triangle_budget: payload.truncated.then_some(payload.triangle_budget),
        vertices,
        triangles,
        triangle_face_ids: payload.triangle_face_ids,
        face_evaluation_samples: payload.face_evaluation_samples,
        faces,
        assembly,
        warnings: payload.warnings,
    })
}

#[cfg(any(
    all(
        any(not(target_arch = "wasm32"), target_os = "emscripten"),
        feature = "occt-native"
    ),
    all(target_arch = "wasm32", feature = "occt-wasm-host")
))]
fn face_ownership_by_id(
    rows: Vec<OcctRawFaceSemantic>,
    context: &GeometryImportContext,
) -> Result<BTreeMap<u64, CadRegionOwnership>, GeometryImportError> {
    let mut ownership = BTreeMap::new();
    for (index, row) in rows.into_iter().enumerate() {
        crate::import::check_cancelled_periodic(context, index)?;
        if row.owner_entries.len() != row.owner_names.len()
            || row.owner_entries.len() != row.owner_kinds.len()
        {
            return Err(GeometryImportError::ParseFailed(
                "OCCT backend returned inconsistent CAD owner path arrays".to_string(),
            ));
        }

        let label = cad_label_ref(row.label_entry, row.label_name, row.label_kind);
        let owner_path = row
            .owner_entries
            .into_iter()
            .zip(row.owner_names)
            .zip(row.owner_kinds)
            .filter_map(|((entry, name), kind)| cad_label_ref(entry, name, kind))
            .collect();
        let color = (!row.color_hex_rgba.trim().is_empty()).then(|| CadColorEvidence {
            source: "occt_xcaf".to_string(),
            color_type: row.color_type,
            hex_rgba: row.color_hex_rgba,
        });
        let material =
            (!row.material_name.trim().is_empty()).then(|| CadPhysicalMaterialEvidence {
                label_entry: row.material_label_entry,
                name: row.material_name,
                description: non_empty(row.material_description),
                density: non_empty(row.material_density),
                density_name: non_empty(row.material_density_name),
                density_value_type: non_empty(row.material_density_value_type),
            });

        let entry = CadRegionOwnership {
            face_id: Some(row.face_id),
            curve_id: None,
            label,
            owner_path,
            layers: row.layer_names.into_iter().filter_map(non_empty).collect(),
            color,
            material,
        };
        ownership.insert(row.face_id, entry);
    }
    Ok(ownership)
}

#[cfg(any(
    all(
        any(not(target_arch = "wasm32"), target_os = "emscripten"),
        feature = "occt-native"
    ),
    all(target_arch = "wasm32", feature = "occt-wasm-host")
))]
fn cad_label_ref(entry: String, name: String, kind: String) -> Option<CadLabelRef> {
    let label_entry = non_empty(entry)?;
    Some(CadLabelRef {
        label_entry,
        name: non_empty(name).unwrap_or_default(),
        kind: parse_cad_kind(&kind),
    })
}

#[cfg(any(
    all(
        any(not(target_arch = "wasm32"), target_os = "emscripten"),
        feature = "occt-native"
    ),
    all(target_arch = "wasm32", feature = "occt-wasm-host")
))]
fn parse_cad_kind(kind: &str) -> CadSemanticKind {
    match kind {
        "assembly" => CadSemanticKind::Assembly,
        "component" => CadSemanticKind::Component,
        "reference" => CadSemanticKind::Reference,
        "body" => CadSemanticKind::Body,
        "compound" => CadSemanticKind::Compound,
        "face" => CadSemanticKind::Face,
        "subshape" => CadSemanticKind::Subshape,
        "layer" => CadSemanticKind::Layer,
        "color" => CadSemanticKind::Color,
        "material" => CadSemanticKind::Material,
        "shape" => CadSemanticKind::Shape,
        _ => CadSemanticKind::Unknown,
    }
}

#[cfg(any(
    all(
        any(not(target_arch = "wasm32"), target_os = "emscripten"),
        feature = "occt-native"
    ),
    all(target_arch = "wasm32", feature = "occt-wasm-host")
))]
fn build_assembly(
    rows: Vec<OcctRawAssemblyNode>,
    context: &GeometryImportContext,
) -> Result<Option<AssemblyNode>, GeometryImportError> {
    if rows.is_empty() {
        return Ok(None);
    }

    let mut by_parent = BTreeMap::<String, Vec<OcctRawAssemblyNode>>::new();
    for (index, row) in rows.into_iter().enumerate() {
        crate::import::check_cancelled_periodic(context, index)?;
        by_parent
            .entry(row.parent_node_id.clone())
            .or_default()
            .push(row);
    }
    for children in by_parent.values_mut() {
        children.sort_by(|left, right| left.node_id.cmp(&right.node_id));
    }

    let mut roots = build_assembly_children("", &mut by_parent, 0, context)?;
    if roots.len() == 1 {
        Ok(roots.pop())
    } else {
        Ok(Some(AssemblyNode {
            node_id: "assembly_root".to_string(),
            label: "CAD Assembly".to_string(),
            children: roots,
        }))
    }
}

#[cfg(any(
    all(
        any(not(target_arch = "wasm32"), target_os = "emscripten"),
        feature = "occt-native"
    ),
    all(target_arch = "wasm32", feature = "occt-wasm-host")
))]
fn build_assembly_children(
    parent: &str,
    by_parent: &mut BTreeMap<String, Vec<OcctRawAssemblyNode>>,
    depth: usize,
    context: &GeometryImportContext,
) -> Result<Vec<AssemblyNode>, GeometryImportError> {
    if depth > 256 {
        return Err(GeometryImportError::ParseFailed(
            "OCCT backend returned an assembly tree deeper than 256 levels".to_string(),
        ));
    }

    let Some(rows) = by_parent.remove(parent) else {
        return Ok(Vec::new());
    };
    rows.into_iter()
        .enumerate()
        .map(|(index, row)| {
            crate::import::check_cancelled_periodic(context, index)?;
            let children = build_assembly_children(&row.node_id, by_parent, depth + 1, context)?;
            Ok(AssemblyNode {
                node_id: row.node_id,
                label: if row.label.trim().is_empty() {
                    "Unnamed CAD Node".to_string()
                } else {
                    row.label
                },
                children,
            })
        })
        .collect()
}

#[cfg(any(
    all(
        any(not(target_arch = "wasm32"), target_os = "emscripten"),
        feature = "occt-native"
    ),
    all(target_arch = "wasm32", feature = "occt-wasm-host")
))]
fn non_empty(value: String) -> Option<String> {
    let trimmed = value.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_string())
}
