//! Build a view from the persisted solver topology and one paged result field.
//! The view is disposable; the run artifacts remain the source of truth.

use super::render_tiles::{RenderViewSelection, MAX_TRIANGLES_PER_TILE};
use super::{
    analysis_field_page_by_run_id_op, operations::analysis_field_values_by_run_id_op, second_side,
    storage, AnalysisFieldLocation, AnalysisFieldPageValues, AnalysisFieldRequestOptions,
    AnalysisFieldSelection, AnalysisRenderTopology, AnalysisResultsComponent,
};
use crate::analysis::operations::ShownComponent;
use crate::operations::OperationContext;
use glam::{Vec3, Vec4};
use runmat_analysis_fea::results::field::RecoveredFieldSample;
use runmat_plot::core::{AlphaMode, DrawCall, Material, PipelineType, RenderData, Vertex};
use runmat_plot::geometry_scene::{
    GeometrySceneCompleteness, GeometrySceneOverlay, GeometrySceneScalarLegend,
};
use runmat_plot::{GeometryScene, GeometrySceneChunk};
use std::cell::RefCell;
use std::collections::{HashMap, HashSet, VecDeque};

// Any read of a field loads and checks the whole stored blocks it lies in, so the view reads one
// block (4 MiB, 524,288 values) at a time.
const FIELD_PAGE_VALUES: usize =
    runmat_analysis_fea::execution::DEFAULT_ANALYSIS_CHUNK_BYTES / std::mem::size_of::<f64>();
// 2 × 524,288 f64 values cap each view's decoded field cache at 8 MiB.
const FIELD_CACHE_PAGES: usize = 2;

struct FieldData {
    location: AnalysisFieldLocation,
    components: usize,
    value_count: usize,
    values: FieldValues,
    /// The value sets the drawn surface reads, by their first value: see [`FieldData::hold`].
    held: RefCell<HashMap<usize, Vec<f64>>>,
    /// The first value of each read that wasn't held, in order.
    #[cfg(test)]
    reads: RefCell<Vec<usize>>,
    /// The component drawn: it colors the surface and gives the legend its name and range.
    shown: ShownComponent,
    label: String,
    unit: String,
    /// A mode shape's zero-based `Mode` ordinal; its amplitude is a normalization, not metres.
    mode: Option<usize>,
    /// The second side's values, of a run whose joints have a temperature on each side.
    second_side: Option<Box<FieldData>>,
    /// A nodal displacement (or displacement mode shape) that can displace the drawn shape.
    deforms: bool,
    /// The stored values are complex; the pages held here are their amplitudes.
    complex: bool,
    /// The frequency of the values, in a frequency study.
    frequency_hz: Option<f64>,
}

enum FieldValues {
    Paged {
        run_id: String,
        selection: AnalysisFieldSelection,
        cache: RefCell<FieldPageCache>,
    },
    #[cfg(test)]
    Inline(Vec<f64>),
}

#[derive(Default)]
struct FieldPageCache {
    pages: HashMap<usize, Vec<f64>>,
    order: VecDeque<usize>,
}

impl FieldData {
    /// Read the value sets numbered `sets` once, in stored order, and keep them. The surface
    /// visits its elements and nodes in drawing order, which jumps between the pages of a fine
    /// mesh: a field with more pages than the cache keeps would read them again and again.
    fn hold(&self, mut sets: Vec<usize>) -> Result<(), String> {
        sets.sort_unstable();
        sets.dedup();
        for set in sets {
            let start = set
                .checked_mul(self.components)
                .ok_or("field index overflow")?;
            if !self.held.borrow().contains_key(&start) {
                let values = self.range(start, self.components)?;
                self.held.borrow_mut().insert(start, values);
            }
        }
        Ok(())
    }

    /// [`FieldData::hold`] for the first and the second side of a joint, each with its own sets.
    fn hold_sides(&self, [first, second]: [Vec<usize>; 2]) -> Result<(), String> {
        self.hold(first)?;
        match &self.second_side {
            Some(side) => side.hold(second),
            None => Ok(()),
        }
    }

    fn range(&self, start: usize, len: usize) -> Result<Vec<f64>, String> {
        if len == self.components {
            if let Some(values) = self.held.borrow().get(&start) {
                return Ok(values.clone());
            }
        }
        #[cfg(test)]
        self.reads.borrow_mut().push(start);
        let end = start.checked_add(len).ok_or("field range overflow")?;
        if end > self.value_count {
            return Err(format!(
                "field '{}' is missing values {start}..{end}",
                self.label
            ));
        }
        match &self.values {
            #[cfg(test)]
            FieldValues::Inline(values) => Ok(values[start..end].to_vec()),
            FieldValues::Paged {
                run_id,
                selection,
                cache,
            } => {
                let mut result = Vec::with_capacity(len);
                let mut cursor = start;
                while cursor < end {
                    let page_start = cursor / FIELD_PAGE_VALUES * FIELD_PAGE_VALUES;
                    let mut cache = cache.borrow_mut();
                    if !cache.pages.contains_key(&page_start) {
                        let page = load_field_page(run_id, selection, page_start)?;
                        if page.offset != page_start
                            || page.count != FIELD_PAGE_VALUES.min(self.value_count - page_start)
                        {
                            return Err(format!("field '{}' page is incomplete", self.label));
                        }
                        let values = page_real_values(page.values);
                        if values.len() != page.count {
                            return Err(format!("field '{}' page has invalid length", self.label));
                        }
                        if cache.pages.len() == FIELD_CACHE_PAGES {
                            if let Some(oldest) = cache.order.pop_front() {
                                cache.pages.remove(&oldest);
                            }
                        }
                        cache.order.push_back(page_start);
                        cache.pages.insert(page_start, values);
                    }
                    let page = cache.pages.get(&page_start).expect("page just loaded");
                    let from = cursor - page_start;
                    let count = (end - cursor).min(page.len() - from);
                    if count == 0 {
                        return Err(format!("field '{}' page made no progress", self.label));
                    }
                    result.extend_from_slice(&page[from..from + count]);
                    cursor += count;
                }
                Ok(result)
            }
        }
    }

    #[cfg(test)]
    fn inline(
        location: AnalysisFieldLocation,
        components: usize,
        values: Vec<f64>,
        label: &str,
        unit: &str,
    ) -> Self {
        Self {
            location,
            components,
            value_count: values.len(),
            held: RefCell::default(),
            reads: RefCell::default(),
            shown: {
                use runmat_analysis_core::ObservationQuantity as Quantity;
                let quantity = match components {
                    1 => Quantity::VonMisesStress,
                    3 => Quantity::Displacement,
                    _ => Quantity::Stress,
                };
                ShownComponent::component(quantity, components, None, None).unwrap()
            },
            values: FieldValues::Inline(values),
            label: label.into(),
            unit: unit.into(),
            mode: None,
            second_side: None,
            deforms: location == AnalysisFieldLocation::Node && components == 3,
            complex: false,
            frequency_hz: None,
        }
    }

    /// The same values shown as `shown`.
    #[cfg(test)]
    fn showing(mut self, shown: ShownComponent) -> Self {
        self.shown = shown;
        self
    }

    /// The same values as a published mode shape (arbitrary normalization).
    #[cfg(test)]
    fn mode_shape(mut self) -> Self {
        self.mode = Some(0);
        self
    }
}

fn load_field_page(
    run_id: &str,
    selection: &AnalysisFieldSelection,
    offset: usize,
) -> Result<super::AnalysisFieldPageResult, String> {
    analysis_field_values_by_run_id_op(
        run_id,
        selection.clone(),
        AnalysisFieldRequestOptions {
            offset: Some(offset),
            limit: Some(FIELD_PAGE_VALUES),
        },
        OperationContext::new(None, None),
    )
    .map(|result| result.data)
    .map_err(|error| format!("{}: {}", error.error_code, error.message))
}

/// The descriptor of a run's field, read with one of its values rather than a page of them.
fn load_field_descriptor(
    run_id: &str,
    selection: &AnalysisFieldSelection,
) -> Option<super::AnalysisFieldDescriptor> {
    analysis_field_page_by_run_id_op(
        run_id,
        selection.clone(),
        AnalysisFieldRequestOptions {
            offset: Some(0),
            limit: Some(1),
        },
        OperationContext::new(None, None),
    )
    .ok()
    .map(|result| result.data.descriptor)
}

fn page_real_values(values: AnalysisFieldPageValues) -> Vec<f64> {
    match values {
        AnalysisFieldPageValues::Real(values) => values,
        AnalysisFieldPageValues::ComplexInterleaved(values) => values
            .chunks_exact(2)
            .map(|pair| pair[0].hypot(pair[1]))
            .collect(),
    }
}

mod bodies;
mod component_range;
mod deformation;
pub mod extrema;
pub mod legend;
pub mod regions;
mod stats;
use stats::SceneStats;
mod approximation;
pub use approximation::SurfaceApproximation;
mod scene_error;
mod view;
pub mod volume;
pub use scene_error::{FieldSceneError, RENDER_TOPOLOGY_MISSING_CODE};
pub use view::build_scene_view;

/// How [`build_scene`] draws the body's shape: `mode` is `"undeformed"`, `"true"` or
/// `"exaggerated"`, `exaggeration` is the displacement factor (finite, 0 to 100) on the study's
/// fixed `deformation` scale when it sets one (else on the automatic scale), and
/// `show_undeformed_outline` overlays the undeformed outline.
#[derive(Clone, Copy, Debug)]
pub struct SceneShape<'a> {
    pub mode: &'a str,
    pub exaggeration: f64,
    pub deformation: Option<f64>,
    pub show_undeformed_outline: bool,
}

/// Build one complete view of a run: `field` colors the surface and `deformation`, a nodal
/// vector field of the same run, displaces it. Both are explicit selections of published
/// fields (with their sample), so the caller decides from the field descriptors.
///
/// `solver_mesh` is the run's canonical solver mesh artifact: a run without render tiles
/// (frequency-sampled runs) is drawn from its boundary, the projection the tiles store.
///
/// `detail` [`SurfaceDetail::Corners`] draws each quadratic boundary face as one corner
/// triangle (from the solver mesh), for a scene that must fit a payload budget; the returned
/// [`SurfaceApproximation`] states what that leaves out. `regions` tags each solved body's
/// surface and leaves out or greys the bodies the study's display asks for.
pub fn build_scene(
    run_id: &str,
    solver_mesh: Option<&str>,
    field: Option<&AnalysisFieldSelection>,
    deformation: Option<&AnalysisFieldSelection>,
    scale: legend::ScalarScale,
    shape: SceneShape<'_>,
    regions: &regions::ViewRegions,
    detail: super::SurfaceDetail,
) -> Result<(GeometryScene, f64, SurfaceApproximation), String> {
    let SceneShape {
        mode: shape_mode,
        exaggeration,
        deformation: fixed_deformation,
        show_undeformed_outline,
    } = shape;
    if !matches!(shape_mode, "undeformed" | "true" | "exaggerated") {
        return Err(format!("unknown FEA shape mode '{shape_mode}'"));
    }
    if !exaggeration.is_finite() || !(0.0..=100.0).contains(&exaggeration) {
        return Err("FEA exaggeration must be finite and between 0 and 100".into());
    }
    let saved_side = second_side::of_run(run_id)?;
    let load_from_solver_mesh = |detail| -> Result<_, String> {
        solver_mesh
            .map(|path| {
                super::solver_mesh_artifact::load_solver_mesh_artifact(std::path::Path::new(path))
                    .map_err(|error| error.to_string())
            })
            .transpose()?
            .and_then(|mesh| {
                let mut drawn = super::render_topology_from_solver_mesh_at(Some(&mesh), detail)?;
                if let Some(side) = &saved_side {
                    second_side::attach(&mut drawn.0, &mesh, &side.bodies, &side.fields);
                }
                Some(drawn)
            })
            .ok_or_else(|| FieldSceneError::render_topology_missing(run_id).to_string())
    };
    let (topology, dropped) = match detail {
        super::SurfaceDetail::Corners => load_from_solver_mesh(detail)?,
        super::SurfaceDetail::Full => match storage::load_render_topology(run_id)? {
            Some(topology) => (topology, Vec::new()),
            None => load_from_solver_mesh(detail)?,
        },
    };
    let field_data = field
        .map(|selection| load_field(run_id, selection, None))
        .transpose()?;
    let separate_deformation = match deformation {
        Some(selection) if shape_mode != "undeformed" && field != Some(selection) => {
            Some(load_field(run_id, selection, None)?)
        }
        _ => None,
    };
    let deformation_data = match deformation {
        None => None,
        Some(_) if shape_mode == "undeformed" => None,
        Some(selection) if field == Some(selection) => field_data.as_ref(),
        Some(_) => separate_deformation.as_ref(),
    };
    if let Some(data) = deformation_data {
        if data.location != AnalysisFieldLocation::Node || data.components < 3 {
            return Err(format!(
                "deformation field '{}' is not a nodal vector field",
                data.label
            ));
        }
    }
    // The amplitudes of a complex displacement have no sign, and no phase is chosen here: the
    // body keeps its shape.
    let deformation_data = deformation_data.filter(|data| !data.complex);
    let stats = Some(SceneStats {
        element_count: topology.volume_element_count,
        scale,
        automatic_scale: None,
        fixed_deformation,
        regions: regions.clone(),
    });
    let (scene, scale) = scene_from_topology_with_stats(
        run_id,
        &topology,
        field_data.as_ref(),
        deformation_data,
        shape_mode,
        exaggeration,
        show_undeformed_outline,
        stats,
    )?;
    let approximation = SurfaceApproximation::of_dropped(
        detail,
        &topology,
        &dropped,
        field_data.as_ref(),
        deformation_data,
        scale,
    )?;
    Ok((scene, scale, approximation))
}

/// A field with, in a run whose joints have a temperature on each side, the second side's values.
/// Shown by `component`, or by its default component without one.
fn load_field(
    run_id: &str,
    selection: &AnalysisFieldSelection,
    component: Option<AnalysisResultsComponent>,
) -> Result<FieldData, String> {
    let mut field = load_one_field(run_id, selection, component)?;
    if let Some(second) = second_side_selection(run_id, selection)? {
        field.second_side = Some(Box::new(load_one_field(run_id, &second, component)?));
    }
    Ok(field)
}

/// The selection of the second side's values of `selection`, when the run saved some.
fn second_side_selection(
    run_id: &str,
    selection: &AnalysisFieldSelection,
) -> Result<Option<AnalysisFieldSelection>, String> {
    let side = second_side::of_run(run_id)?;
    let companion = side
        .as_ref()
        .and_then(|s| s.companion_of(&selection.field_id));
    Ok(companion.map(|field_id| AnalysisFieldSelection {
        field_id: field_id.into(),
        ..selection.clone()
    }))
}

/// Each corner the run's surface draws of `field_id`: the element a pick there gives, the
/// position and the value its colour stands for.
#[cfg(test)]
pub(super) fn drawn_corners(
    run_id: &str,
    field_id: &str,
) -> Result<Vec<(usize, [f64; 3], f64)>, String> {
    let topology = storage::load_render_topology(run_id)?.ok_or("no saved surface")?;
    let field = load_field(run_id, &AnalysisFieldSelection::new(field_id, None), None)?;
    let mut corners = Vec::new();
    for mesh in &topology.meshes {
        for (index, triangle) in mesh.triangles.iter().enumerate() {
            let element = mesh.triangle_volume_element_indices[index].ok_or("no element")?;
            let samples = bodies::triangle_corner_samples(mesh, &field, index, triangle, 1)?;
            for (&vertex, sample) in triangle.iter().zip(samples) {
                let position = mesh.vertices[vertex as usize];
                corners.push((element, position, sample.ok_or("no value")?));
            }
        }
    }
    Ok(corners)
}

fn load_one_field(
    run_id: &str,
    selection: &AnalysisFieldSelection,
    component: Option<AnalysisResultsComponent>,
) -> Result<FieldData, String> {
    let field_id = selection.field_id.as_str();
    let page = load_field_page(run_id, selection, 0)?;
    let descriptor = &page.descriptor;
    if !matches!(
        descriptor.location,
        AnalysisFieldLocation::Node | AnalysisFieldLocation::Element
    ) {
        return Err(format!(
            "field '{field_id}' does not map to mesh nodes or elements"
        ));
    }
    let components = descriptor.component_count.unwrap_or(1);
    if components == 0 || page.total_count == 0 {
        return Err(format!("field '{field_id}' has no values or components"));
    }
    let complex = matches!(page.values, AnalysisFieldPageValues::ComplexInterleaved(_));
    let shown = ShownComponent::of(descriptor, complex, component)?;
    let first = page_real_values(page.values);
    if page.offset != 0
        || page.count != FIELD_PAGE_VALUES.min(page.total_count)
        || first.len() != page.count
    {
        return Err(format!("field '{field_id}' first page has invalid length"));
    }
    let mut cache = FieldPageCache::default();
    cache.order.push_back(0);
    cache.pages.insert(0, first);
    let mode = deformation::mode_index(descriptor);
    let deforms = deformation::displaces(descriptor);
    Ok(FieldData {
        location: descriptor.location,
        components,
        value_count: page.total_count,
        held: RefCell::default(),
        #[cfg(test)]
        reads: RefCell::default(),
        shown,
        values: FieldValues::Paged {
            run_id: run_id.into(),
            selection: selection.clone(),
            cache: RefCell::new(cache),
        },
        label: field_id.to_string(),
        unit: descriptor.unit.clone().unwrap_or_default(),
        mode,
        second_side: None,
        deforms,
        complex,
        frequency_hz: match descriptor.sample {
            Some(RecoveredFieldSample::FrequencyHertz(hertz)) => Some(hertz),
            _ => None,
        },
    })
}

mod geometry;
use geometry::*;

#[cfg(test)]
mod complex_tests;
#[cfg(test)]
mod component_tests;
#[cfg(test)]
mod region_tests;
#[cfg(test)]
mod stored_block_tests;
#[cfg(test)]
mod tests;

/// Surface triangle count above which a scene carries feature edges instead of every mesh edge:
/// a full wireframe on a dense mesh buries the field colors and is drawn only when asked for.
pub const FULL_MESH_EDGE_TRIANGLE_LIMIT: usize = 20_000;

/// Dihedral angle above which an edge between two surface triangles is a feature (crease) edge.
pub const FEATURE_EDGE_CREASE_DEGREES: f32 = 30.0;

/// Preserve explicit topology lines so shaded, x-ray and wireframe modes share one scene. Dense
/// scenes get feature edges (creases and open boundary loops) instead of the full wireframe.
pub fn append_solver_mesh_edges(scene: &mut GeometryScene) {
    let triangle_count = scene
        .chunks
        .iter()
        .filter(|chunk| chunk.render_data.pipeline_type == PipelineType::Triangles)
        .map(|chunk| {
            chunk
                .indices
                .as_ref()
                .map_or(chunk.vertices.len(), Vec::len)
                / 3
        })
        .sum::<usize>();
    if triangle_count > FULL_MESH_EDGE_TRIANGLE_LIMIT {
        append_feature_edges(scene, FEATURE_EDGE_CREASE_DEGREES);
    } else {
        append_full_mesh_edges(scene);
    }
}

/// Suffix of the chunk ids of a full solver-mesh wireframe.
const FULL_MESH_EDGES_SUFFIX: &str = ":solver-mesh-edges";

/// Edges for a view that colors a result field: a full wireframe drawn over the field reads as a
/// grid of dots at poster size, so the full mesh edges give way to feature edges (creases and
/// open boundary loops). Scenes of the mesh itself keep their full wireframe.
pub fn use_result_view_edges(scene: &mut GeometryScene) {
    let before = scene.chunks.len();
    scene
        .chunks
        .retain(|chunk| !chunk.chunk_id.ends_with(FULL_MESH_EDGES_SUFFIX));
    if scene.chunks.len() != before {
        append_feature_edges(scene, FEATURE_EDGE_CREASE_DEGREES);
        scene.revision = scene.revision.saturating_add(1);
    }
}

/// Edges where adjacent surface triangles meet at more than `crease_degrees`, plus edges with
/// a single adjacent triangle (open boundary loops), taken across every surface chunk so tile
/// seams are not mistaken for boundaries. Each solved body's edges are its own chunk, carrying
/// the body's owner and region so hiding or isolating the body takes its edges too; a
/// translucent (context) body draws no edges.
pub fn append_feature_edges(scene: &mut GeometryScene, crease_degrees: f32) {
    let mut owners: Vec<Vec<String>> = Vec::new();
    for chunk in &scene.chunks {
        if !owners.contains(&chunk.owner_node_ids) {
            owners.push(chunk.owner_node_ids.clone());
        }
    }
    for owner in owners {
        let surfaces = scene.chunks.iter().filter(|chunk| {
            chunk.owner_node_ids == owner
                && chunk.render_data.pipeline_type == PipelineType::Triangles
                && chunk.render_data.material.alpha_mode != AlphaMode::Blend
        });
        let Some(mut edge_chunk) = feature_edge_chunk(surfaces, crease_degrees) else {
            continue;
        };
        if let Some(region) = owner.first() {
            edge_chunk.chunk_id = format!("feature-edges:{region}");
            let segments = (edge_chunk.vertices.len() / 2) as u32;
            edge_chunk.segment_regions =
                vec![runmat_plot::geometry_scene::GeometrySceneRegion::new(
                    region.clone(),
                    None,
                    None,
                    vec![runmat_plot::geometry_scene::GeometrySceneTriangleRange::new(0, segments)],
                )];
        }
        edge_chunk.owner_node_ids = owner;
        scene.chunks.push(edge_chunk);
    }
}

fn feature_edge_chunk<'a>(
    surfaces: impl Iterator<Item = &'a GeometrySceneChunk>,
    crease_degrees: f32,
) -> Option<GeometrySceneChunk> {
    type Key = [u32; 3];
    let mut edges: HashMap<(Key, Key), (Vertex, Vertex, Vec<Vec3>)> = HashMap::new();
    for chunk in surfaces {
        let indices = chunk
            .indices
            .clone()
            .unwrap_or_else(|| (0..chunk.vertices.len() as u32).collect());
        for triangle in indices.chunks_exact(3) {
            let corners =
                [0, 1, 2].map(|corner| chunk.vertices.get(triangle[corner] as usize).copied());
            let [Some(a), Some(b), Some(c)] = corners else {
                continue;
            };
            let normal = (Vec3::from_array(b.position) - Vec3::from_array(a.position))
                .cross(Vec3::from_array(c.position) - Vec3::from_array(a.position))
                .normalize_or_zero();
            for (start, end) in [(a, b), (b, c), (c, a)] {
                let start_key = start.position.map(f32::to_bits);
                let end_key = end.position.map(f32::to_bits);
                let key = if start_key < end_key {
                    (start_key, end_key)
                } else {
                    (end_key, start_key)
                };
                edges
                    .entry(key)
                    .or_insert_with(|| (start, end, Vec::new()))
                    .2
                    .push(normal);
            }
        }
    }
    let cosine = crease_degrees.to_radians().cos();
    let mut keys = edges.keys().copied().collect::<Vec<_>>();
    keys.sort_unstable();
    let mut vertices = Vec::new();
    for key in keys {
        let (mut start, mut end, normals) = edges.remove(&key).expect("collected edge");
        let feature = normals.len() == 1
            || normals.iter().enumerate().any(|(i, left)| {
                normals[i + 1..]
                    .iter()
                    .any(|right| left.dot(*right) < cosine)
            });
        if !feature {
            continue;
        }
        start.color = [0.12, 0.14, 0.18, 0.9];
        end.color = start.color;
        vertices.extend([start, end]);
    }
    if vertices.is_empty() {
        return None;
    }
    let vertex_count = vertices.len();
    let mut edge_chunk = GeometrySceneChunk::from_render_data(
        "feature-edges",
        RenderData {
            pipeline_type: PipelineType::Lines,
            vertices,
            indices: None,
            gpu_vertices: None,
            bounds: None,
            material: Material {
                albedo: Vec4::ONE,
                ..Material::default()
            },
            draw_calls: vec![DrawCall {
                vertex_offset: 0,
                vertex_count,
                index_offset: None,
                index_count: None,
                instance_count: 1,
            }],
            image: None,
        },
    );
    edge_chunk.label = Some("Feature edges".into());
    Some(edge_chunk)
}

fn append_full_mesh_edges(scene: &mut GeometryScene) {
    let mut edge_chunks = Vec::new();
    for chunk in &scene.chunks {
        if chunk.render_data.pipeline_type != PipelineType::Triangles {
            continue;
        }
        let indices = chunk
            .indices
            .clone()
            .unwrap_or_else(|| (0..chunk.vertices.len() as u32).collect());
        let mut seen = HashSet::new();
        let mut vertices = Vec::new();
        for triangle in indices.chunks_exact(3) {
            for (a, b) in [
                (triangle[0], triangle[1]),
                (triangle[1], triangle[2]),
                (triangle[2], triangle[0]),
            ] {
                let (Some(mut start), Some(mut end)) = (
                    chunk.vertices.get(a as usize).copied(),
                    chunk.vertices.get(b as usize).copied(),
                ) else {
                    continue;
                };
                let start_key = start.position.map(f32::to_bits);
                let end_key = end.position.map(f32::to_bits);
                let edge = if start_key < end_key {
                    (start_key, end_key)
                } else {
                    (end_key, start_key)
                };
                if !seen.insert(edge) {
                    continue;
                }
                start.color = [0.58, 0.72, 0.88, 0.95];
                end.color = start.color;
                vertices.extend([start, end]);
            }
        }
        if vertices.is_empty() {
            continue;
        }
        let vertex_count = vertices.len();
        let material = Material {
            albedo: Vec4::ONE,
            ..Material::default()
        };
        let mut edge_chunk = GeometrySceneChunk::from_render_data(
            format!("{}{FULL_MESH_EDGES_SUFFIX}", chunk.chunk_id),
            RenderData {
                pipeline_type: PipelineType::Lines,
                vertices,
                indices: None,
                gpu_vertices: None,
                bounds: None,
                material,
                draw_calls: vec![DrawCall {
                    vertex_offset: 0,
                    vertex_count,
                    index_offset: None,
                    index_count: None,
                    instance_count: 1,
                }],
                image: None,
            },
        );
        edge_chunk.mesh_id = chunk.mesh_id.clone();
        edge_chunk.label = Some("Solver mesh edges".into());
        edge_chunk.owner_node_ids = chunk.owner_node_ids.clone();
        // A solved body's edges carry its region, so hiding the body hides them.
        if let [region] = chunk.regions.as_slice() {
            if region.tag.as_deref() == Some(regions::BODY_REGION_TAG) {
                edge_chunk.segment_regions =
                    vec![runmat_plot::geometry_scene::GeometrySceneRegion::new(
                        region.region_id.clone(),
                        None,
                        None,
                        vec![
                            runmat_plot::geometry_scene::GeometrySceneTriangleRange::new(
                                0,
                                (vertex_count / 2) as u32,
                            ),
                        ],
                    )];
            }
        }
        edge_chunks.push(edge_chunk);
    }
    scene.chunks.extend(edge_chunks);
}

/// The ends a legend of `component` takes when the run stores no range for it.
#[cfg(test)]
pub(in crate::analysis) fn component_legend_range(
    run_id: &str,
    field_id: &str,
    component: AnalysisResultsComponent,
) -> Result<(f64, f64), String> {
    let field = load_field(
        run_id,
        &AnalysisFieldSelection::new(field_id, None),
        Some(component),
    )?;
    component_range::component_range(run_id, &field, None)
}
