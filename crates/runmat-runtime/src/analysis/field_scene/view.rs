//! A disposable view of a run drawn from its persisted render LOD tiles.

use super::{
    legend, load_field, scene_from_topology_with_stats, storage, AnalysisFieldLocation,
    AnalysisFieldSelection, AnalysisRenderTopology, FieldSceneError, SceneStats,
};
use crate::analysis::field_range::drawn_range;
use crate::analysis::operations::ShownComponent;
use crate::analysis::render_tiles::RenderViewRequest;
use crate::analysis::shown_frequency::{reads_as_drawn, shown_selection};
use crate::analysis::{AnalysisFieldDescriptor, AnalysisRenderMesh};
use glam::Vec3;
use runmat_analysis_fea::results::field::RecoveredFieldSample;
use runmat_plot::core::BoundingBox;
use runmat_plot::geometry_scene::GeometrySceneCompleteness;
use runmat_plot::GeometryScene;
use std::cell::RefCell;
use std::collections::HashMap;

/// Materialize only the LOD nodes chosen for this view. The returned scene is
/// disposable; replacing it releases the previous view's geometry buffers.
pub fn build_scene_view(
    run_id: &str,
    field_id: Option<&str>,
    shape_mode: &str,
    exaggeration: f64,
    show_undeformed_outline: bool,
    view: Option<RenderViewRequest>,
    terms: &legend::FieldLegendTerms,
) -> Result<(GeometryScene, f64, bool), FieldSceneError> {
    // The run record, render tiles, field values and mesh come from one
    // snapshot of the result store.
    storage::with_result_reads(|| {
        scene_view(
            run_id,
            field_id,
            shape_mode,
            exaggeration,
            show_undeformed_outline,
            view,
            terms,
        )
    })
    .map_err(|error| FieldSceneError::from(error.to_string()))?
}

fn scene_view(
    run_id: &str,
    field_id: Option<&str>,
    shape_mode: &str,
    exaggeration: f64,
    show_undeformed_outline: bool,
    view: Option<RenderViewRequest>,
    terms: &legend::FieldLegendTerms,
) -> Result<(GeometryScene, f64, bool), FieldSceneError> {
    if !matches!(shape_mode, "undeformed" | "true" | "exaggerated") {
        return Err(format!("unknown FEA shape mode '{shape_mode}'").into());
    }
    if !exaggeration.is_finite() || !(0.0..=100.0).contains(&exaggeration) {
        return Err("FEA exaggeration must be finite and between 0 and 100".into());
    }
    // The run record states the same fact: its steps' `render_topology` is `absent` exactly
    // when publication saved no render tiles for the run.
    let selection = storage::plan_render_view(run_id, view)?
        .ok_or_else(|| FieldSceneError::render_topology_missing(run_id))?;
    let mut meshes = Vec::with_capacity(selection.nodes.len());
    for node in &selection.nodes {
        let tile = storage::load_render_lod_node(run_id, node.mesh_index, node.node_index)?
            .ok_or("FEA render LOD tile is missing")?;
        meshes.push(AnalysisRenderMesh {
            mesh_id: format!("{}:lod:{}", node.mesh_id, node.node_index),
            vertices: tile.vertices,
            triangles: tile.triangles,
            regions: Vec::new(),
            second_side: selection.second_sides[node.mesh_index]
                .as_ref()
                .map(|side| side.on_tile(&tile.global_triangle_indices)),
            vertex_volume_node_indices: tile.vertex_volume_node_indices,
            triangle_volume_element_indices: tile.triangle_volume_element_indices,
        });
    }
    if meshes.is_empty() {
        return Err("FEA run has no renderable surface mesh".into());
    }
    let topology = AnalysisRenderTopology {
        schema_version: selection.topology_schema_version.clone(),
        source: selection.source,
        volume_element_count: selection.volume_element_count,
        meshes,
    };
    let shown = field_id.map(|id| shown_selection(run_id, id)).transpose()?;
    // A field whose components make no one number on their own leaves the body uncolored and says
    // which component to pick; the rest of the view is drawn.
    let unpicked = shown
        .as_ref()
        .filter(|_| terms.component.is_none())
        .and_then(|shown| super::load_field_descriptor(run_id, shown))
        .and_then(|field| ShownComponent::needs_a_pick(&field));
    let field = shown
        .as_ref()
        .filter(|_| unpicked.is_none())
        .map(|shown| load_field(run_id, shown, terms.component))
        .transpose()?;
    // Many assessments can read one field, so each field is described once for the view, at the
    // frequency the view shows.
    let sample = field
        .as_ref()
        .and_then(|field| field.frequency_hz)
        .map(RecoveredFieldSample::FrequencyHertz);
    let described = RefCell::new(HashMap::new());
    let describe = |field_id: &str| -> Option<AnalysisFieldDescriptor> {
        described
            .borrow_mut()
            .entry(field_id.to_string())
            .or_insert_with(|| {
                let selection = AnalysisFieldSelection::new(field_id, sample);
                super::load_field_descriptor(run_id, &selection)
            })
            .clone()
    };
    // A mode shape's relative amplitude has no unit, study range or limit, as in the snapshot
    // posters: the study's display and assessments don't apply to it.
    let terms = match field.as_ref() {
        Some(field) if field.mode.is_some() => legend::FieldLegendTerms::default(),
        Some(field) => terms.applying_to(legend::ShownQuantity::of(&field.shown), &describe),
        None => terms.clone(),
    };
    let terms = &terms;
    let additional_deformation =
        if shape_mode == "undeformed" || field.as_ref().is_some_and(|field| field.deforms) {
            None
        } else {
            load_field(
                run_id,
                &AnalysisFieldSelection::new("structural.displacement", None),
                None,
            )
            .ok()
            // The amplitudes of a complex displacement have no sign, and no phase is chosen
            // here: the body keeps its shape.
            .filter(|field| field.deforms)
        };
    let deformation = field
        .as_ref()
        .filter(|field| field.deforms)
        .or(additional_deformation.as_ref())
        .filter(|field| field.location == AnalysisFieldLocation::Node && field.components >= 3);
    let mut stats =
        SceneStats::from_selection(&selection, field.as_ref(), deformation).with_terms(terms);
    if let (Some(field), Some(shown)) = (field.as_ref(), shown.as_ref()) {
        // A frequency study stores no plot ranges. Earlier versions took the plot range they
        // stored for a complex field from the real and imaginary parts as if each were a
        // component. The stored values are right, so the range comes from them in both cases.
        let from_values = if field.frequency_hz.is_some() {
            reads_as_drawn(run_id, field.location, field.components, field.value_count)?
        } else {
            field.complex && storage::record_origin(run_id)?.is_some_and(|origin| origin.view_only)
        };
        if from_values {
            stats.scale.extremes = Some(drawn_range(run_id, shown)?);
        }
    }
    let component = field
        .as_ref()
        .filter(|field| !field.shown.is_stored_range());
    let mut mode_peak = None;
    if let Some(field) =
        component.filter(|field| field.mode.is_some() && !field.shown.is_field_default())
    {
        let whole = load_field(run_id, shown.as_ref().ok_or("no field is shown")?, None)?;
        let scale =
            super::component_range::mode_scale(run_id, field, &whole, stats.scale.extremes)?;
        mode_peak = Some(scale.peak);
        stats.scale.extremes = Some(scale.range);
    } else if let Some(field) = component {
        stats.scale.extremes = Some(super::component_range::component_range(
            run_id,
            field,
            stats.scale.extremes,
        )?);
    }
    if field.is_some() && stats.scale.extremes.is_none() {
        return Err("the selected field has no persisted global plot range".into());
    }
    if shape_mode == "exaggerated"
        && deformation.is_some()
        && stats.exaggerated_scale(1.0).is_none()
    {
        return Err("the displacement field has no persisted deformation range".into());
    }
    let extremes = stats.scale.extremes;
    let (mut scene, scale) = scene_from_topology_with_stats(
        run_id,
        &topology,
        field.as_ref(),
        deformation,
        shape_mode,
        exaggeration,
        show_undeformed_outline,
        Some(stats),
    )?;
    let mut model_bounds = BoundingBox::default();
    let bounds = selection.model_bounds;
    model_bounds.expand_by_box(&BoundingBox::new(
        Vec3::from_array(bounds[0].map(|value| value as f32)),
        Vec3::from_array(bounds[1].map(|value| value as f32)),
    ));
    model_bounds.expand_by_box(&scene.bounds);
    scene.bounds = model_bounds;
    if let Some(overlay) = scene.overlay.as_mut() {
        if let Some(field) = field.as_ref().filter(|field| field.mode.is_some()) {
            present_mode_amplitude(overlay, field, mode_peak)?;
        } else {
            present_field_legend(overlay, field.as_ref(), terms, &describe, extremes)?;
        }
        overlay.warnings.extend(unpicked);
        overlay.mesh_count = selection.mesh_count;
        overlay.status = if selection.exact {
            GeometrySceneCompleteness::Complete
        } else {
            GeometrySceneCompleteness::BoundedPreview
        };
        overlay.quality_label = (!selection.exact).then(|| "Adaptive mesh detail".into());
    }
    Ok((scene, scale, selection.exact))
}

/// The legend of a field in the study's terms: its display unit, range and assessment line.
/// `extremes` are those of the whole field. The title of a frequency study names the frequency.
fn present_field_legend(
    overlay: &mut runmat_plot::geometry_scene::GeometrySceneOverlay,
    field: Option<&super::FieldData>,
    terms: &legend::FieldLegendTerms,
    describe: &dyn Fn(&str) -> Option<AnalysisFieldDescriptor>,
    extremes: Option<(f64, f64)>,
) -> Result<(), FieldSceneError> {
    let shown = field.map(|field| legend::ShownField {
        field_id: &field.label,
        location: field.location,
        frequency: field
            .frequency_hz
            .map(|hertz| legend::DrawnFrequency { hertz, extremes }),
    });
    let frequency = field.and_then(|field| field.frequency_hz);
    let locate = |field_id: &str| describe(field_id).map(|field| field.location);
    legend::present_overlay(
        overlay,
        field.map(|f| f.unit.as_str()),
        terms,
        shown,
        &locate,
    )?;
    if let (Some(legend), Some(hertz)) = (overlay.scalar_legend.as_mut(), frequency) {
        legend.label = format!("{} · {}", legend.label, legend::frequency_label(hertz));
    }
    Ok(())
}

/// The legend of a mode shape: its amplitude relative to the shape's peak, titled by its mode
/// like the snapshot posters ("Mode 1 relative amplitude"). A field recovered from the mode
/// (its stress, say) and a component of the shape are named after it.
fn present_mode_amplitude(
    overlay: &mut runmat_plot::geometry_scene::GeometrySceneOverlay,
    field: &super::FieldData,
    peak: Option<f64>,
) -> Result<(), FieldSceneError> {
    let Some(legend) = overlay.scalar_legend.as_mut() else {
        return Ok(());
    };
    let number = field.mode.map_or(1, |index| index + 1);
    let label = match legend::mode_amplitude_label(number) {
        shape if field.deforms && field.shown.is_field_default() => shape,
        shape => format!("{shape}, {}", field.shown.name()),
    };
    legend::present_relative_amplitude(legend, label, peak)?;
    Ok(())
}

#[cfg(test)]
mod tests;
