//! Free helpers: view preset mapping, luminance, x-ray detection and theme line recoloring.

use super::*;

pub(super) fn geometry_scene_view_preset_to_camera(
    preset: GeometrySceneViewPreset,
) -> CameraViewPreset {
    match preset {
        GeometrySceneViewPreset::Perspective | GeometrySceneViewPreset::Isometric => {
            CameraViewPreset::Perspective
        }
        GeometrySceneViewPreset::Front => CameraViewPreset::Front,
        GeometrySceneViewPreset::Back => CameraViewPreset::Back,
        GeometrySceneViewPreset::Left => CameraViewPreset::Left,
        GeometrySceneViewPreset::Right => CameraViewPreset::Right,
        GeometrySceneViewPreset::Top => CameraViewPreset::Top,
        GeometrySceneViewPreset::Bottom => CameraViewPreset::Bottom,
    }
}

pub(super) use crate::styling::config::relative_luminance;

/// A scene opens in x-ray when every one of its surfaces is see-through (a scene authored as
/// x-ray). One translucent part among opaque ones, such as glass in an assembly or a command
/// preview, draws blended on its own and leaves the rest of the model solid.
pub(super) fn scene_authored_as_xray(geometry_scene: &GeometryScene) -> bool {
    let mut surfaces = geometry_scene
        .chunks
        .iter()
        .filter(|chunk| chunk.render_data.pipeline_type == crate::core::PipelineType::Triangles)
        .peekable();
    surfaces.peek().is_some()
        && surfaces.all(|chunk| {
            chunk.material.albedo.w < 0.95
                || matches!(chunk.material.alpha_mode, crate::core::AlphaMode::Blend)
        })
}

/// Scene line colors are stored with the scene, independent of theme. Near-white lines (such
/// as the undeformed outline) read well on a dark background but vanish on a light one, so on
/// a light background they are darkened to a slate of the same hue and made a little more opaque.
pub(super) fn darken_pale_lines_for_light_background(render_data: &mut crate::core::RenderData) {
    const PALE: f32 = 0.8;
    const TARGET: f32 = 0.38;
    if !recolorable_lines(render_data) {
        return;
    }
    for vertex in &mut render_data.vertices {
        let color = Vec4::from_array(vertex.color);
        let luminance = relative_luminance(color);
        if luminance <= PALE || color.w <= 0.0 {
            continue;
        }
        let scale = TARGET / luminance;
        vertex.color = [
            color.x * scale,
            color.y * scale,
            color.z * scale,
            color.w.max(0.5),
        ];
    }
}

/// Scene lines drawn on CPU-side vertices: GPU-resident vertices can't be recolored here.
fn recolorable_lines(render_data: &crate::core::RenderData) -> bool {
    render_data.gpu_vertices.is_none()
        && matches!(
            render_data.pipeline_type,
            crate::core::PipelineType::Lines
                | crate::core::PipelineType::LinesNoDepth
                | crate::core::PipelineType::EdgeStroke
                | crate::core::PipelineType::EdgeStrokeNoDepth
        )
}

/// The mid-tone wireframe edges are drawn in where the scene's own color would not read.
pub(super) const WIREFRAME_EDGE_ON_DARK: [f32; 3] = [0.58, 0.72, 0.88];

/// CAD feature edges are near-black, to draw over shaded faces in both themes. A wireframe draws
/// no faces, so on a dark background those edges vanish into it; there they take the mid-tone
/// wireframe color, keeping their opacity. Lines that already read on dark (mesh lines, datum
/// colors, highlights) stay as saved.
pub(super) fn lighten_dark_lines_for_dark_wireframe(render_data: &mut crate::core::RenderData) {
    // Luma (gamma space, as `relative_luminance` reads it): the Desktop's dark background is
    // about 0.09, CAD edges 0.08 and the runtime's feature edges 0.14.
    const DARK: f32 = 0.2;
    if !recolorable_lines(render_data) {
        return;
    }
    for vertex in &mut render_data.vertices {
        let color = Vec4::from_array(vertex.color);
        if relative_luminance(color) >= DARK || color.w <= 0.0 {
            continue;
        }
        let [r, g, b] = WIREFRAME_EDGE_ON_DARK;
        vertex.color = [r, g, b, color.w];
    }
}
