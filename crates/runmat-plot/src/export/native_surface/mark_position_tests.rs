//! What is drawn over a model sits on the model in every frame: the first with a new camera, one
//! with a restored camera, and the first after a resize. The expected place is measured in the
//! image: the centre of a small solid at the marked point.

use super::*;
use crate::core::{Material, Vertex};
use crate::geometry_scene::{
    GeometrySceneAnnotationKind, GeometrySceneChunk, GeometrySceneDimension, GeometrySceneRegion,
    GeometrySceneRegionAnnotation, GeometrySceneTriangleRange, ViewOverlay, ViewOverlayItem,
    ViewOverlayLayer, ViewOverlayMarkerShape, ViewOverlaySpace,
};
use glam::{Vec3, Vec4};

/// The marked point, to the right of the view's centre.
const AT: Vec3 = Vec3::new(12.0, 12.0, 5.0);
/// A tall and a wide view, in CSS px.
const VIEWS: [[u32; 2]; 2] = [[288, 392], [640, 300]];
const SCALES: [u32; 2] = [1, 2];
const TOLERANCE_PX: f32 = 1.5;

#[derive(Clone, Copy, Debug)]
enum Frame {
    NewCamera,
    RestoredCamera,
    AfterResize,
}

fn gpu_tests_enabled() -> bool {
    if std::env::var("RUNMAT_PLOT_FORCE_GPU_TESTS").as_deref() == Ok("1") {
        return true;
    }
    eprintln!("set RUNMAT_PLOT_FORCE_GPU_TESTS=1 to exercise the real renderer");
    false
}

fn octahedron(id: &str, at: Vec3, color: Vec4) -> GeometrySceneChunk {
    let tips = [
        Vec3::X,
        Vec3::Y,
        Vec3::NEG_X,
        Vec3::NEG_Y,
        Vec3::Z,
        Vec3::NEG_Z,
    ];
    let vertices = tips
        .iter()
        .map(|tip| Vertex::new(at + *tip * 1.5, color))
        .collect();
    let mut indices = Vec::new();
    for side in 0..4 {
        let next = (side + 1) % 4;
        indices.extend([side, next, 4, next, side, 5]);
    }
    GeometrySceneChunk::indexed_triangles(id, vertices, indices, Material::default()).with_regions(
        vec![GeometrySceneRegion::new(
            id,
            None,
            None,
            vec![GeometrySceneTriangleRange::new(0, 8)],
        )],
    )
}

/// The marked solid in magenta, and grey ones that set the model's extent.
fn scene() -> Arc<GeometryScene> {
    let grey = Vec4::new(0.5, 0.5, 0.5, 1.0);
    let mut scene = GeometryScene::new(
        "marks",
        1,
        vec![
            octahedron("marked", AT, Vec4::new(1.0, 0.0, 1.0, 1.0)),
            octahedron("top", Vec3::new(-12.0, -12.0, 40.0), grey),
            octahedron("bottom", Vec3::new(-12.0, -12.0, -40.0), grey),
        ],
    );
    scene.show_grid = false;
    Arc::new(scene)
}

fn presentation() -> GeometryScenePresentation {
    GeometryScenePresentation {
        dimensions: vec![GeometrySceneDimension {
            from: (AT - Vec3::Z * 5.0).to_array(),
            to: (AT + Vec3::Z * 5.0).to_array(),
            label: "10 mm".into(),
            color: None,
            extension_lines: Vec::new(),
        }],
        region_annotations: vec![GeometrySceneRegionAnnotation {
            region_id: "marked".into(),
            color: None,
            kind: GeometrySceneAnnotationKind::Label,
            label: Some("Fixed".into()),
            direction: None,
            size: None,
        }],
        ..Default::default()
    }
}

fn mark() -> ViewOverlay {
    let mut overlay = ViewOverlay::default();
    overlay.set_layer(ViewOverlayLayer {
        id: "marks".into(),
        z: 0,
        items: vec![ViewOverlayItem::Marker {
            id: Some("max".into()),
            space: ViewOverlaySpace::World,
            at: AT.to_array(),
            shape: ViewOverlayMarkerShape::Circle,
            size_px: 9.0,
            fill: Some([0.0, 1.0, 0.0, 1.0]),
            stroke: None,
        }],
    });
    overlay
}

/// The centre, in CSS px, of the pixels `is` accepts in the view's right half (the axis triad is
/// in the left one).
fn centre(rgba: &[u8], view: [u32; 2], scale: u32, is: fn(i32, i32, i32) -> bool) -> [f32; 2] {
    let width = view[0] * scale;
    let (mut x_sum, mut y_sum, mut count) = (0.0_f64, 0.0_f64, 0.0_f64);
    for (index, pixel) in rgba.chunks_exact(4).enumerate() {
        let (x, y) = (index as u32 % width, index as u32 / width);
        if x > width / 2 && is(pixel[0].into(), pixel[1].into(), pixel[2].into()) {
            x_sum += f64::from(x) + 0.5;
            y_sum += f64::from(y) + 0.5;
            count += 1.0;
        }
    }
    assert!(count > 0.0, "nothing of this color in {view:?} at {scale}x");
    let css = f64::from(scale) * count;
    [(x_sum / css) as f32, (y_sum / css) as f32]
}

/// A context about to draw the frame under test, and the camera that frame is given.
async fn before(frame: Frame, view: [u32; 2], scale: u32) -> (NativeSurfaceRenderContext, Camera) {
    let pixels = [view[0] * scale, view[1] * scale];
    let start = match frame {
        Frame::AfterResize => [500 * scale, 400 * scale],
        _ => pixels,
    };
    let mut context = create_headless_context(start[0], start[1]).await.unwrap();
    context.set_pixels_per_point(scale as f32);
    context.prepare_geometry_scene(&scene(), None, Some(&presentation()));
    match frame {
        Frame::NewCamera => {}
        Frame::RestoredCamera => context.renderer.camera_mut().update_aspect_ratio(1.3),
        Frame::AfterResize => {
            context
                .render_shared_geometry_scene_to_rgba(&scene(), None, None)
                .await
                .unwrap();
            context.resize(pixels[0], pixels[1]).unwrap();
        }
    }
    let camera = context.renderer.camera().clone();
    (context, camera)
}

fn assert_near(what: &str, got: [f32; 2], model: [f32; 2], case: &str) {
    let off = [got[0] - model[0], got[1] - model[1]];
    assert!(
        off[0].abs() <= TOLERANCE_PX && off[1].abs() <= TOLERANCE_PX,
        "{case}: the {what} is at {got:?}, the model's point at {model:?}"
    );
}

async fn check(frame: Frame) {
    if !gpu_tests_enabled() {
        return;
    }
    for view in VIEWS {
        for scale in SCALES {
            let case = format!("{frame:?}, {view:?} at {scale}x");
            let size = [view[0] as f32, view[1] as f32];

            // Where the model draws the point: no labels, no marks.
            let (mut plain, camera) = before(frame, view, scale).await;
            let rgba = plain
                .render_shared_geometry_scene_to_rgba(
                    &scene(),
                    Some(&camera),
                    Some(&GeometryScenePresentation::default()),
                )
                .await
                .unwrap();
            let model = centre(&rgba, view, scale, |r, g, b| r > g + 60 && b > g + 60);

            // What this frame places over the model, and what a click finds.
            let (mut context, camera) = before(frame, view, scale).await;
            context.set_view_overlay(&mark());
            let dimensions = context.renderer.geometry_screen_dimensions(size);
            assert_near("dimension value", dimensions[0].position, model, &case);
            let labels = context.renderer.geometry_screen_annotations(size);
            assert_near("region label", labels[0].position, model, &case);
            let hit = context.pick_view_overlay(model, 6.0);
            assert_eq!(hit.expect(&case).item_id, "max", "{case}: before the frame");

            // The mark as painted in that frame, and a click on it.
            let rgba = context
                .render_shared_geometry_scene_to_rgba(
                    &scene(),
                    Some(&camera),
                    Some(&GeometryScenePresentation::default()),
                )
                .await
                .unwrap();
            let painted = centre(&rgba, view, scale, |r, g, b| g > r + 60 && g > b + 60);
            assert_near("mark", painted, model, &case);
            let hit = context.pick_view_overlay(painted, 1.0);
            assert_eq!(hit.expect(&case).item_id, "max", "{case}: after the frame");
        }
    }
}

#[tokio::test]
async fn marks_sit_on_the_model_in_the_first_frame_of_a_new_camera() {
    check(Frame::NewCamera).await;
}

#[tokio::test]
async fn marks_sit_on_the_model_in_the_first_frame_of_a_restored_camera() {
    check(Frame::RestoredCamera).await;
}

#[tokio::test]
async fn marks_sit_on_the_model_in_the_first_frame_after_a_resize() {
    check(Frame::AfterResize).await;
}
