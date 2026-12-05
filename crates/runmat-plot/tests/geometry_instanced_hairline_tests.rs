//! A CAD prototype's edges drawn as GPU hairlines (the macOS native view's 1 px edges) at each
//! placement: the plain line pipeline has no placement input, and drew every placement at the
//! prototype's own origin (a board's outline through the body it sits under, a window frame
//! across a wall, an arm's edges missing from a wireframe).
use glam::{Vec3, Vec4};
use runmat_plot::{
    core::{Camera, ProjectionType},
    core::{DrawCall, Material, PipelineType, RenderData, Vertex},
    export::native_surface::{create_headless_context, is_headless_gpu_unavailable_error},
    geometry_scene::{GeometrySceneInstance, GeometryScenePresentation},
    styling::{PlotThemeConfig, ThemeVariant},
    GeometryScene, GeometrySceneChunk,
};

const WIDTH: u32 = 240;
const HEIGHT: u32 = 160;

/// A dark segment along y through the prototype's origin, placed 0.6 along +x.
fn scene() -> GeometryScene {
    let dark = Vec4::new(0.02, 0.02, 0.02, 1.0);
    let vertices: Vec<Vertex> = [-0.4f32, 0.4]
        .iter()
        .map(|&y| Vertex::new(Vec3::new(0.0, y, 0.0), dark))
        .collect();
    let edges = GeometrySceneChunk::from_render_data(
        "p0:edges",
        RenderData {
            pipeline_type: PipelineType::Lines,
            draw_calls: vec![DrawCall {
                vertex_offset: 0,
                vertex_count: vertices.len(),
                index_offset: None,
                index_count: None,
                instance_count: 1,
            }],
            vertices,
            indices: None,
            gpu_vertices: None,
            bounds: None,
            material: Material::default(),
            image: None,
        },
    )
    .with_instances(
        vec![GeometrySceneInstance {
            transform: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.6, 0.0, 0.0],
            region_id: "occ:0".into(),
            label: None,
            tag: None,
        }],
        None,
    );
    GeometryScene::new("instanced-hairline", 1, vec![edges])
}

/// Dark pixels in a vertical band of the view centred at `x` (0..1 of the width). A hairline is
/// one anti-aliased device pixel, mid grey here; the floor grid is lighter and the axes colored.
fn dark_pixels_near(rgba: &[u8], x: f32) -> usize {
    let cx = (x * WIDTH as f32) as i32;
    let mut n = 0;
    for y in HEIGHT / 4..3 * HEIGHT / 4 {
        for px in (cx - 12).max(0)..(cx + 12).min(WIDTH as i32) {
            let i = ((y * WIDTH + px as u32) * 4) as usize;
            n += usize::from(rgba[i] < 160 && rgba[i + 1] < 160 && rgba[i + 2] < 170);
        }
    }
    n
}

#[tokio::test]
async fn an_instanced_hairline_edge_draws_at_its_placement() {
    if std::env::var("RUNMAT_PLOT_FORCE_GPU_TESTS").as_deref() != Ok("1") {
        eprintln!("set RUNMAT_PLOT_FORCE_GPU_TESTS=1 to exercise the real renderer");
        return;
    }
    let mut context = match create_headless_context(WIDTH, HEIGHT).await {
        Ok(context) => context,
        Err(error) if is_headless_gpu_unavailable_error(&error) => {
            eprintln!("no headless GPU adapter");
            return;
        }
        Err(error) => panic!("{error}"),
    };
    context.set_pixels_per_point(2.0);
    context.set_theme_config(PlotThemeConfig {
        variant: ThemeVariant::ClassicLight,
        ..Default::default()
    });
    // 1 px: GPU hairlines, as the macOS native view draws CAD edges.
    let presentation = GeometryScenePresentation {
        edge_width_px: Some(1.0),
        ..Default::default()
    };
    // Looking down -z at the x-y plane, 2.4 wide across the view: x = 0 at the centre and
    // x = 0.6 a quarter of the width to its right.
    let mut camera = Camera::new();
    camera.position = Vec3::new(0.0, 0.0, 5.0);
    camera.target = Vec3::ZERO;
    camera.up = Vec3::Y;
    camera.axis_scale = Vec3::ONE;
    camera.aspect_ratio = WIDTH as f32 / HEIGHT as f32;
    let half_height = 1.2 / camera.aspect_ratio;
    camera.projection = ProjectionType::Perspective {
        fov: 2.0 * (half_height / 5.0).atan(),
        near: 0.1,
        far: 20.0,
    };
    camera.mark_dirty();
    let rgba = context
        .render_geometry_scene_to_rgba_with_presentation(
            &scene(),
            Some(&camera),
            Some(&presentation),
        )
        .await
        .unwrap();
    if let Ok(directory) = std::env::var("RUNMAT_EDGE_STROKE_IMAGES") {
        let png = runmat_plot::export::cpu_surface::encode_png_bytes(WIDTH, HEIGHT, &rgba).unwrap();
        std::fs::write(format!("{directory}/instanced-hairline.png"), png).unwrap();
    }
    let (placed, origin) = (dark_pixels_near(&rgba, 0.75), dark_pixels_near(&rgba, 0.5));
    eprintln!("dark pixels: at the placement {placed}, at the prototype's origin {origin}");
    assert!(
        placed > 20,
        "the edge draws at its placement: {placed} dark pixels"
    );
    assert!(
        origin < 5,
        "nothing draws at the prototype's origin: {origin} dark pixels"
    );
}
