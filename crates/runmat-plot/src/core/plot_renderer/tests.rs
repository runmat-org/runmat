//! Plot renderer tests.

use super::*;
use crate::core::DrawCall;

#[cfg(not(target_arch = "wasm32"))]
#[test]
#[ignore = "requires a real adapter with fragment-writable storage"]
fn submitted_planar_line_sample_uses_painted_order_and_marker_discard() {
    use crate::core::FigureSeriesPrimitiveKind::{LineMarker, LineStroke};
    use crate::plots::scatter::MarkerStyle;
    use crate::plots::{LineMarkerAppearance, LinePlot, LineStyle};
    use pollster::FutureExt;

    let instance = wgpu::Instance::default();
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions::default())
        .block_on()
        .expect("real renderer adapter");
    let flags = adapter.get_downlevel_capabilities().flags;
    assert!(flags.contains(wgpu::DownlevelFlags::FRAGMENT_WRITABLE_STORAGE));
    let (device, queue) = adapter
        .request_device(&crate::wgpu_compat::default_device_descriptor(), None)
        .block_on()
        .unwrap();
    let access = runmat_accelerate_api::WgpuDeviceAccess::new(device, queue);
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let mut renderer = PlotRenderer::new(
        access.clone(),
        wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: 64,
            height: 64,
            present_mode: wgpu::PresentMode::Fifo,
            alpha_mode: wgpu::CompositeAlphaMode::Opaque,
            view_formats: vec![],
            desired_maximum_frame_latency: 1,
        },
    )
    .block_on()
    .unwrap();
    let mut figure = Figure::new().with_limits((-1.0, 1.0), (-1.0, 1.0));
    figure.add_line_plot(
        LinePlot::new(vec![-0.75, 0.75], vec![0.0, 0.0])
            .unwrap()
            .with_style(Vec4::ONE, 8.0, LineStyle::Solid),
    );
    let mut marker =
        LinePlot::new(vec![0.0], vec![0.0])
            .unwrap()
            .with_style(Vec4::ONE, 1.0, LineStyle::None);
    marker.set_marker(Some(LineMarkerAppearance {
        kind: MarkerStyle::Circle,
        size: 20.0,
        edge_color: Vec4::ONE,
        face_color: Vec4::ONE,
        filled: true,
    }));
    figure.add_line_plot(marker);
    let target = access
        .with_shared(|emission| {
            renderer.add_figure_to_scene(emission, figure);
            emission
                .device()
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some("planar line sample test paint"),
                    size: wgpu::Extent3d {
                        width: 64,
                        height: 64,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                    view_formats: &[],
                })
                .create_view(&wgpu::TextureViewDescriptor::default())
        })
        .unwrap();
    let config = PlotRenderConfig {
        width: 64,
        height: 64,
        msaa_samples: 1,
        ..Default::default()
    };
    let mut camera = renderer.camera().clone();
    camera.projection = crate::core::ProjectionType::Orthographic {
        left: -1.0,
        right: 1.0,
        bottom: -1.0,
        top: 1.0,
        near: -10.0,
        far: 10.0,
    };
    let mut encode_sample = |pixel, send| {
        access
            .with_shared(|emission| {
                let mut encoder = emission
                    .device()
                    .create_command_encoder(&Default::default());
                let (_, receipt) = renderer
                    .render_camera_to_viewport_with_line_sample(
                        emission,
                        flags,
                        &mut encoder,
                        &target,
                        (0, 0, 64, 64),
                        &config,
                        &camera,
                        0,
                        true,
                        pixel,
                    )
                    .unwrap();
                if send {
                    emission.queue().submit(Some(encoder.finish()));
                }
                receipt.expect("supports the exact ordinary direct draw")
            })
            .unwrap()
    };
    let mut painted = |pixel| {
        encode_sample(pixel, true)
            .read()
            .block_on()
            .unwrap()
            .into_iter()
            .map(|source| (source.plot_index, source.kind))
            .collect::<Vec<_>>()
    };
    assert_eq!(painted([32, 32]), [(1, LineMarker), (0, LineStroke)]);
    assert_eq!(painted([10, 32]), [(0, LineStroke)]);
    assert!(painted([40, 24]).is_empty(), "circle corner is discarded");
    assert!(matches!(
        encode_sample([32, 32], false).read().block_on(),
        Err(LineFragmentSampleError::NotSubmitted)
    ));

    #[cfg(feature = "gui")]
    {
        use crate::plots::app_geometry::{
            AppFrameGeometry, AppGeometrySurface, LineContactCamera, PendingLineContext,
            SecondaryContact, SecondaryContacts, SecondaryTarget,
        };
        use runmat_value::{GraphicsReceiverKind, GraphicsReceiverRef, GraphicsSceneLease};
        use std::task::Poll;
        let surface = AppGeometrySurface::default();
        let receiver = GraphicsReceiverRef::issued(GraphicsReceiverKind::Figure { figure: 3 }, 1);
        let scene = GraphicsSceneLease::candidate(3);
        let screen = [0., 0., 64., 64.];
        let geometry = |contact| {
            let mut geometry = AppFrameGeometry::default();
            geometry.secondary.set_viewport(screen);
            geometry
                .secondary
                .push(screen, Some(SecondaryTarget::LineAxes(0)));
            geometry.secondary.line_camera =
                LineContactCamera::new((0, 0, 64, 64), 1., &camera, config.depth_mode);
            geometry.secondary_contacts = SecondaryContacts::selected();
            if let Some(contact) = contact {
                geometry.secondary_contacts.push(contact);
            }
            geometry
        };
        let frame = |contact| {
            assert!(surface.presented(surface.begin(&receiver, &scene).unwrap(), geometry(contact)));
        };
        frame(None);
        let mut continuation = || {
            frame(Some(SecondaryContact::Press([32., 32.])));
            let attempt = surface.begin(&receiver, &scene).unwrap();
            let release = geometry(Some(SecondaryContact::Release {
                point: [32., 32.],
                clicked: true,
            }));
            let pixel = attempt
                .line_pixel(&release)
                .expect("selected physical sample");
            let sample = encode_sample(pixel, true);
            assert!(surface.presented(attempt, release));
            let trigger = surface
                .take_line_context_trigger(&receiver, &scene, sample.pixel())
                .unwrap();
            PendingLineContext::new(trigger, sample).unwrap()
        };
        let mut current = continuation();
        let trigger = std::future::poll_fn(|cx| match current.poll(cx) {
            Poll::Pending => {
                cx.waker().wake_by_ref();
                Poll::Pending
            }
            ready => ready,
        })
        .block_on()
        .expect("only the current receipt returns the exact Line trigger");
        assert!(trigger.is_live());
        assert_eq!(trigger.target(), SecondaryTarget::LineAxes(0));
        assert_eq!(
            trigger
                .painted_lines()
                .unwrap()
                .iter()
                .map(|d| (d.plot_index, d.kind))
                .collect::<Vec<_>>(),
            [(1, LineMarker), (0, LineStroke)]
        );
        let mut replaced = continuation();
        frame(None);
        assert!(matches!(
            replaced.poll(&mut std::task::Context::from_waker(
                futures::task::noop_waker_ref()
            )),
            Poll::Ready(None)
        ));
    }
}

#[test]
fn view_contract_tracks_independent_axes_limits_layout_and_retirement() {
    let mut figure = Figure::new();
    figure.ensure_axes(1);
    figure.set_axes_position(0, [0.05, 0.1, 0.4, 0.8]);
    figure.set_axes_position(1, [0.55, 0.1, 0.4, 0.8]);
    let initial = PlotRenderer::axes_view_contract_for_figure(&figure);
    figure.set_axes_limits(1, Some((10., 20.)), None);
    let limited = PlotRenderer::axes_view_contract_for_figure(&figure);
    assert_ne!(
        initial, limited,
        "the second axes must participate in camera invalidation"
    );
    figure.set_axes_position(1, [0.55, 0.5, 0.4, 0.4]);
    let moved = PlotRenderer::axes_view_contract_for_figure(&figure);
    assert_ne!(limited, moved, "moving an axes changes its camera viewport");
    figure.retire_axes(0);
    assert_ne!(moved, PlotRenderer::axes_view_contract_for_figure(&figure));
    assert!(
        figure.axes_is_live(1),
        "retiring another slot must preserve this axes"
    );
}

#[test]
fn pale_scene_lines_darken_on_light_background_only() {
    let line = |color: [f32; 4]| Vertex::new(Vec3::ZERO, Vec4::from_array(color));
    let mut render_data = crate::core::RenderData {
        pipeline_type: crate::core::PipelineType::Lines,
        vertices: vec![
            line([0.92, 0.92, 1.0, 0.35]),
            line([0.58, 0.72, 0.88, 0.95]),
        ],
        indices: None,
        gpu_vertices: None,
        bounds: None,
        material: crate::core::Material::default(),
        draw_calls: Vec::new(),
        image: None,
    };
    darken_pale_lines_for_light_background(&mut render_data);
    let outline = Vec4::from_array(render_data.vertices[0].color);
    assert!((relative_luminance(outline) - 0.38).abs() < 1e-3);
    assert!(outline.z > outline.x, "keeps its blue tint");
    assert_eq!(outline.w, 0.5);
    // Mid-tone wireframe edges already contrast with white and stay as saved.
    assert_eq!(render_data.vertices[1].color, [0.58, 0.72, 0.88, 0.95]);
}

#[test]
fn near_black_edges_take_the_wireframe_tone_on_a_dark_wireframe() {
    let line = |color: [f32; 4]| Vertex::new(Vec3::ZERO, Vec4::from_array(color));
    let mut render_data = crate::core::RenderData {
        pipeline_type: crate::core::PipelineType::EdgeStroke,
        vertices: vec![
            // CAD feature edges, and the runtime's feature edges, as their scenes store them.
            line([0.07, 0.08, 0.1, 1.0]),
            line([0.12, 0.14, 0.18, 0.9]),
            line([0.58, 0.72, 0.88, 0.95]),
            line([0.16, 0.55, 0.96, 1.0]),
        ],
        indices: None,
        gpu_vertices: None,
        bounds: None,
        material: crate::core::Material::default(),
        draw_calls: Vec::new(),
        image: None,
    };
    lighten_dark_lines_for_dark_wireframe(&mut render_data);
    let [r, g, b] = WIREFRAME_EDGE_ON_DARK;
    assert_eq!(render_data.vertices[0].color, [r, g, b, 1.0]);
    assert_eq!(render_data.vertices[1].color, [r, g, b, 0.9]);
    // Lines that already read on a dark background stay as saved.
    assert_eq!(render_data.vertices[2].color, [0.58, 0.72, 0.88, 0.95]);
    assert_eq!(render_data.vertices[3].color, [0.16, 0.55, 0.96, 1.0]);
    // Surfaces are not lines and keep their colors.
    let mut faces = render_data.clone();
    faces.pipeline_type = crate::core::PipelineType::Triangles;
    faces.vertices[0].color = [0.07, 0.08, 0.1, 1.0];
    lighten_dark_lines_for_dark_wireframe(&mut faces);
    assert_eq!(faces.vertices[0].color, [0.07, 0.08, 0.1, 1.0]);
}

#[test]
fn xray_opens_only_for_scenes_whose_every_surface_is_see_through() {
    use crate::geometry_scene::{cad_default_material, vertex, GeometrySceneChunk};
    let surface = |id: &str, alpha: f32| {
        let mut material = cad_default_material();
        material.albedo.w = alpha;
        GeometrySceneChunk::indexed_triangles(
            id,
            vec![
                vertex([0.0, 0.0, 0.0], [0.8, 0.8, 0.8, alpha], [0.0, 0.0, 1.0]),
                vertex([1.0, 0.0, 0.0], [0.8, 0.8, 0.8, alpha], [0.0, 0.0, 1.0]),
                vertex([0.0, 1.0, 0.0], [0.8, 0.8, 0.8, alpha], [0.0, 0.0, 1.0]),
            ],
            vec![0, 1, 2],
            material,
        )
    };
    let scene = |chunks| GeometryScene::new("scene", 1, chunks);
    // Glass among opaque parts stays blended on its own; the rest stays solid.
    assert!(!scene_authored_as_xray(&scene(vec![
        surface("skin", 1.0),
        surface("glass", 0.35)
    ])));
    assert!(scene_authored_as_xray(&scene(vec![
        surface("a", 0.38),
        surface("b", 0.38)
    ])));
    assert!(!scene_authored_as_xray(&scene(Vec::new())));
}

#[test]
fn log_grid_values_follow_decades_inside_limits() {
    assert_eq!(
        PlotRenderer::log_grid_values(10.0, 1000.0, false),
        vec![10.0, 100.0, 1000.0]
    );
    assert_eq!(
        PlotRenderer::log_grid_values(15.0, 45.0, true),
        vec![20.0, 30.0, 40.0]
    );
    assert!(PlotRenderer::log_grid_values(-1.0, 100.0, false).is_empty());

    let mut lines = Vec::new();
    PlotRenderer::push_vertical_grid_lines_at(
        &mut lines,
        &[10.],
        (1., 100.),
        (1., 1000.),
        Vec4::ONE,
    );
    PlotRenderer::push_horizontal_grid_lines_at(
        &mut lines,
        &[100.],
        (1., 1000.),
        (1., 100.),
        Vec4::ONE,
    );
    grid_2d::style_major_grid(
        &mut lines,
        crate::plots::LineStyle::Dotted,
        (640, 480),
        None,
    );
    assert_eq!(lines[0].tex_coords, [0., -2.]);
    assert_eq!(lines[1].tex_coords, [480., -2.]);
    assert_eq!(lines[2].tex_coords, [0., -2.]);
    assert_eq!(lines[3].tex_coords, [640., -2.]);
}
use crate::plots::{figure::PlotElement, Figure, PatchPlot};

#[test]
fn indexed_renderer_respects_cleared_draw_calls_and_index_ranges() {
    assert!(indexed_draw_ranges(&[], 6).is_empty());
    let calls = [DrawCall {
        vertex_offset: 0,
        vertex_count: 4,
        index_offset: Some(2),
        index_count: Some(3),
        instance_count: 2,
    }];
    assert_eq!(indexed_draw_ranges(&calls, 6), vec![(2..5, 0..2)]);
}

fn patch_element(vertices: Vec<Vec3>) -> PlotElement {
    PlotElement::Patch(PatchPlot::new(vertices, vec![vec![0, 1, 2]]).unwrap())
}

#[test]
fn patch_3d_detection_preserves_small_scene_depth() {
    let patch = patch_element(vec![
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(1.0e-4, 0.0, 0.0),
        Vec3::new(0.0, 1.0e-4, 1.0e-8),
    ]);

    assert!(patch.is_3d_content());
}

#[test]
fn patch_3d_detection_ignores_large_scene_relative_noise() {
    let patch = patch_element(vec![
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(1.0e6, 0.0, 0.0),
        Vec3::new(0.0, 1.0e6, 0.5),
    ]);

    assert!(!patch.is_3d_content());
}

#[test]
fn applies_z_limits_to_3d_display_bounds() {
    let mut figure = Figure::new();
    figure.set_axes_z_limits(0, Some((-2.0, 3.0)));
    let bounds = BoundingBox::new(Vec3::new(-1.0, -1.0, -10.0), Vec3::new(1.0, 1.0, 10.0));

    let limited = PlotRenderer::apply_3d_display_limits_to_bounds(bounds, Some(&figure), 0);

    assert_eq!(limited.min.z, -2.0);
    assert_eq!(limited.max.z, 3.0);
    assert_eq!(limited.min.x, -1.0);
    assert_eq!(limited.max.x, 1.0);
}

#[test]
fn applies_data_aspect_ratio_to_3d_display_bounds() {
    let mut figure = Figure::new();
    figure.set_axes_data_aspect_ratio(0, [1.0, 2.0, 4.0], "manual");
    let bounds = BoundingBox::new(Vec3::ZERO, Vec3::new(1.0, 2.0, 1.0));

    let display = PlotRenderer::apply_3d_display_limits_to_bounds(bounds, Some(&figure), 0);

    // A fixed data aspect keeps the limits; the axis scale carries the aspect.
    assert_eq!(display.min, Vec3::ZERO);
    assert_eq!(display.max, Vec3::new(1.0, 2.0, 1.0));
}

#[test]
fn data_aspect_scales_one_data_unit_per_axis_without_moving_limits() {
    // daspect([1 2 4]) over a 1 x 2 x 1 box: units = max(1/1, 2/2, 1/4) = 1, so one data
    // unit is 1, 2 and 4 box units long along x, y and z.
    let scale = data_aspect_axis_scale(Vec3::new(1.0, 2.0, 1.0), [1.0, 2.0, 4.0]);
    assert!((scale - Vec3::new(1.0, 0.5, 0.25)).abs().max_element() < 1.0e-6);
    // axis equal on a flat 2320 x 1320 x 220 mm pack: one shared scale, no cube.
    let scale = data_aspect_axis_scale(Vec3::new(2320.0, 1320.0, 220.0), [1.0; 3]);
    assert!((scale - Vec3::splat(1.0 / 2320.0)).abs().max_element() < 1.0e-9);
}

#[test]
fn degenerate_z_bounds_remain_finite_for_3d_display_bounds() {
    let figure = Figure::new();
    let bounds = BoundingBox::new(Vec3::new(-2.0, -2.0, 0.0), Vec3::new(2.0, 2.0, 0.0));

    // Figure metadata applies its default tick-aligned axis limits. The
    // metadata-free fallback instead supplies the minimum camera span.
    for (figure, z_min, z_max) in [(Some(&figure), -0.6, 0.6), (None, -0.05, 0.05)] {
        let display = PlotRenderer::apply_3d_display_limits_to_bounds(bounds, figure, 0);
        assert!(PlotRenderer::bounds_are_finite(display));
        assert_eq!(display.min.z, z_min);
        assert_eq!(display.max.z, z_max);
        assert_eq!(display.min.x, bounds.min.x);
        assert_eq!(display.max.x, bounds.max.x);
        assert_eq!(display.min.y, bounds.min.y);
        assert_eq!(display.max.y, bounds.max.y);
    }
}

#[test]
fn geometry_scene_view_presets_map_to_camera_presets() {
    assert_eq!(
        geometry_scene_view_preset_to_camera(GeometrySceneViewPreset::Isometric),
        CameraViewPreset::Perspective
    );
    assert_eq!(
        geometry_scene_view_preset_to_camera(GeometrySceneViewPreset::Front),
        CameraViewPreset::Front
    );
    assert_eq!(
        geometry_scene_view_preset_to_camera(GeometrySceneViewPreset::Top),
        CameraViewPreset::Top
    );
}

#[test]
fn positive_log_bounds_preserve_valid_positive_range() {
    assert_eq!(
        crate::plots::figure::positive_log_bounds(1.0, 100.0),
        (1.0, 100.0)
    );
}

#[test]
fn positive_log_bounds_recover_from_nonpositive_lower_bound() {
    let (lo, hi) = crate::plots::figure::positive_log_bounds(-10.0, 100.0);

    assert!(lo > 0.0);
    assert_eq!(hi, 100.0);
    assert!(lo < hi);
}

#[test]
fn axes_view_contract_tracks_subplot_limits() {
    let mut base = Figure::new();
    base.set_subplot_grid(2, 1);
    let mut limited = base.clone();
    limited.set_axes_limits(0, Some((0.0, 30.0)), None);
    limited.set_axes_limits(1, Some((200.0, 450.0)), None);

    let base_contract = PlotRenderer::axes_view_contract_for_figure(&base);
    let limited_contract = PlotRenderer::axes_view_contract_for_figure(&limited);

    assert_ne!(base_contract, limited_contract);
    assert_eq!(limited_contract.axes[0].x_limits, Some((0.0, 30.0)));
    assert_eq!(limited_contract.axes[1].x_limits, Some((200.0, 450.0)));
}

#[test]
fn figure_level_minor_grid_survives_default_axes_metadata() {
    let mut figure = Figure::new();
    figure.minor_grid_enabled = true;

    assert!(!figure.axes_metadata(0).unwrap().minor_grid_enabled);
    assert!(PlotRenderer::minor_grid_for_axes(
        Some(&figure),
        figure.minor_grid_enabled,
        0
    ));
}

#[test]
fn explicit_axes_minor_grid_false_overrides_figure_level_minor_grid() {
    let mut figure = Figure::new();
    figure.minor_grid_enabled = true;
    figure.set_axes_minor_grid_enabled(0, false);

    let meta = figure.axes_metadata(0).unwrap();
    assert!(!meta.minor_grid_enabled);
    assert!(meta.minor_grid_explicit);
    assert!(!PlotRenderer::minor_grid_for_axes(
        Some(&figure),
        figure.minor_grid_enabled,
        0
    ));
}
