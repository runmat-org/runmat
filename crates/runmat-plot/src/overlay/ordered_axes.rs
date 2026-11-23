//! Composite an existing axes render at the selected app child's paint slot.
//! All host geometry stays in one egui painter frame. A clipped slot samples
//! only the visible texels of the original projection; it never scales the
//! whole projection into a smaller rectangle.

use crate::core::plot_renderer::{PlotRenderConfig, PlotRenderer};
use egui::{
    epaint::{ClippedShape, PaintCallback, Shape},
    Rect,
};
use runmat_accelerate_api::WgpuEmission;
use std::{collections::HashMap, error::Error, sync::Arc};
use wgpu::util::DeviceExt;

/// One frame-local anchor inserted by the ordinary app child paint traversal.
pub(crate) struct GridAxesAnchor(pub(crate) usize);

pub(crate) fn anchor(index: usize, cell: Rect) -> Shape {
    Shape::Callback(PaintCallback {
        rect: cell,
        callback: Arc::new(GridAxesAnchor(index)),
    })
}

/// Existing panel paint, including the individually clipped ruler shapes.
#[derive(Debug)]
pub(crate) struct OrderedAxesPaint {
    pub(crate) index: usize,
    pub(crate) plot: Rect,
    pub(crate) clip: Rect,
    pub(crate) decorations: Vec<ClippedShape>,
}

/// Move the panel renderer's existing vector shapes into its earlier child
/// slot. Keep each original clip; flattening them into a Shape::Vec loses
/// the separate inner scissor used by chart decorations.
pub(crate) struct DecorationCapture {
    layer: egui::LayerId,
    first: usize,
}

impl DecorationCapture {
    pub(crate) fn begin(ui: &egui::Ui) -> Self {
        let layer = ui.painter().layer_id();
        let first = ui
            .ctx()
            .graphics_mut(|graphics| graphics.entry(layer).next_idx().0);
        Self { layer, first }
    }

    pub(crate) fn finish(self, ui: &egui::Ui) -> Vec<ClippedShape> {
        ui.ctx().graphics_mut(|graphics| {
            let list = graphics.entry(self.layer);
            let last = list.next_idx().0;
            let decorations = list.all_entries().skip(self.first).cloned().collect();
            for idx in self.first..last {
                list.reset_shape(egui::layers::ShapeIdx(idx));
            }
            decorations
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TilePixels {
    origin: [i32; 2],
    extent: (u32, u32),
}

impl TilePixels {
    fn from_rect(rect: Rect, pixels_per_point: f32, maximum_dimension: u32) -> Option<Self> {
        let pixel = |coordinate: f32| {
            let value = (f64::from(coordinate) * f64::from(pixels_per_point)).round();
            (value.is_finite() && value >= f64::from(i32::MIN) && value <= f64::from(i32::MAX))
                .then_some(value as i32)
        };
        let [left, top, right, bottom] = [
            pixel(rect.left())?,
            pixel(rect.top())?,
            pixel(rect.right())?,
            pixel(rect.bottom())?,
        ];
        let width = u32::try_from(i64::from(right) - i64::from(left)).ok()?;
        let height = u32::try_from(i64::from(bottom) - i64::from(top)).ok()?;
        if width == 0 || height == 0 || width > maximum_dimension || height > maximum_dimension {
            return None;
        }
        Some(Self {
            origin: [left, top],
            extent: (width, height),
        })
    }
}

pub(crate) fn visible_viewport(
    rect: Rect,
    pixels_per_point: f32,
    screen: [u32; 2],
) -> (u32, u32, u32, u32) {
    if !(pixels_per_point.is_finite() && pixels_per_point > 0.0) {
        return (0, 0, 0, 0);
    }
    let screen_rect = Rect::from_min_size(
        egui::Pos2::ZERO,
        egui::vec2(
            screen[0] as f32 / pixels_per_point,
            screen[1] as f32 / pixels_per_point,
        ),
    );
    let Some(tile) = TilePixels::from_rect(rect.intersect(screen_rect), pixels_per_point, u32::MAX)
    else {
        return (0, 0, 0, 0);
    };
    (
        tile.origin[0] as u32,
        tile.origin[1] as u32,
        tile.extent.0,
        tile.extent.1,
    )
}

/// The callback itself carries no GPU object. The same surface's existing
/// egui callback resources own its bounded frame textures on every platform.
struct AxisTileCallback(usize);

#[derive(Default)]
struct AxisTileFrame(HashMap<usize, AxisTile>);

struct AxisTile {
    spec: TilePixels,
    color: wgpu::Texture,
    view: wgpu::TextureView,
    offset: wgpu::Buffer,
    binding: wgpu::BindGroup,
}

impl AxisTile {
    fn new(device: &wgpu::Device, blit: &AxisTilePipeline, spec: TilePixels) -> Self {
        let format = blit.format;
        let color = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("grid axes resolved color"),
            size: wgpu::Extent3d {
                width: spec.extent.0,
                height: spec.extent.1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = color.create_view(&wgpu::TextureViewDescriptor::default());
        let offset = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("grid axes viewport origin"),
            contents: bytemuck::cast_slice(&[spec.origin[0], spec.origin[1], 0, 0]),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let binding = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("grid axes frame tile"),
            layout: &blit.binding,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: offset.as_entire_binding(),
                },
            ],
        });
        Self {
            spec,
            color,
            view,
            offset,
            binding,
        }
    }

    fn move_to(&mut self, queue: &wgpu::Queue, origin: [i32; 2]) {
        if self.spec.origin != origin {
            queue.write_buffer(
                &self.offset,
                0,
                bytemuck::cast_slice(&[origin[0], origin[1], 0, 0]),
            );
            self.spec.origin = origin;
        }
    }
}

impl egui_wgpu::CallbackTrait for AxisTileCallback {
    fn paint(
        &self,
        _: egui::epaint::PaintCallbackInfo,
        pass: &mut wgpu::RenderPass<'static>,
        resources: &egui_wgpu::CallbackResources,
    ) {
        let Some(blit) = resources.get::<AxisTilePipeline>() else {
            return;
        };
        let Some(tile) = resources
            .get::<AxisTileFrame>()
            .and_then(|frame| frame.0.get(&self.0))
        else {
            return;
        };
        // egui has already bound the same physical viewport and the original
        // per-child clip rectangle for this paint callback.
        pass.set_pipeline(&blit.pipeline);
        pass.set_bind_group(0, &tile.binding, &[]);
        pass.draw(0..3, 0..1);
    }
}

struct AxisTilePipeline {
    format: wgpu::TextureFormat,
    binding: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
}

impl AxisTilePipeline {
    fn new(device: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        let binding = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("grid axes tile binding"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: std::num::NonZeroU64::new(16),
                    },
                    count: None,
                },
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("grid axes tile compositor layout"),
            bind_group_layouts: &[&binding],
            push_constant_ranges: &[],
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("grid axes tile compositor"),
            source: wgpu::ShaderSource::Wgsl(include_str!("ordered_axes.wgsl").into()),
        });
        let pipeline = device.create_render_pipeline(&crate::wgpu_compat::wgpu_render_pipeline_descriptor! {
            label: Some("grid axes tile compositor"),
            layout: Some(&layout),
            vertex: crate::wgpu_compat::wgpu_vertex_state!(&shader, "vs_main", &[]),
            fragment: Some(crate::wgpu_compat::wgpu_fragment_state!(&shader, "fs_main", &[Some(wgpu::ColorTargetState {
                format,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })])),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
        });
        Self {
            format,
            binding,
            pipeline,
        }
    }
}

/// Populate the existing host encoder before egui draws any widget. The
/// opaque same-format tile is then drawn *among* egui commands, not beneath
/// the whole overlay. Frame work is independent of native/window ownership.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prepare(
    emission: &WgpuEmission<'_>,
    encoder: &mut wgpu::CommandEncoder,
    renderer: &mut PlotRenderer,
    egui: &mut egui_wgpu::Renderer,
    config: &PlotRenderConfig,
    pixels_per_point: f32,
    screen_px: [u32; 2],
    shapes: Vec<ClippedShape>,
    painted: Vec<OrderedAxesPaint>,
) -> Result<Vec<ClippedShape>, Box<dyn Error>> {
    let resources = &mut egui.callback_resources;
    let mut previous = resources.remove::<AxisTileFrame>().unwrap_or_default();
    if painted.is_empty() {
        return Ok(expand_anchors(shapes, Vec::new()));
    }
    if !pixels_per_point.is_finite() || pixels_per_point <= 0.0 || screen_px.contains(&0) {
        return Err("grid axes needs a finite painted screen".into());
    }
    let format = renderer.wgpu_renderer.surface_config.format;
    if !matches!(
        format,
        wgpu::TextureFormat::Bgra8Unorm
            | wgpu::TextureFormat::Bgra8UnormSrgb
            | wgpu::TextureFormat::Rgba8Unorm
            | wgpu::TextureFormat::Rgba8UnormSrgb
    ) {
        return Err("ordered app axes needs an RGBA8/BGRA8 surface format".into());
    }
    let device = emission.device();
    let maximum_dimension = device.limits().max_texture_dimension_2d;
    let screen = Rect::from_min_size(
        egui::Pos2::ZERO,
        egui::vec2(
            screen_px[0] as f32 / pixels_per_point,
            screen_px[1] as f32 / pixels_per_point,
        ),
    );
    renderer.wgpu_renderer.ensure_msaa(config.msaa_samples);
    let samples = u64::from(renderer.wgpu_renderer.msaa_sample_count);
    // Include resolved color, matching depth, and optional MSAA color.
    let bytes_per_pixel = 4 * (1 + samples + if samples > 1 { samples } else { 0 });
    const MAX_FRAME_TILE_BYTES: u64 = 384 * 1024 * 1024;
    let mut charged = 0_u64;
    let mut measured = Vec::new();
    for axes in painted {
        let visible = axes.plot.intersect(axes.clip).intersect(screen);
        if measured.iter().any(
            |(prior, _, _): &(OrderedAxesPaint, Option<TilePixels>, Rect)| {
                prior.index == axes.index
            },
        ) {
            return Err("grid axes appears in two paint slots".into());
        }
        let (_, _, visible_width, visible_height) =
            visible_viewport(visible, pixels_per_point, screen_px);
        let tile = if visible_width > 0 && visible_height > 0 {
            let tile = TilePixels::from_rect(axes.plot, pixels_per_point, maximum_dimension)
                .ok_or("grid axes plot exceeded the device's tile dimensions")?;
            charged = charged
                .checked_add(
                    u64::from(tile.extent.0)
                        .checked_mul(u64::from(tile.extent.1))
                        .and_then(|units| units.checked_mul(bytes_per_pixel))
                        .ok_or("grid axes tile allocation overflowed")?,
                )
                .filter(|amount| *amount <= MAX_FRAME_TILE_BYTES)
                .ok_or("grid axes paint exceeds the frame tile budget")?;
            Some(tile)
        } else {
            None
        };
        measured.push((axes, tile, visible));
    }
    let mut axes_sizes = vec![(1, 1); renderer.figure_axes_count()];
    for (axes, tile, _) in &measured {
        if let Some(tile) = tile {
            *axes_sizes
                .get_mut(axes.index)
                .ok_or("painted axes slot retired")? = tile.extent;
        }
    }
    renderer.ensure_scene_viewport_dependent_geometry_for_axes(emission, &axes_sizes);
    previous.0.retain(|index, old| {
        old.color.format() == format
            && measured.iter().any(|(paint, tile, _)| {
                paint.index == *index && tile.is_some_and(|tile| tile.extent == old.spec.extent)
            })
    });
    if resources
        .get::<AxisTilePipeline>()
        .is_none_or(|blit| blit.format != format)
    {
        resources.insert(AxisTilePipeline::new(device, format));
    }
    let blit = resources
        .get::<AxisTilePipeline>()
        .expect("selected axis compositor");
    let mut bindings = HashMap::new();
    let mut replacements = Vec::new();
    for (axes, tile, visible) in measured {
        let mut chunk = Vec::new();
        if let Some(spec) = tile {
            let mut tile = previous
                .0
                .remove(&axes.index)
                .unwrap_or_else(|| AxisTile::new(device, blit, spec));
            tile.move_to(emission.queue(), spec.origin);
            // The old allocation may be reusable, but its content never
            // certifies this frame or a replacement axes in the same slot.
            renderer.render_app_grid_axes_tile(
                emission,
                encoder,
                axes.index,
                &tile.view,
                spec.extent,
                config,
            )?;
            bindings.insert(axes.index, tile);
            chunk.push(ClippedShape {
                clip_rect: visible,
                shape: Shape::Callback(egui_wgpu::Callback::new_paint_callback(
                    visible,
                    AxisTileCallback(axes.index),
                )),
            });
        }
        chunk.extend(axes.decorations);
        replacements.push((axes.index, chunk));
    }
    resources.insert(AxisTileFrame(bindings));
    Ok(expand_anchors(shapes, replacements))
}

fn expand_anchors(
    shapes: Vec<ClippedShape>,
    replacements: Vec<(usize, Vec<ClippedShape>)>,
) -> Vec<ClippedShape> {
    let mut replacements: HashMap<_, _> = replacements.into_iter().collect();
    let mut out = Vec::with_capacity(shapes.len());
    for shape in shapes {
        let anchor = match &shape.shape {
            Shape::Callback(callback) => callback.callback.downcast_ref::<GridAxesAnchor>(),
            _ => None,
        };
        if let Some(anchor) = anchor {
            // A multi-pass egui frame can leave a different pass's anchor
            // discarded. Never append its children at the end of the frame.
            if let Some(chunk) = replacements.remove(&anchor.0) {
                out.extend(chunk);
            }
        } else {
            out.push(shape);
        }
    }
    out
}
