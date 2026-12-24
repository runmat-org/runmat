//! Draws a frame on the graphics card, in one pass.

use super::batch::{Capsule, Corner, Letter};
use super::buffers::{Buffer, Buffers};
use super::frame::{Draw, Frame, Shapes, Source};
use super::plane::Plane;
use super::text::picture::Picture;
use bytemuck::{Pod, Zeroable};
use std::collections::HashMap;
use wgpu::util::DeviceExt;
use wgpu::{BufferUsages as Usage, ShaderStages, TextureUsages, VertexFormat};

const SAMPLES: u32 = 4;
const DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
/// Every device lets a uniform start at a multiple of this many bytes.
const PAINT_STEP: usize = 256;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Paint {
    color: [f32; 4],
    dash: [f32; 4],
    half_width: f32,
    depth: f32,
    kind: u32,
    dashed: u32,
    axes: [f32; 4],
    at: [f32; 4],
    bounds: [f32; 4],
}

/// The pipelines and buffers for one plane. The buffers follow the plane's shapes when told to.
pub struct PlanePainter {
    device: wgpu::Device,
    queue: wgpu::Queue,
    fill: wgpu::RenderPipeline,
    line: wgpu::RenderPipeline,
    letter: wgpu::RenderPipeline,
    picture: wgpu::RenderPipeline,
    ink_layout: wgpu::BindGroupLayout,
    /// The host's pictures on the card, by text.
    inks: HashMap<String, wgpu::BindGroup>,
    view_layout: wgpu::BindGroupLayout,
    paint_layout: wgpu::BindGroupLayout,
    format: wgpu::TextureFormat,
    drawing: Shelf,
    raised: Shelf,
    screen: Grown,
    frame: Grown,
    places: Grown,
    paints: Grown,
    curves: Grown,
    curve_count: usize,
    targets: Option<(u32, u32, wgpu::TextureView, wgpu::TextureView)>,
}

struct Shelf {
    capsules: Grown,
    corners: Grown,
    letters: Grown,
    /// The state of the plane's buffers these hold.
    state: Option<u64>,
}

/// A buffer replaced by a larger one when what it holds outgrows it.
struct Grown {
    buffer: wgpu::Buffer,
    usage: Usage,
}

impl Grown {
    fn new(device: &wgpu::Device, usage: Usage) -> Self {
        Self {
            buffer: Self::make(device, usage, 256),
            usage,
        }
    }

    fn make(device: &wgpu::Device, usage: Usage, size: u64) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("plane"),
            size,
            usage: usage | Usage::COPY_DST,
            mapped_at_creation: false,
        })
    }

    fn write(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, bytes: &[u8]) {
        let size = bytes.len() as u64;
        if size > self.buffer.size() {
            self.buffer = Self::make(device, self.usage, size.next_power_of_two());
        }
        if size > 0 {
            queue.write_buffer(&self.buffer, 0, bytes);
        }
    }

    /// Brings the copy up to `from`: only the stretches last written when it has the rest.
    fn follow<T: Pod>(
        &mut self,
        (device, queue): (&wgpu::Device, &wgpu::Queue),
        from: &Buffer<T>,
        has_rest: bool,
    ) {
        let bytes: &[u8] = bytemuck::cast_slice(&from.all);
        if !has_rest || bytes.len() as u64 > self.buffer.size() {
            self.write(device, queue, bytes);
            return;
        }
        let size = std::mem::size_of::<T>();
        // Spans written one after another go up in one piece.
        for next in from.written.chunk_by(|a, b| a.end == b.start) {
            let range = next[0].start..next[next.len() - 1].end;
            let [start, end] = [range.start, range.end].map(|v| v as usize * size);
            queue.write_buffer(&self.buffer, start as u64, &bytes[start..end]);
        }
    }
}

impl Shelf {
    fn new(device: &wgpu::Device) -> Self {
        let new = || Grown::new(device, Usage::VERTEX);
        Self {
            capsules: new(),
            corners: new(),
            letters: new(),
            state: None,
        }
    }

    fn follow(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, shapes: &Buffers) {
        if self.state == Some(shapes.state) {
            return;
        }
        let has_rest = shapes.from.is_some() && shapes.from == self.state;
        let to = (device, queue);
        self.capsules.follow(to, &shapes.capsules, has_rest);
        self.corners.follow(to, &shapes.corners, has_rest);
        self.letters.follow(to, &shapes.letters, has_rest);
        self.state = Some(shapes.state);
    }
}

fn layout(
    device: &wgpu::Device,
    uses: &[(ShaderStages, wgpu::BufferBindingType, bool)],
) -> wgpu::BindGroupLayout {
    let entries: Vec<_> = uses
        .iter()
        .enumerate()
        .map(|(i, (visibility, ty, moves))| wgpu::BindGroupLayoutEntry {
            binding: i as u32,
            visibility: *visibility,
            ty: wgpu::BindingType::Buffer {
                ty: *ty,
                has_dynamic_offset: *moves,
                min_binding_size: None,
            },
            count: None,
        })
        .collect();
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("plane"),
        entries: &entries,
    })
}

impl PlanePainter {
    pub fn new(device: wgpu::Device, queue: wgpu::Queue, format: wgpu::TextureFormat) -> Self {
        let uniform = wgpu::BufferBindingType::Uniform;
        let storage = wgpu::BufferBindingType::Storage { read_only: true };
        let both = ShaderStages::VERTEX_FRAGMENT;
        let view_layout = layout(
            &device,
            &[
                (both, uniform, false),
                (ShaderStages::VERTEX, storage, false),
                (ShaderStages::FRAGMENT, storage, false),
            ],
        );
        let paint_layout = layout(&device, &[(both, uniform, true)]);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("plane"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shader.wgsl").into()),
        });
        let ink_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("plane picture"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let layouts = [&view_layout, &paint_layout, &ink_layout];
        let [shapes_layout, picture_layout] = [&layouts[..2], &layouts[..]].map(|groups| {
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("plane"),
                bind_group_layouts: groups,
                push_constant_ranges: &[],
            })
        });
        let make = |name: [&str; 2], stride: usize, formats: &[VertexFormat], once: bool| {
            let mut offset = 0;
            let attributes: Vec<_> = formats
                .iter()
                .enumerate()
                .map(|(i, format)| {
                    let at = offset;
                    offset += format.size();
                    wgpu::VertexAttribute {
                        format: *format,
                        offset: at,
                        shader_location: i as u32,
                    }
                })
                .collect();
            let (step_mode, topology) = if stride == std::mem::size_of::<Corner>() {
                let list = wgpu::PrimitiveTopology::TriangleList;
                (wgpu::VertexStepMode::Vertex, list)
            } else {
                let strip = wgpu::PrimitiveTopology::TriangleStrip;
                (wgpu::VertexStepMode::Instance, strip)
            };
            let buffers = [wgpu::VertexBufferLayout {
                array_stride: stride as u64,
                step_mode,
                attributes: &attributes,
            }];
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(name[0]),
                layout: Some(if formats.is_empty() {
                    &picture_layout
                } else {
                    &shapes_layout
                }),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some(name[0]),
                    compilation_options: Default::default(),
                    buffers: if formats.is_empty() { &[] } else { &buffers },
                },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some(name[1]),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState {
                    topology,
                    ..Default::default()
                },
                // Shapes of one draw share a depth, so a sample already painted is left alone.
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH,
                    depth_write_enabled: once,
                    depth_compare: if once {
                        wgpu::CompareFunction::Greater
                    } else {
                        wgpu::CompareFunction::Always
                    },
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: wgpu::MultisampleState {
                    count: SAMPLES,
                    ..Default::default()
                },
                multiview: None,
                cache: None,
            })
        };
        use VertexFormat::{Float32, Float32x2, Float32x4, Uint32, Uint32x2};
        let fill = make(
            ["fill_vertex", "fill_pixel"],
            std::mem::size_of::<Corner>(),
            &[Float32x2, Uint32],
            true,
        );
        let line = make(
            ["line_vertex", "line_pixel"],
            std::mem::size_of::<Capsule>(),
            &[Float32x2, Float32x2, Float32, Float32, Uint32],
            true,
        );
        let letter = make(
            ["letter_vertex", "letter_pixel"],
            std::mem::size_of::<Letter>(),
            &[Float32x4, Float32x2, Uint32x2, Float32x4, Uint32],
            false,
        );
        let picture = make(["picture_vertex", "picture_pixel"], 0, &[], false);
        Self {
            picture,
            ink_layout,
            inks: HashMap::new(),
            fill,
            line,
            letter,
            view_layout,
            paint_layout,
            format,
            drawing: Shelf::new(&device),
            raised: Shelf::new(&device),
            screen: Grown::new(&device, Usage::VERTEX),
            frame: Grown::new(&device, Usage::UNIFORM),
            places: Grown::new(&device, Usage::STORAGE),
            paints: Grown::new(&device, Usage::UNIFORM),
            curves: Grown::new(&device, Usage::STORAGE),
            curve_count: 0,
            targets: None,
            device,
            queue,
        }
    }

    /// Takes the drawing's shapes after an edit.
    pub fn take_drawing(&mut self, plane: &Plane) {
        let shapes = &plane.drawing.buffers;
        self.drawing.follow(&self.device, &self.queue, shapes);
        self.take_raised(plane);
    }

    /// Takes the highlighted, hovered and selected shapes after a change to them.
    pub fn take_raised(&mut self, plane: &Plane) {
        let shapes = &plane.raised_buffers;
        self.raised.follow(&self.device, &self.queue, shapes);
        let curves = plane.font.curves();
        if curves.len() != self.curve_count {
            // They only grow, but a new letter is rare and all of them are small.
            self.curve_count = curves.len();
            let bytes = bytemuck::cast_slice(curves);
            self.curves.write(&self.device, &self.queue, bytes);
        }
    }

    /// Puts a line the host drew on the card.
    pub fn take_picture(&mut self, text: &str, picture: &Picture) {
        let size = wgpu::Extent3d {
            width: picture.width,
            height: picture.height,
            depth_or_array_layers: 1,
        };
        let texture = self.device.create_texture_with_data(
            &self.queue,
            &wgpu::TextureDescriptor {
                label: Some("plane picture"),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::R8Unorm,
                usage: TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            &picture.ink,
        );
        let sampler = self.device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("plane picture"),
            layout: &self.ink_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(
                        &texture.create_view(&Default::default()),
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
            ],
        });
        self.inks.insert(text.to_string(), group);
    }

    fn targets(&mut self, [w, h]: [u32; 2]) {
        if self.targets.as_ref().is_some_and(|t| (t.0, t.1) == (w, h)) {
            return;
        }
        let make = |format| {
            let texture = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("plane"),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: SAMPLES,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            });
            texture.create_view(&Default::default())
        };
        self.targets = Some((w, h, make(self.format), make(DEPTH)));
    }

    /// Draws `frame` on `target`, which is `size` device pixels across and down.
    pub fn draw(
        &mut self,
        plane: &Plane,
        frame: &Frame,
        target: &wgpu::TextureView,
        size: [u32; 2],
    ) {
        self.targets(size);
        let (device, queue) = (&self.device, &self.queue);
        let view = [
            size[0] as f32,
            size[1] as f32,
            frame.hatch[0],
            frame.hatch[1],
        ];
        self.frame.write(device, queue, bytemuck::cast_slice(&view));
        let bytes = bytemuck::cast_slice(&frame.places);
        self.places.write(device, queue, bytes);
        let bytes = bytemuck::cast_slice(&frame.screen);
        self.screen.write(device, queue, bytes);
        let mut paints = vec![0_u8; frame.draws.len() * PAINT_STEP];
        for (i, draw) in frame.draws.iter().enumerate() {
            let placed = draw.picture.as_ref().and_then(|(text, placed)| {
                let p = plane.pictures.get(text)?;
                Some((placed.axes, placed.at, bounds(p)))
            });
            let (axes, at, bounds) = placed.unwrap_or_default();
            let paint = Paint {
                axes,
                at: [at[0], at[1], 0.0, 0.0],
                bounds,
                color: draw.color,
                dash: draw.dash.unwrap_or([0.0; 4]),
                half_width: draw.half,
                depth: (i + 1) as f32 / (frame.draws.len() + 1) as f32,
                kind: u32::from(matches!(draw.shapes, Shapes::Hatch | Shapes::Rim)),
                dashed: u32::from(draw.dash.is_some()),
            };
            let bytes = bytemuck::bytes_of(&paint);
            paints[i * PAINT_STEP..i * PAINT_STEP + bytes.len()].copy_from_slice(bytes);
        }
        self.paints.write(device, queue, &paints);

        let bind = |layout, buffers: &[wgpu::BindingResource]| {
            let entries: Vec<_> = buffers
                .iter()
                .enumerate()
                .map(|(i, resource)| wgpu::BindGroupEntry {
                    binding: i as u32,
                    resource: resource.clone(),
                })
                .collect();
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("plane"),
                layout,
                entries: &entries,
            })
        };
        let view = bind(
            &self.view_layout,
            &[
                self.frame.buffer.as_entire_binding(),
                self.places.buffer.as_entire_binding(),
                self.curves.buffer.as_entire_binding(),
            ],
        );
        let paint = bind(
            &self.paint_layout,
            &[wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &self.paints.buffer,
                offset: 0,
                size: wgpu::BufferSize::new(std::mem::size_of::<Paint>() as u64),
            })],
        );
        let Some((_, _, color, depth)) = &self.targets else {
            return;
        };
        let [r, g, b, a] = frame.background.map(f64::from);
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("plane"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: color,
                    resolve_target: Some(target),
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color { r, g, b, a }),
                        store: wgpu::StoreOp::Discard,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.0),
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            pass.set_bind_group(0, &view, &[]);
            let mut last = None;
            for (i, draw) in frame.draws.iter().enumerate() {
                if let Some((text, _)) = &draw.picture {
                    last = None;
                    if let Some(ink) = self.inks.get(text) {
                        pass.set_pipeline(&self.picture);
                        pass.set_bind_group(1, &paint, &[(i * PAINT_STEP) as u32]);
                        pass.set_bind_group(2, ink, &[]);
                        pass.draw(0..4, 0..1);
                    }
                    continue;
                }
                let using = (draw.source, stage(draw));
                if last != Some(using) {
                    last = Some(using);
                    let (pipeline, buffer) = self.stage(draw);
                    pass.set_pipeline(pipeline);
                    pass.set_vertex_buffer(0, buffer.slice(..));
                }
                pass.set_bind_group(1, &paint, &[(i * PAINT_STEP) as u32]);
                for run in &draw.runs {
                    if using.1 == 0 {
                        pass.draw(run.range.clone(), 0..1);
                    } else {
                        pass.draw(0..4, run.range.clone());
                    }
                }
            }
        }
        queue.submit([encoder.finish()]);
    }

    fn stage(&self, draw: &Draw) -> (&wgpu::RenderPipeline, &wgpu::Buffer) {
        let shelf = match draw.source {
            Source::Raised => &self.raised,
            _ => &self.drawing,
        };
        match stage(draw) {
            0 => (&self.fill, &shelf.corners.buffer),
            1 if draw.source == Source::Screen => (&self.line, &self.screen.buffer),
            1 => (&self.line, &shelf.capsules.buffer),
            _ => (&self.letter, &shelf.letters.buffer),
        }
    }
}

/// A picture's left, bottom, right and top from where its line starts, in its own pixels, y up.
pub(super) fn bounds(p: &Picture) -> [f32; 4] {
    let [x, y] = p.origin;
    [-x, y - p.height as f32, p.width as f32 - x, y]
}

/// Which pipeline a draw goes through: fills, lines or letters.
fn stage(draw: &Draw) -> u8 {
    match draw.shapes {
        Shapes::Fill | Shapes::Hatch => 0,
        Shapes::Line | Shapes::Rim => 1,
        Shapes::Letters | Shapes::Picture => 2,
    }
}
