//! The renderer's pipeline constructors, one per primitive kind.

use super::*;

fn planar_shader(
    paint: &'static str,
    points: bool,
    sample: Option<&wgpu::BindGroupLayout>,
) -> (wgpu::ShaderSource<'static>, &'static str) {
    if sample.is_some() {
        (
            wgpu::ShaderSource::Wgsl(
                shaders::vertex::planar_fragment_sample::source(points).into(),
            ),
            "fs_sample",
        )
    } else {
        (wgpu::ShaderSource::Wgsl(paint.into()), "fs_main")
    }
}

impl WgpuRenderer {
    /// Create point rendering pipeline
    pub(super) fn create_point_pipeline(
        &self,
        emission: &runmat_accelerate_api::WgpuEmission<'_>,
    ) -> wgpu::RenderPipeline {
        let shader = emission
            .device()
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("Point Billboard Shader"),
                source: wgpu::ShaderSource::Wgsl(shaders::vertex::POINT_BILLBOARD.into()),
            });

        let pipeline_layout =
            emission
                .device()
                .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("Point Pipeline Layout"),
                    bind_group_layouts: &[
                        &self.uniform_bind_group_layout,
                        &self.point_style_bind_group_layout,
                        &self.marker_screen_bind_group_layout,
                    ],
                    push_constant_ranges: &[],
                });

        emission.device()
            .create_render_pipeline(&crate::wgpu_compat::wgpu_render_pipeline_descriptor! {
                label: Some("Point Billboard Pipeline"),
                layout: Some(&pipeline_layout),
                vertex: crate::wgpu_compat::wgpu_vertex_state!(&shader, "vs_main", &[Vertex::desc()]),
                fragment: Some(crate::wgpu_compat::wgpu_fragment_state!(&shader, "fs_main", &[Some(wgpu::ColorTargetState {
                        format: self.surface_config.format,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })])),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    strip_index_format: None,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: None,
                    polygon_mode: wgpu::PolygonMode::Fill,
                    unclipped_depth: false,
                    conservative: false,
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: Self::depth_format(),
                    depth_write_enabled: true,
                    depth_compare: self.depth_compare(),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState {
                    count: self.msaa_sample_count,
                    mask: !0,
                    alpha_to_coverage_enabled: false,
                },
                multiview: None,
            })
    }

    /// Create line rendering pipeline
    pub(super) fn create_line_pipeline(
        &self,
        emission: &runmat_accelerate_api::WgpuEmission<'_>,
    ) -> wgpu::RenderPipeline {
        self.create_camera_line_pipeline(emission, "Line Pipeline", true, self.depth_compare())
    }

    pub(super) fn create_line_no_depth_pipeline(
        &self,
        emission: &runmat_accelerate_api::WgpuEmission<'_>,
    ) -> wgpu::RenderPipeline {
        self.create_camera_line_pipeline(
            emission,
            "Line No Depth Pipeline",
            false,
            wgpu::CompareFunction::Always,
        )
    }

    /// Annotation strokes draw over the scene, or (`depth_tested`) behind the surfaces in front
    /// of them. A depth-tested symbol leans toward the camera by a slope bias, so its root on its
    /// own face isn't lost to that face's depth.
    pub(super) fn create_annotation_stroke_pipeline(
        &self,
        emission: &runmat_accelerate_api::WgpuEmission<'_>,
        depth_tested: bool,
    ) -> wgpu::RenderPipeline {
        let (depth_compare, bias) = if depth_tested {
            let toward_camera = match self.depth_mode {
                crate::core::DepthMode::Standard => -1.0,
                crate::core::DepthMode::ReversedZ => 1.0,
            };
            (
                self.depth_compare(),
                wgpu::DepthBiasState {
                    constant: 0,
                    slope_scale: toward_camera,
                    clamp: 0.0,
                },
            )
        } else {
            (
                wgpu::CompareFunction::Always,
                wgpu::DepthBiasState::default(),
            )
        };
        let shader = emission
            .device()
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("Geometry Annotation Stroke Shader"),
                source: wgpu::ShaderSource::Wgsl(shaders::vertex::ANNOTATION_STROKE.into()),
            });
        let layout = emission
            .device()
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Geometry Annotation Stroke Pipeline Layout"),
                bind_group_layouts: &[
                    &self.uniform_bind_group_layout,
                    &self.marker_screen_bind_group_layout,
                ],
                push_constant_ranges: &[],
            });
        emission.device().create_render_pipeline(&crate::wgpu_compat::wgpu_render_pipeline_descriptor! {
            label: Some("Geometry Annotation Stroke Pipeline"),
            layout: Some(&layout),
            vertex: crate::wgpu_compat::wgpu_vertex_state!(&shader, "vs_main", &[Vertex::desc()]),
            fragment: Some(crate::wgpu_compat::wgpu_fragment_state!(&shader, "fs_main", &[Some(wgpu::ColorTargetState {
                format: self.surface_config.format,
                blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })])),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                polygon_mode: wgpu::PolygonMode::Fill,
                unclipped_depth: false,
                conservative: false,
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: Self::depth_format(),
                depth_write_enabled: false,
                depth_compare,
                stencil: wgpu::StencilState::default(),
                bias,
            }),
            multisample: wgpu::MultisampleState {
                count: self.msaa_sample_count,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            multiview: None,
        })
    }

    pub(super) fn create_camera_line_pipeline(
        &self,
        emission: &runmat_accelerate_api::WgpuEmission<'_>,
        label: &'static str,
        depth_write_enabled: bool,
        depth_compare: wgpu::CompareFunction,
    ) -> wgpu::RenderPipeline {
        self.create_camera_line_pipeline_variant(
            emission,
            label,
            depth_write_enabled,
            depth_compare,
            false,
        )
    }

    /// The camera line pipeline, plain or `instanced` (a second, per-placement vertex buffer:
    /// a CAD prototype's edges drawn as GPU hairlines at every placement).
    pub(super) fn create_camera_line_pipeline_variant(
        &self,
        emission: &runmat_accelerate_api::WgpuEmission<'_>,
        label: &'static str,
        depth_write_enabled: bool,
        depth_compare: wgpu::CompareFunction,
        instanced: bool,
    ) -> wgpu::RenderPipeline {
        let source = if instanced {
            shaders::vertex::line::instanced()
        } else {
            shaders::vertex::LINE.to_string()
        };
        let shader = emission
            .device()
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
        let buffers = if instanced {
            vec![Vertex::desc(), super::InstanceRaw::desc()]
        } else {
            vec![Vertex::desc()]
        };

        let pipeline_layout =
            emission
                .device()
                .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some(label),
                    bind_group_layouts: &[&self.uniform_bind_group_layout],
                    push_constant_ranges: &[],
                });

        emission.device()
            .create_render_pipeline(&crate::wgpu_compat::wgpu_render_pipeline_descriptor! {
                label: Some(label),
                layout: Some(&pipeline_layout),
                vertex: crate::wgpu_compat::wgpu_vertex_state!(&shader, "vs_main", &buffers),
                fragment: Some(crate::wgpu_compat::wgpu_fragment_state!(&shader, "fs_main", &[Some(wgpu::ColorTargetState {
                        format: self.surface_config.format,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })])),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::LineList,
                    strip_index_format: None,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: None,
                    polygon_mode: wgpu::PolygonMode::Fill,
                    unclipped_depth: false,
                    conservative: false,
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: Self::depth_format(),
                    depth_write_enabled,
                    depth_compare,
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState {
                    count: self.msaa_sample_count,
                    mask: !0,
                    alpha_to_coverage_enabled: false,
                },
                multiview: None,
            })
    }

    /// Create optimized direct rendering pipeline for precise viewport mapping
    pub(in crate::core) fn create_direct_line_pipeline(
        &self,
        emission: &runmat_accelerate_api::WgpuEmission<'_>,
        sample: Option<&wgpu::BindGroupLayout>,
    ) -> wgpu::RenderPipeline {
        let (shader_source, fragment) = planar_shader(shaders::vertex::LINE_DIRECT, false, sample);
        let shader = emission
            .device()
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("Direct Line Shader"),
                source: shader_source,
            });

        let mut bindings = [&self.direct_uniform_bind_group_layout; 2];
        if let Some(sample) = sample {
            bindings[1] = sample;
        }
        let pipeline_layout =
            emission
                .device()
                .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("Direct Line Pipeline Layout"),
                    bind_group_layouts: &bindings[..if sample.is_some() { 2 } else { 1 }],
                    push_constant_ranges: &[],
                });

        emission.device()
            .create_render_pipeline(&crate::wgpu_compat::wgpu_render_pipeline_descriptor! {
                label: Some("Direct Line Pipeline"),
                layout: Some(&pipeline_layout),
                vertex: crate::wgpu_compat::wgpu_vertex_state!(&shader, "vs_main", &[Vertex::desc()]),
                fragment: Some(crate::wgpu_compat::wgpu_fragment_state!(&shader, fragment, &[Some(wgpu::ColorTargetState {
                        format: self.surface_config.format,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })])),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::LineList,
                    strip_index_format: None,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: None,
                    polygon_mode: wgpu::PolygonMode::Fill,
                    unclipped_depth: false,
                    conservative: false,
                },
                // This pipeline is used inside a render pass that has a depth attachment.
                // To be compatible with that pass, we must specify a matching depth format.
                // Use CompareFunction::Always + no writes to effectively disable depth testing.
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: Self::depth_format(),
                    depth_write_enabled: false,
                    depth_compare: wgpu::CompareFunction::Always,
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState {
                    count: self.msaa_sample_count,
                    mask: !0,
                    alpha_to_coverage_enabled: false,
                },
                multiview: None,
            })
    }

    /// Create optimized direct triangle pipeline (2D fills) for precise viewport mapping
    pub(in crate::core) fn create_direct_triangle_pipeline(
        &self,
        emission: &runmat_accelerate_api::WgpuEmission<'_>,
        sample: Option<&wgpu::BindGroupLayout>,
    ) -> wgpu::RenderPipeline {
        let (shader_source, fragment) = planar_shader(shaders::vertex::LINE_DIRECT, false, sample);
        let shader = emission
            .device()
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("Direct Triangle Shader"),
                source: shader_source,
            });

        let mut bindings = [&self.direct_uniform_bind_group_layout; 2];
        if let Some(sample) = sample {
            bindings[1] = sample;
        }
        let pipeline_layout =
            emission
                .device()
                .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("Direct Triangle Pipeline Layout"),
                    bind_group_layouts: &bindings[..if sample.is_some() { 2 } else { 1 }],
                    push_constant_ranges: &[],
                });

        emission.device()
            .create_render_pipeline(&crate::wgpu_compat::wgpu_render_pipeline_descriptor! {
                label: Some("Direct Triangle Pipeline"),
                layout: Some(&pipeline_layout),
                vertex: crate::wgpu_compat::wgpu_vertex_state!(&shader, "vs_main", &[Vertex::desc()]),
                fragment: Some(crate::wgpu_compat::wgpu_fragment_state!(&shader, fragment, &[Some(wgpu::ColorTargetState {
                        format: self.surface_config.format,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })])),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    strip_index_format: None,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: None,
                    polygon_mode: wgpu::PolygonMode::Fill,
                    unclipped_depth: false,
                    conservative: false,
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: Self::depth_format(),
                    depth_write_enabled: false,
                    depth_compare: wgpu::CompareFunction::Always,
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState {
                    count: self.msaa_sample_count,
                    mask: !0,
                    alpha_to_coverage_enabled: false,
                },
                multiview: None,
            })
    }

    /// Create optimized direct point pipeline (instanced quads per point)
    pub(in crate::core) fn create_direct_point_pipeline(
        &self,
        emission: &runmat_accelerate_api::WgpuEmission<'_>,
        sample: Option<&wgpu::BindGroupLayout>,
    ) -> wgpu::RenderPipeline {
        let (shader_source, fragment) = planar_shader(shaders::vertex::POINT_DIRECT, true, sample);
        let shader = emission
            .device()
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("Direct Point Shader"),
                source: shader_source,
            });

        let mut bindings = [
            &self.direct_uniform_bind_group_layout,
            &self.point_style_bind_group_layout,
            &self.direct_uniform_bind_group_layout,
        ];
        if let Some(sample) = sample {
            bindings[2] = sample;
        }
        let pipeline_layout =
            emission
                .device()
                .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("Direct Point Pipeline Layout"),
                    bind_group_layouts: &bindings[..if sample.is_some() { 3 } else { 2 }],
                    push_constant_ranges: &[],
                });

        emission.device()
            .create_render_pipeline(&crate::wgpu_compat::wgpu_render_pipeline_descriptor! {
                label: Some("Direct Point Pipeline"),
                layout: Some(&pipeline_layout),
                vertex: crate::wgpu_compat::wgpu_vertex_state!(&shader, "vs_main", &[Vertex::desc()]),
                fragment: Some(crate::wgpu_compat::wgpu_fragment_state!(&shader, fragment, &[Some(wgpu::ColorTargetState {
                        format: self.surface_config.format,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })])),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    strip_index_format: None,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: None,
                    polygon_mode: wgpu::PolygonMode::Fill,
                    unclipped_depth: false,
                    conservative: false,
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: Self::depth_format(),
                    depth_write_enabled: false,
                    depth_compare: wgpu::CompareFunction::Always,
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState {
                    count: self.msaa_sample_count,
                    mask: !0,
                    alpha_to_coverage_enabled: false,
                },
                multiview: None,
            })
    }

    /// Create style bind group for scatter points. Returns (buffer, bind_group).
    pub fn create_point_style_bind_group(
        &self,
        emission: &runmat_accelerate_api::WgpuEmission<'_>,
        style: PointStyleUniforms,
    ) -> (wgpu::Buffer, wgpu::BindGroup) {
        let buffer = emission
            .device()
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Point Style Uniform Buffer"),
                contents: bytemuck::bytes_of(&style),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
        let bind_group = emission
            .device()
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Point Style Bind Group"),
                layout: &self.point_style_bind_group_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: buffer.as_entire_binding(),
                }],
            });
        (buffer, bind_group)
    }

    /// Create textured image pipeline (direct viewport mapping + sampled texture)
    pub(super) fn create_image_pipeline(
        &self,
        emission: &runmat_accelerate_api::WgpuEmission<'_>,
    ) -> wgpu::RenderPipeline {
        let shader = emission
            .device()
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("Image Direct Shader"),
                source: wgpu::ShaderSource::Wgsl(shaders::vertex::IMAGE_DIRECT.into()),
            });

        let pipeline_layout =
            emission
                .device()
                .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("Image Pipeline Layout"),
                    bind_group_layouts: &[
                        &self.direct_uniform_bind_group_layout,
                        &self.image_bind_group_layout,
                    ],
                    push_constant_ranges: &[],
                });

        emission.device()
            .create_render_pipeline(&crate::wgpu_compat::wgpu_render_pipeline_descriptor! {
                label: Some("Image Pipeline"),
                layout: Some(&pipeline_layout),
                vertex: crate::wgpu_compat::wgpu_vertex_state!(&shader, "vs_main", &[Vertex::desc()]),
                fragment: Some(crate::wgpu_compat::wgpu_fragment_state!(&shader, "fs_main", &[Some(wgpu::ColorTargetState {
                        format: self.surface_config.format,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })])),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    strip_index_format: None,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: None,
                    polygon_mode: wgpu::PolygonMode::Fill,
                    unclipped_depth: false,
                    conservative: false,
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: Self::depth_format(),
                    depth_write_enabled: false,
                    depth_compare: wgpu::CompareFunction::Always,
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState {
                    count: self.msaa_sample_count,
                    mask: !0,
                    alpha_to_coverage_enabled: false,
                },
                multiview: None,
            })
    }

    /// Create triangle rendering pipeline. Without depth writes it draws blended surfaces
    /// after opaque ones (see [`Self::pipeline_for`]).
    pub(super) fn create_triangle_pipeline(
        &self,
        emission: &runmat_accelerate_api::WgpuEmission<'_>,
        depth_write_enabled: bool,
    ) -> wgpu::RenderPipeline {
        self.create_triangle_pipeline_variant(emission, false, depth_write_enabled)
    }

    pub(super) fn create_grid_plane_pipeline(
        &self,
        emission: &runmat_accelerate_api::WgpuEmission<'_>,
    ) -> wgpu::RenderPipeline {
        let shader = emission
            .device()
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("Grid Plane Shader"),
                source: wgpu::ShaderSource::Wgsl(shaders::vertex::GRID_PLANE.into()),
            });

        let pipeline_layout =
            emission
                .device()
                .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("Grid Plane Pipeline Layout"),
                    bind_group_layouts: &[
                        &self.uniform_bind_group_layout,
                        &self.grid_uniform_bind_group_layout,
                    ],
                    push_constant_ranges: &[],
                });

        emission.device()
            .create_render_pipeline(&crate::wgpu_compat::wgpu_render_pipeline_descriptor! {
                label: Some("Grid Plane Pipeline"),
                layout: Some(&pipeline_layout),
                vertex: crate::wgpu_compat::wgpu_vertex_state!(&shader, "vs_main", &[Vertex::desc()]),
                fragment: Some(crate::wgpu_compat::wgpu_fragment_state!(&shader, "fs_main", &[Some(wgpu::ColorTargetState {
                        format: self.surface_config.format,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })])),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    strip_index_format: None,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: None,
                    polygon_mode: wgpu::PolygonMode::Fill,
                    unclipped_depth: false,
                    conservative: false,
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: Self::depth_format(),
                    depth_write_enabled: false,
                    depth_compare: self.depth_compare(),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState {
                    count: self.msaa_sample_count,
                    mask: !0,
                    alpha_to_coverage_enabled: false,
                },
                multiview: None,
            })
    }
}
