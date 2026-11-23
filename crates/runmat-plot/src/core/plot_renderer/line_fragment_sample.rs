//! Bounded receipt from an actual planar camera render pass.

use crate::core::{FigureSeriesPrimitive, FigureSeriesPrimitiveKind, PipelineType, WgpuRenderer};
use crate::gpu::shaders::vertex::planar_fragment_sample::WORDS;
use runmat_accelerate_api::{WgpuDeviceAccess, WgpuEmission};

pub(super) const MAX_PAINT_DRAWS: usize = WORDS * u32::BITS as usize;
const RESULT_BYTES: u64 = (WORDS * std::mem::size_of::<u32>()) as u64;
const STAGING_BYTES: usize = RESULT_BYTES as usize + 4;

pub(super) struct LineFragmentRequest {
    pub(super) pixel: [u32; 2],
    pub(super) completion: Option<PendingLineFragment>,
}

/// GPU evidence for a pixel in one encoded planar camera pass. A draw rank
/// identifies one emitted figure element, never a language receiver.
pub struct PendingLineFragment {
    access: WgpuDeviceAccess,
    pixel: [u32; 2],
    staging: wgpu::Buffer,
    drawn: Vec<FigureSeriesPrimitive>,
}

#[derive(Debug, thiserror::Error)]
pub enum LineFragmentSampleError {
    #[error("the line sample was not submitted")]
    NotSubmitted,
    #[error("the line sample draw rank is outside its submitted paint list")]
    InvalidDrawRank,
    #[error("could not read the line sample: {0}")]
    Readback(String),
}

impl PendingLineFragment {
    /// Physical pixel sampled by the encoded camera pass.
    pub fn pixel(&self) -> [u32; 2] {
        self.pixel
    }

    #[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
    pub(crate) fn access(&self) -> WgpuDeviceAccess {
        self.access.clone()
    }

    /// Inspect the actual fragment sample after the owning frame submits.
    /// The selected presenter must still check the frame, scene and surface
    /// before interpreting this result or publishing it to input dispatch.
    /// The actual draws covering this pixel are returned from top to bottom;
    /// input policy can pass through an ineligible top draw.
    pub async fn read(self) -> Result<Vec<FigureSeriesPrimitive>, LineFragmentSampleError> {
        self.read_inner(false).await
    }

    #[cfg(all(
        feature = "egui-overlay",
        any(
            all(feature = "gui", not(target_arch = "wasm32")),
            all(feature = "web", target_arch = "wasm32")
        )
    ))]
    pub(crate) async fn read_for_input(
        self,
    ) -> Result<Vec<FigureSeriesPrimitive>, LineFragmentSampleError> {
        self.read_inner(true).await
    }

    async fn read_inner(
        mut self,
        selected: bool,
    ) -> Result<Vec<FigureSeriesPrimitive>, LineFragmentSampleError> {
        let bytes = if selected {
            crate::gpu::util::readback_bytes_for_selected_input(
                &self.access,
                &self.staging,
                STAGING_BYTES,
            )
            .await
        } else {
            crate::gpu::util::readback_bytes(&self.access, &self.staging, STAGING_BYTES).await
        }
        .map_err(LineFragmentSampleError::Readback)?;
        let (mask, marker) = bytes.split_at(RESULT_BYTES as usize);
        if marker != [0; 4].as_slice() {
            return Err(LineFragmentSampleError::NotSubmitted);
        }
        let contains = |index: usize| mask[index / 8] & (1 << (index % 8)) != 0;
        if (self.drawn.len()..MAX_PAINT_DRAWS).any(contains) {
            return Err(LineFragmentSampleError::InvalidDrawRank);
        }
        let mut index = 0;
        self.drawn.retain(|_| {
            let covered = contains(index);
            index += 1;
            covered
        });
        self.drawn.reverse();
        Ok(self.drawn)
    }
}

pub(super) struct LineFragmentCapture {
    access: WgpuDeviceAccess,
    pixel: [u32; 2],
    storage: wgpu::Buffer,
    stages: Vec<(FigureSeriesPrimitive, wgpu::BindGroup)>,
    line: Option<wgpu::RenderPipeline>,
    triangle: Option<wgpu::RenderPipeline>,
    marker: Option<wgpu::RenderPipeline>,
}

impl LineFragmentCapture {
    pub(super) fn prepare(
        emission: &WgpuEmission<'_>,
        renderer: &WgpuRenderer,
        pixel: [u32; 2],
        sources: &[Option<FigureSeriesPrimitive>],
        pipelines: impl Iterator<Item = PipelineType> + Clone,
    ) -> Option<Self> {
        let supports = |source, pipeline| {
            matches!(
                (source, pipeline),
                (
                    Some(FigureSeriesPrimitive {
                        kind: FigureSeriesPrimitiveKind::LineStroke,
                        ..
                    }),
                    PipelineType::Lines | PipelineType::LinesNoDepth | PipelineType::Triangles
                ) | (
                    Some(FigureSeriesPrimitive {
                        kind: FigureSeriesPrimitiveKind::LineMarker,
                        ..
                    }),
                    PipelineType::Points
                )
            )
        };
        if sources.is_empty()
            || sources.len() > MAX_PAINT_DRAWS
            || sources.len() != pipelines.clone().count()
            || !sources
                .iter()
                .copied()
                .zip(pipelines.clone())
                .all(|(source, pipeline)| supports(source, pipeline))
        {
            return None;
        }
        let limits = emission.device().limits();
        if limits.max_storage_buffers_per_shader_stage < 1 || limits.max_bind_groups < 3 {
            return None;
        }
        let layout = emission
            .device()
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("runmat direct line pixel sample"),
                entries: &[
                    layout_entry(0, wgpu::BufferBindingType::Uniform, 16),
                    layout_entry(
                        1,
                        wgpu::BufferBindingType::Storage { read_only: false },
                        RESULT_BYTES,
                    ),
                ],
            });
        let storage = emission.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("runmat fragment draw rank"),
            size: RESULT_BYTES,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut stages = Vec::new();
        stages.try_reserve_exact(sources.len()).ok()?;
        for (idx, source) in sources.iter().enumerate() {
            let uniform = emission.create_initialized_buffer(&wgpu::util::BufferInitDescriptor {
                label: Some("runmat single-pixel draw selection"),
                usage: wgpu::BufferUsages::UNIFORM,
                contents: bytemuck::cast_slice(&[pixel[0], pixel[1], idx as u32, 0]),
            });
            let binding = emission
                .device()
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("runmat single-pixel draw binding"),
                    layout: &layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: uniform.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: storage.as_entire_binding(),
                        },
                    ],
                });
            stages.push(((*source)?, binding));
        }
        let has_line = pipelines
            .clone()
            .any(|kind| matches!(kind, PipelineType::Lines | PipelineType::LinesNoDepth));
        let has_triangle = pipelines
            .clone()
            .any(|kind| kind == PipelineType::Triangles);
        let has_marker = pipelines.clone().any(|kind| kind == PipelineType::Points);
        Some(Self {
            access: emission.access().clone(),
            pixel,
            storage,
            stages,
            line: has_line.then(|| renderer.create_direct_line_pipeline(emission, Some(&layout))),
            triangle: has_triangle
                .then(|| renderer.create_direct_triangle_pipeline(emission, Some(&layout))),
            marker: has_marker
                .then(|| renderer.create_direct_point_pipeline(emission, Some(&layout))),
        })
    }

    pub(super) fn clear(&self, encoder: &mut wgpu::CommandEncoder) {
        encoder.clear_buffer(&self.storage, 0, Some(RESULT_BYTES));
    }

    pub(super) fn binding(
        &self,
        index: usize,
        pipeline: PipelineType,
    ) -> (&wgpu::RenderPipeline, u32, &wgpu::BindGroup) {
        let (variant, group) = match pipeline {
            PipelineType::Lines | PipelineType::LinesNoDepth => (&self.line, 1),
            PipelineType::Triangles => (&self.triangle, 1),
            PipelineType::Points => (&self.marker, 2),
            _ => unreachable!("only complete direct line scenes admit a sample"),
        };
        (
            variant.as_ref().expect("admitted direct sample pipeline"),
            group,
            &self.stages[index].1,
        )
    }

    pub(super) fn stage(
        self,
        emission: &WgpuEmission<'_>,
        encoder: &mut wgpu::CommandEncoder,
    ) -> PendingLineFragment {
        // A separate marker distinguishes an unsubmitted read from every
        // possible result, including all 128 or no painted draws.
        let staging = emission.create_initialized_buffer(&wgpu::util::BufferInitDescriptor {
            label: Some("runmat complete line fragment receipt"),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            contents: &[0xff; STAGING_BYTES],
        });
        encoder.copy_buffer_to_buffer(&self.storage, 0, &staging, 0, RESULT_BYTES);
        encoder.clear_buffer(&staging, RESULT_BYTES, Some(4));
        PendingLineFragment {
            access: self.access,
            pixel: self.pixel,
            staging,
            drawn: self.stages.into_iter().map(|(series, _)| series).collect(),
        }
    }
}

fn layout_entry(
    binding: u32,
    ty: wgpu::BufferBindingType,
    size: u64,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: wgpu::BufferSize::new(size),
        },
        count: None,
    }
}
