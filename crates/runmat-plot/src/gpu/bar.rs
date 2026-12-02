use crate::core::renderer::Vertex;
use crate::core::scene::GpuVertexBuffer;
use crate::gpu::shaders;
use crate::gpu::{tuning, ScalarType};
use glam::Vec4;
use wgpu::util::DeviceExt;
const VERTICES_PER_BAR: u32 = 6;

/// Inputs required to pack bar vertices directly on the GPU.
#[derive(Clone, Debug)]
pub struct BarGpuInputs {
    pub values_buffer: crate::gpu::GpuInputBuffer,
    pub row_count: u32,
    pub scalar: ScalarType,
    /// Bar centers from X, one per row (`bar(x, y)`); `None` places bars at 1..n.
    pub positions: Option<Vec<f32>>,
}

/// Parameters describing how the GPU vertices should be generated.
#[derive(Clone, Copy, Debug)]
pub struct BarGpuParams {
    pub color: Vec4,
    pub bar_width: f32,
    pub series_index: u32,
    pub series_count: u32,
    pub source_row_count: u32,
    pub transpose_source: bool,
    pub group_index: u32,
    pub group_count: u32,
    pub orientation: BarOrientation,
    pub layout: BarLayoutMode,
}

#[derive(Clone, Copy, Debug)]
pub enum BarLayoutMode {
    Grouped,
    Stacked,
}

impl BarLayoutMode {
    fn as_u32(self) -> u32 {
        match self {
            BarLayoutMode::Grouped => 0,
            BarLayoutMode::Stacked => 1,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum BarOrientation {
    Vertical,
    Horizontal,
}

impl BarOrientation {
    fn as_u32(self) -> u32 {
        match self {
            BarOrientation::Vertical => 0,
            BarOrientation::Horizontal => 1,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct BarUniforms {
    color: [f32; 4],
    bar_width: f32,
    row_count: u32,
    series_index: u32,
    series_count: u32,
    source_row_count: u32,
    transpose_source: u32,
    group_index: u32,
    group_count: u32,
    orientation: u32,
    layout: u32,
    has_positions: u32,
    _pad: u32,
}

/// Builds a GPU-resident vertex buffer for bar charts directly from provider-owned value arrays.
pub fn pack_vertices_from_values(
    emission: &runmat_accelerate_api::WgpuEmission<'_>,
    inputs: &BarGpuInputs,
    params: &BarGpuParams,
) -> Result<GpuVertexBuffer, String> {
    let device = emission.device();
    let queue = emission.queue();
    if inputs.row_count == 0 {
        return Err("bar: input cannot be empty".to_string());
    }
    if inputs
        .positions
        .as_ref()
        .is_some_and(|positions| positions.len() != inputs.row_count as usize)
    {
        return Err("bar: X must have one value per bar".to_string());
    }

    let workgroup_size = tuning::effective_workgroup_size();
    let shader = compile_shader(device, workgroup_size, inputs.scalar);

    let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("bar-pack-bind-layout"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });

    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("bar-pack-pipeline-layout"),
        bind_group_layouts: &[&bind_group_layout],
        push_constant_ranges: &[],
    });

    let pipeline =
        device.create_compute_pipeline(&crate::wgpu_compat::wgpu_compute_pipeline_descriptor! {
            label: Some("bar-pack-pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: "main",
        });

    let vertex_count = inputs.row_count as u64 * VERTICES_PER_BAR as u64;
    let output_size = vertex_count * std::mem::size_of::<Vertex>() as u64;
    let output_buffer = emission.own_buffer(device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("bar-gpu-vertices"),
        size: output_size,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::VERTEX
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    }));

    let uniforms = BarUniforms {
        color: params.color.to_array(),
        bar_width: params.bar_width,
        row_count: inputs.row_count,
        series_index: params.series_index,
        series_count: params.series_count.max(1),
        source_row_count: params.source_row_count.max(inputs.row_count),
        transpose_source: u32::from(params.transpose_source),
        group_index: params.group_index,
        group_count: params.group_count.max(1),
        orientation: params.orientation.as_u32(),
        layout: params.layout.as_u32(),
        has_positions: u32::from(inputs.positions.is_some()),
        _pad: 0,
    };
    let uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("bar-pack-uniforms"),
        contents: bytemuck::bytes_of(&uniforms),
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    });

    let positions: &[f32] = inputs.positions.as_deref().unwrap_or(&[0.0]);
    let positions_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("bar-pack-positions"),
        contents: bytemuck::cast_slice(positions),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("bar-pack-bind-group"),
        layout: &bind_group_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: inputs
                    .values_buffer
                    .buffer(emission)
                    .map_err(|error| error.to_string())?
                    .as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: output_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: uniform_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: positions_buffer.as_entire_binding(),
            },
        ],
    });

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("bar-pack-encoder"),
    });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("bar-pack-pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        let workgroups = inputs.row_count.div_ceil(workgroup_size);
        pass.dispatch_workgroups(workgroups, 1, 1);
    }
    queue.submit(Some(encoder.finish()));

    Ok(GpuVertexBuffer::new(output_buffer, vertex_count as usize))
}

fn compile_shader(
    device: &wgpu::Device,
    workgroup_size: u32,
    scalar: ScalarType,
) -> wgpu::ShaderModule {
    let source = shaders::compute_source(&bar_template(scalar, device.features()), workgroup_size);
    device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("bar-pack-shader"),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    })
}

/// The packer reads binary64 values natively when the device enables SHADER_F64
/// and decodes their words otherwise, so an F32 device can draw a native F64 buffer.
fn bar_template(scalar: ScalarType, features: wgpu::Features) -> std::borrow::Cow<'static, str> {
    match scalar {
        ScalarType::F32 => shaders::bar::F32.into(),
        ScalarType::F64 if features.contains(wgpu::Features::SHADER_F64) => {
            shaders::bar::F64.into()
        }
        ScalarType::F64 => shaders::bar::f64_words().into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pollster::FutureExt;

    fn pack(
        access: &runmat_accelerate_api::WgpuDeviceAccess,
        positions: Option<Vec<f32>>,
        bar_width: f32,
    ) -> Vec<f32> {
        pack_bars(
            access,
            bytemuck::cast_slice(&[3.0f32, 5.0, 2.0]),
            ScalarType::F32,
            positions,
            bar_width,
        )
        .into_iter()
        .map(|(center, _)| center)
        .collect()
    }

    /// Packs three bars and returns each bar's (center, top).
    fn pack_bars(
        access: &runmat_accelerate_api::WgpuDeviceAccess,
        contents: &[u8],
        scalar: ScalarType,
        positions: Option<Vec<f32>>,
        bar_width: f32,
    ) -> Vec<(f32, f32)> {
        let values = runmat_accelerate_api::WgpuBufferOwner::new(
            access
                .with_shared(|emission| {
                    emission
                        .device()
                        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                            label: Some("bar-test-values"),
                            contents,
                            usage: wgpu::BufferUsages::STORAGE,
                        })
                })
                .expect("test device access"),
        );
        let inputs = BarGpuInputs {
            values_buffer: values.into(),
            row_count: 3,
            scalar,
            positions,
        };
        let params = BarGpuParams {
            color: Vec4::ONE,
            bar_width,
            series_index: 0,
            series_count: 1,
            source_row_count: 3,
            transpose_source: false,
            group_index: 0,
            group_count: 1,
            orientation: BarOrientation::Vertical,
            layout: BarLayoutMode::Grouped,
        };
        let packed = access
            .with_shared(|emission| pack_vertices_from_values(emission, &inputs, &params))
            .expect("test device access")
            .expect("bar pack");
        let floats = std::mem::size_of::<Vertex>() / 4;
        let raw = crate::gpu::util::copy_readback_bytes(
            access,
            &packed.buffer.into(),
            packed.vertex_count * floats * 4,
        )
        .block_on()
        .expect("readback");
        let data: Vec<f32> = raw
            .chunks_exact(4)
            .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
            .collect();
        // Each bar is six vertices; the first float of a vertex is x.
        (0..3)
            .map(|bar| {
                let vertex = |index: usize, axis: usize| data[(bar * 6 + index) * floats + axis];
                ((vertex(0, 0) + vertex(1, 0)) * 0.5, vertex(2, 1))
            })
            .collect()
    }

    #[test]
    fn f64_shader_follows_the_device_float_support() {
        let words = bar_template(ScalarType::F64, wgpu::Features::empty());
        assert!(
            !words.contains("array<f64>") && words.contains("f64_words_to_f32(values[prev_index])")
        );
        assert!(bar_template(ScalarType::F64, wgpu::Features::SHADER_F64).contains("array<f64>"));
        assert!(!bar_template(ScalarType::F32, wgpu::Features::SHADER_F64).contains("f64"));
    }

    #[test]
    fn gpu_bars_read_binary64_values_on_any_device() {
        for access in [
            super::super::test_device::maybe_f32_device("bar-f64-words-test"),
            super::super::test_device::maybe_scatter_device("bar-f64-test"),
        ]
        .into_iter()
        .flatten()
        {
            check_binary64_bars(&access);
        }
    }

    fn check_binary64_bars(access: &runmat_accelerate_api::WgpuDeviceAccess) {
        // Without SHADER_F64 the packer decodes the words; with it, it reads f64 natively.
        let values = [3.0f64, -5.25, 1.0e-3];
        let bars = pack_bars(
            access,
            bytemuck::cast_slice(&values),
            ScalarType::F64,
            None,
            0.8,
        );
        assert_eq!(
            bars.iter().map(|bar| bar.0).collect::<Vec<_>>(),
            vec![1.0, 2.0, 3.0]
        );
        // A vertical bar's third vertex is its top: max(0, value).
        assert_eq!(bars[0].1, 3.0);
        assert_eq!(bars[1].1, 0.0);
        assert!((bars[2].1 - 1.0e-3).abs() <= 1.0e-3 * f32::EPSILON * 2.0);
        let extreme = [1.0e300f64, f64::NAN, 0.5];
        let bars = pack_bars(
            access,
            bytemuck::cast_slice(&extreme),
            ScalarType::F64,
            None,
            0.8,
        );
        // Values beyond binary32 become infinite and, like NaN, draw no bar.
        assert_eq!((bars[0].1, bars[1].1, bars[2].1), (0.0, 0.0, 0.5));
    }

    #[test]
    fn gpu_bars_center_on_one_to_n_or_on_the_given_positions() {
        let Some(access) = super::super::test_device::maybe_scatter_device("bar-positions-test")
        else {
            return;
        };
        assert_eq!(pack(&access, None, 0.8), vec![1.0, 2.0, 3.0]);
        assert_eq!(
            pack(&access, Some(vec![10.0, 20.0, 40.0]), 8.0),
            vec![10.0, 20.0, 40.0]
        );
        let wrong = BarGpuInputs {
            values_buffer: runmat_accelerate_api::WgpuBufferOwner::new(
                access
                    .with_shared(|emission| {
                        emission
                            .device()
                            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                                label: Some("bar-test-short"),
                                contents: bytemuck::cast_slice(&[1.0f32]),
                                usage: wgpu::BufferUsages::STORAGE,
                            })
                    })
                    .expect("test device access"),
            )
            .into(),
            row_count: 1,
            scalar: ScalarType::F32,
            positions: Some(vec![1.0, 2.0]),
        };
        let params = BarGpuParams {
            color: Vec4::ONE,
            bar_width: 0.8,
            series_index: 0,
            series_count: 1,
            source_row_count: 1,
            transpose_source: false,
            group_index: 0,
            group_count: 1,
            orientation: BarOrientation::Vertical,
            layout: BarLayoutMode::Grouped,
        };
        assert!(access
            .with_shared(|emission| pack_vertices_from_values(emission, &wrong, &params))
            .expect("test device access")
            .is_err());
    }
}
