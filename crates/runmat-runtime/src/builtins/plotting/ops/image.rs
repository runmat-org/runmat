use runmat_builtins::BuiltinErrorDescriptor;
use runmat_builtins::{
    IMAGE_ERROR_INTERNAL, IMAGE_ERROR_INVALID_ARGUMENT, IMAGE_FOUR_CHANNEL_EXTENSION,
};
use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;

use runmat_macros::runtime_builtin;
use runmat_plot::plots::{ColorMap, ShadingMode, SurfacePlot};
use runmat_value::{NumericDType, NumericScalar, Tensor, Value};

use super::common::{tensor_to_surface_grid_matlab_xy, SurfaceDataInput};
use super::op_common::surface_inputs::{
    axis_sources_to_host, image_axis_sources_from_xy_values, parse_image_call_args, AxisSource,
};
use super::state::{color_limits_snapshot, render_active_plot, PlotRenderOptions};
use super::style::{parse_surface_style_args, value_as_string, SurfaceStyleDefaults};
use crate::builtins::common::spec::{
    BroadcastSemantics, BuiltinFusionSpec, BuiltinGpuSpec, ConstantStrategy, GpuOpKind,
    ReductionNaN, ResidencyPolicy, ShapeRequirements,
};
use crate::builtins::common::tensor as tensor_utils;

use crate::{build_runtime_error, RuntimeError};

const BUILTIN_NAME: &str = "image";

fn image_error_with_detail(
    error: &'static BuiltinErrorDescriptor,
    detail: impl AsRef<str>,
) -> RuntimeError {
    let mut builder = build_runtime_error(format!("{}: {}", error.message, detail.as_ref()))
        .with_builtin(BUILTIN_NAME);
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

fn map_image_invalid_argument(err: RuntimeError) -> RuntimeError {
    if err.identifier().is_some() {
        return err;
    }
    let mapped = image_error_with_detail(&IMAGE_ERROR_INVALID_ARGUMENT, err.message.clone());
    let mut builder = crate::build_runtime_error(mapped.message)
        .with_builtin(BUILTIN_NAME)
        .with_source(err);
    if let Some(identifier) = mapped.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

fn map_image_internal(err: RuntimeError) -> RuntimeError {
    if err.identifier().is_some() {
        return err;
    }
    let mapped = image_error_with_detail(&IMAGE_ERROR_INTERNAL, err.message.clone());
    let mut builder = crate::build_runtime_error(mapped.message)
        .with_builtin(BUILTIN_NAME)
        .with_source(err);
    if let Some(identifier) = mapped.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

#[runmat_macros::register_gpu_spec(builtin_path = "crate::builtins::plotting::image")]
pub const GPU_SPEC: BuiltinGpuSpec = BuiltinGpuSpec {
    name: "image",
    op_kind: GpuOpKind::PlotRender,
    supported_precisions: &[],
    broadcast: BroadcastSemantics::None,
    provider_hooks: &[],
    constant_strategy: ConstantStrategy::InlineLiteral,
    residency: ResidencyPolicy::InheritInputs,
    nan_mode: ReductionNaN::Include,
    two_pass_threshold: None,
    workgroup_size: None,
    accepts_nan_mode: false,
    notes: "image is a plotting sink; indexed and truecolor gpuArray inputs may remain on device when a shared WGPU context is installed.",
};

#[runmat_macros::register_fusion_spec(builtin_path = "crate::builtins::plotting::image")]
pub const FUSION_SPEC: BuiltinFusionSpec = BuiltinFusionSpec {
    name: "image",
    shape: ShapeRequirements::Any,
    constant_strategy: ConstantStrategy::InlineLiteral,
    elementwise: None,
    reduction: None,
    emits_nan: false,
    notes: "image terminates fusion graphs and performs rendering.",
};

#[runtime_builtin(
    name = "image",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::image"
)]
pub async fn image_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<f64> {
    if matches!(crate::output_count::current_output_count(), Some(n) if n > 1) {
        return Err(crate::runtime_error::semantic_error(
            "RunMat:plotting:TooManyOutputs",
            "image: too many output arguments",
        ));
    }
    let work = super::coordinate_admission::CoordinateWork::admit(runtime.as_ref(), "image")?;
    let _arguments = args.fork();
    work.finish(image_impl(runtime.as_ref(), args, &work).await)
}
async fn image_impl(
    runtime: Option<&crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
    work: &super::coordinate_admission::CoordinateWork<'_>,
) -> crate::BuiltinResult<f64> {
    let (x, y, c, rest) =
        parse_image_call_args(args, BUILTIN_NAME).map_err(map_image_invalid_argument)?;
    let (c_data_mapping, rest) = extract_cdata_mapping(runtime, rest, "direct", BUILTIN_NAME)
        .map_err(map_image_invalid_argument)?;
    if image_channel_count(&c) == Some(4) {
        crate::compatibility::ensure_builtin_extension_enabled(
            &IMAGE_FOUR_CHANNEL_EXTENSION,
            BUILTIN_NAME,
        )?;
    }
    let (rows, cols, kind, retained_c_data) = classify_image_input(&c, BUILTIN_NAME)
        .await
        .map_err(map_image_invalid_argument)?;
    let (x_axis, y_axis) = image_axis_sources_from_xy_values(x, y, rows, cols, BUILTIN_NAME)
        .await
        .map_err(map_image_invalid_argument)?;
    let defaults =
        SurfaceStyleDefaults::new(ColorMap::Parula, ShadingMode::None, false, 1.0, true, false);
    let style = Arc::new(
        parse_surface_style_args(BUILTIN_NAME, rest.view(), defaults)
            .map_err(map_image_invalid_argument)?,
    );
    let color_limits = color_limits_snapshot();

    let mut surface = match kind {
        ImageInputKind::TrueColorHost(tensor) => {
            let (x_host, y_host) = axis_sources_to_host(&x_axis, &y_axis, BUILTIN_NAME)
                .await
                .map_err(map_image_invalid_argument)?;
            build_truecolor_image_surface(tensor, x_host, y_host)
                .map_err(map_image_invalid_argument)?
        }
        ImageInputKind::TrueColorGpu(handle, channels) => {
            match build_truecolor_image_surface_gpu(
                &handle, &x_axis, &y_axis, rows, cols, channels,
            )? {
                Some(surface) => surface,
                None => {
                    let (x_host, y_host) =
                        axis_sources_to_host(&x_axis, &y_axis, BUILTIN_NAME).await?;
                    build_truecolor_image_surface(retained_c_data.clone(), x_host, y_host)
                        .map_err(map_image_invalid_argument)?
                }
            }
        }
        ImageInputKind::Indexed(input) => build_indexed_image_surface(
            &input,
            &x_axis,
            &y_axis,
            style.colormap.clone(),
            color_limits,
            &c_data_mapping,
        )
        .await
        .map_err(map_image_invalid_argument)?,
    };

    surface = surface.with_flatten_z(true).with_image_mode(true);
    let mut surface = Some(surface);
    let plot_index_out = Rc::new(RefCell::new(None));
    let plot_index_slot = Rc::clone(&plot_index_out);
    let figure_handle = crate::builtins::plotting::current_figure_handle();
    work.check()?;
    let hold_enabled = crate::builtins::plotting::state::current_hold_enabled();
    let render_result = render_active_plot(
        BUILTIN_NAME,
        PlotRenderOptions {
            // MATLAB keeps the default aspect for image/imagesc; only imshow uses equal axes.
            axis_equal: Some(false),
            ..Default::default()
        },
        move |figure, axes| {
            if !hold_enabled {
                // R2026a image/imagesc set YDir 'reverse': row 1 at the top.
                figure.set_axes_y_direction(axes, runmat_plot::plots::figure::YDirection::Reverse);
            }
            let plot_index = figure
                .add_surface_plot_on_axes(surface.take().expect("image plot consumed once"), axes);
            *plot_index_slot.borrow_mut() = Some((axes, plot_index));
            Ok(())
        },
    );
    let Some((axes, plot_index)) = *plot_index_out.borrow() else {
        return render_result.map(|_| f64::NAN);
    };
    let handle = crate::builtins::plotting::state::register_image_handle(
        figure_handle,
        axes,
        plot_index,
        Some(retained_c_data),
        &c_data_mapping,
    );
    if let Err(err) = render_result {
        if crate::builtins::plotting::state::presentation_unavailable(&err) {
            return Ok(handle);
        }
        return Err(map_image_internal(err));
    }
    Ok(handle)
}

pub(crate) fn extract_cdata_mapping(
    runtime: Option<&crate::context::RuntimeContext>,
    rest: crate::call::BuiltinArguments,
    default: &str,
    builtin: &'static str,
) -> crate::BuiltinResult<(String, crate::call::BuiltinArguments)> {
    let contains_mapping = rest.iter().any(|value| {
        crate::builtins::plotting::style::value_text_equals_ascii(value, "CDataMapping", true)
    });
    if !contains_mapping {
        return Ok((default.to_string(), rest));
    }
    if !rest.len().is_multiple_of(2) {
        return Err(super::plotting_error(
            builtin,
            format!("{builtin}: name-value arguments must come in pairs"),
        ));
    }
    let mut mapping = default.to_string();
    let mut skipped = None;
    for (index, pair) in rest.chunks_exact(2).enumerate() {
        if !value_as_string(&pair[0])
            .map_err(|source| {
                crate::builtins::plotting::plotting_error_with_source(
                    builtin,
                    source.to_string(),
                    source,
                )
            })?
            .is_some_and(|name| name.trim().eq_ignore_ascii_case("CDataMapping"))
        {
            continue;
        }
        if skipped.is_some() {
            return Err(super::plotting_error(
                builtin,
                format!("{builtin}: CDataMapping may be specified only once"),
            ));
        }
        let value = value_as_string(&pair[1])
            .map_err(|source| {
                crate::builtins::plotting::plotting_error_with_source(
                    builtin,
                    source.to_string(),
                    source,
                )
            })?
            .ok_or_else(|| {
                super::plotting_error(
                    builtin,
                    format!("{builtin}: CDataMapping must be 'direct' or 'scaled'"),
                )
            })?
            .trim()
            .to_ascii_lowercase();
        if value != "direct" && value != "scaled" {
            return Err(super::plotting_error(
                builtin,
                format!("{builtin}: CDataMapping must be 'direct' or 'scaled'"),
            ));
        }
        mapping = value;
        skipped = Some(index * 2);
    }
    let skip = skipped.expect("mapping found in validated pairs");
    let count = rest.len() - 2;
    let retained = rest.try_map_preserving_roots(count, runtime, |index, source| {
        Ok(source[index + if index >= skip { 2 } else { 0 }].clone())
    })?;
    Ok((mapping, retained))
}

pub(crate) fn image_channel_count(value: &Value) -> Option<usize> {
    match value {
        Value::GpuTensor(handle) => handle.shape().get(2).copied(),
        other => Tensor::try_from(other)
            .ok()
            .and_then(|tensor| tensor.shape().get(2).copied()),
    }
}

pub(crate) enum ImageInputKind {
    Indexed(SurfaceDataInput),
    TrueColorHost(Tensor),
    TrueColorGpu(runmat_accelerate_api::GpuTensorHandle, u32),
}

pub(crate) async fn classify_image_input(
    value: &Value,
    builtin: &'static str,
) -> crate::BuiltinResult<(usize, usize, ImageInputKind, Tensor)> {
    match value {
        Value::GpuTensor(handle)
            if handle.shape().len() >= 3
                && runmat_accelerate_api::handle_integer_type(handle).is_none()
                && !runmat_accelerate_api::handle_is_logical(handle) =>
        {
            let (rows, cols, channels) = truecolor_gpu_shape(handle, builtin)?;
            let retained = download_retained_cdata(handle, builtin).await?;
            Ok((
                rows,
                cols,
                ImageInputKind::TrueColorGpu(handle.clone(), channels),
                retained,
            ))
        }
        _ => {
            let tensor = match value {
                Value::GpuTensor(handle) => download_retained_cdata(handle, builtin).await?,
                other => {
                    tensor_utils::value_into_tensor_for(builtin, other.clone()).map_err(|e| {
                        crate::builtins::plotting::plotting_error(
                            builtin,
                            format!("{builtin}: {e}"),
                        )
                    })?
                }
            };
            if tensor.shape().len() >= 3 {
                let (rows, cols) = truecolor_shape(&tensor, builtin)?;
                Ok((
                    rows,
                    cols,
                    ImageInputKind::TrueColorHost(tensor.clone()),
                    tensor,
                ))
            } else {
                let input = match value {
                    Value::GpuTensor(handle)
                        if runmat_accelerate_api::handle_integer_type(handle).is_some()
                            || runmat_accelerate_api::handle_is_logical(handle) =>
                    {
                        SurfaceDataInput::Host(tensor.clone())
                    }
                    Value::GpuTensor(_) => SurfaceDataInput::from_value(value.clone(), builtin)?,
                    _ => SurfaceDataInput::Host(tensor.clone()),
                };
                let (rows, cols) = input.grid_shape(builtin)?;
                Ok((rows, cols, ImageInputKind::Indexed(input), tensor))
            }
        }
    }
}

async fn download_retained_cdata(
    handle: &runmat_accelerate_api::GpuTensorHandle,
    builtin: &'static str,
) -> crate::BuiltinResult<Tensor> {
    let provider = runmat_accelerate_api::provider_for_handle(handle).ok_or_else(|| {
        crate::builtins::plotting::plotting_error(
            builtin,
            format!("{builtin}: no provider owns resident CData"),
        )
    })?;
    let value = crate::builtins::common::gpu_helpers::download_value_preserving_residency_async(
        provider, handle,
    )
    .await?;
    tensor_utils::value_into_tensor_for(builtin, value)
        .map_err(|error| crate::builtins::plotting::plotting_error(builtin, error))
}

pub(crate) fn build_truecolor_image_surface_gpu(
    handle: &runmat_accelerate_api::GpuTensorHandle,
    x_axis: &AxisSource,
    y_axis: &AxisSource,
    rows: usize,
    cols: usize,
    channels: u32,
) -> crate::BuiltinResult<Option<SurfacePlot>> {
    let actual = truecolor_gpu_shape(handle, BUILTIN_NAME)?;
    if actual != (rows, cols, channels) || x_axis.len() != cols || y_axis.len() != rows {
        return Err(super::plotting_error(
            BUILTIN_NAME,
            "image: truecolor axes/data dimensions mismatch",
        ));
    }
    u32::try_from(rows)
        .and_then(|_| u32::try_from(cols))
        .map_err(|_| {
            super::plotting_error(
                BUILTIN_NAME,
                "image: image dimensions exceed supported GPU range",
            )
        })?;
    let Some((context, mut gpu_exports)) =
        super::gpu_helpers::GpuBufferExports::prepare(&[handle], BUILTIN_NAME)?
    else {
        return Ok(None);
    };
    let result = (|| {
        let image_ref = gpu_exports.export(handle, BUILTIN_NAME)?.ok_or_else(|| {
            crate::builtins::plotting::plotting_error(
                BUILTIN_NAME,
                "image: unable to export truecolor GPU image",
            )
        })?;
        let scalar = runmat_plot::gpu::ScalarType::from_is_f64(
            image_ref.precision == runmat_accelerate_api::ProviderPrecision::F64,
        );
        // Axis buffers can have a different native class, precision, provider, or storage
        // layout than CData. Materialize only the small axes and encode them with the
        // image scalar type; CData itself remains resident and is consumed zero-copy.
        let (x_host, y_host) =
            futures::executor::block_on(axis_sources_to_host(x_axis, y_axis, BUILTIN_NAME))?;
        let x_f32;
        let y_f32;
        let x_f64;
        let y_f64;
        let (x_data, y_data) = match scalar {
            runmat_plot::gpu::ScalarType::F32 => {
                x_f32 = x_host.iter().map(|value| *value as f32).collect::<Vec<_>>();
                y_f32 = y_host.iter().map(|value| *value as f32).collect::<Vec<_>>();
                (
                    runmat_plot::gpu::axis::AxisData::F32(&x_f32),
                    runmat_plot::gpu::axis::AxisData::F32(&y_f32),
                )
            }
            runmat_plot::gpu::ScalarType::F64 => {
                x_f64 = x_host.clone();
                y_f64 = y_host.clone();
                (
                    runmat_plot::gpu::axis::AxisData::F64(&x_f64),
                    runmat_plot::gpu::axis::AxisData::F64(&y_f64),
                )
            }
        };
        let gpu_vertices = context
            .access
            .with_shared(|emission| {
                runmat_plot::gpu::image::pack_truecolor_vertices(
                    emission,
                    &runmat_plot::gpu::image::TrueColorImageGpuInputs {
                        x_axis: x_data,
                        y_axis: y_data,
                        image_buffer: image_ref.clone().into(),
                        rows: rows as u32,
                        cols: cols as u32,
                        channels,
                        scalar,
                    },
                )
            })
            .map_err(|source| {
                super::plotting_error_with_source(
                    BUILTIN_NAME,
                    format!("{}: GPU emission unavailable: {source}", BUILTIN_NAME),
                    source,
                )
            })?
            .map_err(|e| {
                crate::builtins::plotting::plotting_error(
                    BUILTIN_NAME,
                    format!("image: failed to build GPU truecolor vertices: {e}"),
                )
            })?;
        let bounds = runmat_plot::core::BoundingBox::new(
            glam::Vec3::new(
                x_host.first().copied().unwrap_or(0.0) as f32,
                y_host.first().copied().unwrap_or(0.0) as f32,
                0.0,
            ),
            glam::Vec3::new(
                x_host.last().copied().unwrap_or(0.0) as f32,
                y_host.last().copied().unwrap_or(0.0) as f32,
                0.0,
            ),
        );
        let mut surface =
            SurfacePlot::from_gpu_buffer(cols, rows, gpu_vertices, rows * cols, bounds)
                .with_flatten_z(true)
                .with_image_mode(true)
                .with_shading(ShadingMode::None)
                .with_gpu_color_grid_source(runmat_plot::plots::SurfaceGpuColorGridSource {
                    image_buffer: image_ref.clone().into(),
                    rows,
                    cols,
                    channels: channels as usize,
                    scalar,
                });
        surface.x_data = x_host;
        surface.y_data = y_host;
        surface.z_data = Some(vec![vec![0.0; rows]; cols]);
        Ok(surface)
    })();
    gpu_exports.complete(result, BUILTIN_NAME).map(Some)
}

fn truecolor_gpu_shape(
    handle: &runmat_accelerate_api::GpuTensorHandle,
    builtin: &'static str,
) -> crate::BuiltinResult<(usize, usize, u32)> {
    let rows = handle.shape().first().copied().unwrap_or(0);
    let cols = handle.shape().get(1).copied().unwrap_or(0);
    let channels = handle.shape().get(2).copied().unwrap_or(1);
    let trailing_singleton = handle.shape().iter().skip(3).all(|&dim| dim == 1);
    if rows == 0 || cols == 0 || !matches!(channels, 3 | 4) || !trailing_singleton {
        return Err(crate::builtins::plotting::plotting_error(
            builtin,
            format!("{builtin}: truecolor image data must be MxNx3 or MxNx4"),
        ));
    }
    let expected = rows
        .checked_mul(cols)
        .and_then(|value| value.checked_mul(channels))
        .ok_or_else(|| {
            crate::builtins::plotting::plotting_error(
                builtin,
                format!("{builtin}: truecolor image dimensions overflow"),
            )
        })?;
    let actual = handle
        .shape()
        .iter()
        .try_fold(1usize, |acc, &dim| acc.checked_mul(dim));
    if actual != Some(expected) {
        return Err(crate::builtins::plotting::plotting_error(
            builtin,
            format!("{builtin}: truecolor image data length mismatch"),
        ));
    }
    Ok((rows, cols, channels as u32))
}

fn truecolor_shape(tensor: &Tensor, builtin: &'static str) -> crate::BuiltinResult<(usize, usize)> {
    let shape = tensor.shape();
    let rows = shape.first().copied().unwrap_or(0);
    let cols = shape.get(1).or_else(|| shape.first()).copied().unwrap_or(0);
    let channels = shape.get(2).copied().unwrap_or(1);
    if rows == 0 || cols == 0 || (channels != 3 && channels != 4) {
        return Err(crate::builtins::plotting::plotting_error(
            builtin,
            format!("{builtin}: truecolor image data must be MxNx3 or MxNx4"),
        ));
    }
    let expected_len = rows * cols * channels;
    if tensor_utils::tensor_element_len(tensor) != expected_len {
        return Err(crate::builtins::plotting::plotting_error(
            builtin,
            format!("{builtin}: truecolor image data length mismatch"),
        ));
    }
    Ok((rows, cols))
}

pub(crate) async fn build_indexed_image_surface(
    c_input: &SurfaceDataInput,
    x_axis: &super::op_common::surface_inputs::AxisSource,
    y_axis: &super::op_common::surface_inputs::AxisSource,
    colormap: ColorMap,
    color_limits: Option<(f64, f64)>,
    mapping: &str,
) -> crate::BuiltinResult<SurfacePlot> {
    let color_mapping = if mapping == "direct" {
        runmat_plot::plots::surface::SurfaceColorMapping::Direct
    } else {
        runmat_plot::plots::surface::SurfaceColorMapping::Scaled
    };
    let direct_limits = (mapping == "direct").then(|| {
        let integer = match c_input {
            SurfaceDataInput::Host(tensor) => tensor.integer_storage().is_some(),
            SurfaceDataInput::Gpu(handle) => {
                runmat_accelerate_api::handle_integer_type(handle).is_some()
            }
        };
        direct_colormap_limits(integer, super::state::current_colormap_length())
    });
    let effective_limits = direct_limits.or(color_limits);
    if let Some(c_gpu) = c_input.gpu_handle().cloned() {
        if let Some(mut prepared) = super::op_common::surface_inputs::PreparedSurfaceGpu::prepare(
            BUILTIN_NAME,
            x_axis,
            y_axis,
            &c_gpu,
        )
        .await?
        {
            let (min_z, max_z) = prepared.z_bounds;
            let surface = super::surf::build_surface_gpu_plot_with_bounds_async(
                BUILTIN_NAME,
                x_axis,
                y_axis,
                &c_gpu,
                &mut prepared,
                min_z,
                max_z,
                colormap.clone(),
                1.0,
                true,
            )
            .await?;
            return Ok(surface
                .with_flatten_z(true)
                .with_image_mode(true)
                .with_color_mapping(color_mapping)
                .with_color_limits(effective_limits));
        }
    }

    let (x_host, y_host) = axis_sources_to_host(x_axis, y_axis, BUILTIN_NAME).await?;
    let tensor = match c_input.clone() {
        SurfaceDataInput::Host(tensor) => tensor,
        SurfaceDataInput::Gpu(handle) => {
            super::common::gather_tensor_from_gpu_async(handle, BUILTIN_NAME).await?
        }
    };
    let grid = tensor_to_surface_grid_matlab_xy(tensor, y_host.len(), x_host.len(), BUILTIN_NAME)?;
    Ok(super::surf::build_surface(x_host, y_host, grid)?
        .with_flatten_z(true)
        .with_image_mode(true)
        .with_color_mapping(color_mapping)
        .with_colormap(colormap)
        .with_shading(ShadingMode::None)
        .with_color_limits(effective_limits))
}

pub(crate) fn direct_colormap_limits(integer: bool, colormap_len: usize) -> (f64, f64) {
    let offset = if integer { 0.0 } else { 1.0 };
    let upper = offset + colormap_len.saturating_sub(1) as f64;
    (offset, upper.max(offset + f64::MIN_POSITIVE))
}

pub(crate) fn build_truecolor_image_surface(
    tensor: Tensor,
    x_axis: Vec<f64>,
    y_axis: Vec<f64>,
) -> crate::BuiltinResult<SurfacePlot> {
    let rows = y_axis.len();
    let cols = x_axis.len();
    let channels = tensor.shape().get(2).copied().unwrap_or(3);
    let dtype = tensor.numeric_dtype();
    let mut grid = vec![vec![glam::Vec4::ZERO; rows]; cols];
    for row in 0..rows {
        for col in 0..cols {
            let base = row + rows * col;
            let r = normalized_truecolor_sample(&tensor, base, dtype)?;
            let g = normalized_truecolor_sample(&tensor, base + rows * cols, dtype)?;
            let b = normalized_truecolor_sample(&tensor, base + 2 * rows * cols, dtype)?;
            let a = if channels == 4 {
                normalized_truecolor_sample(&tensor, base + 3 * rows * cols, dtype)?
            } else {
                1.0
            };
            grid[col][row] = glam::Vec4::new(r, g, b, a);
        }
    }
    let z = vec![vec![0.0; rows]; cols];
    Ok(SurfacePlot::new(x_axis, y_axis, z)
        .map_err(|e| {
            crate::builtins::plotting::plotting_error(BUILTIN_NAME, format!("image: {e}"))
        })?
        .with_flatten_z(true)
        .with_image_mode(true)
        .with_color_grid(grid)
        .with_shading(ShadingMode::None))
}

fn normalized_truecolor_sample(
    tensor: &Tensor,
    index: usize,
    dtype: NumericDType,
) -> crate::BuiltinResult<f32> {
    let sample = tensor.numeric_value_at(index).ok_or_else(|| {
        image_error_with_detail(&IMAGE_ERROR_INVALID_ARGUMENT, "truecolor sample is missing")
    })?;
    let normalized = match sample {
        NumericScalar::F64(value) => value,
        NumericScalar::F32(value) => f64::from(value),
        NumericScalar::I8(value) => (f64::from(value) - f64::from(i8::MIN)) / u8::MAX as f64,
        NumericScalar::I16(value) => (f64::from(value) - f64::from(i16::MIN)) / u16::MAX as f64,
        NumericScalar::I32(value) => (f64::from(value) - f64::from(i32::MIN)) / u32::MAX as f64,
        NumericScalar::I64(value) => (value as i128 - i64::MIN as i128) as f64 / u64::MAX as f64,
        NumericScalar::U8(value) => f64::from(value) / u8::MAX as f64,
        NumericScalar::U16(value) => f64::from(value) / u16::MAX as f64,
        NumericScalar::U32(value) => f64::from(value) / u32::MAX as f64,
        NumericScalar::U64(value) => value as f64 / u64::MAX as f64,
    };
    if !normalized.is_finite() {
        return Err(image_error_with_detail(
            &IMAGE_ERROR_INVALID_ARGUMENT,
            format!("truecolor {} sample must be finite", dtype.class_name()),
        ));
    }
    Ok(normalized.clamp(0.0, 1.0) as f32)
}

#[cfg(test)]
#[path = "image_tests.rs"]
mod tests;
