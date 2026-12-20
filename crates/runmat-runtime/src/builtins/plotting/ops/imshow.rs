use runmat_builtins::BuiltinErrorDescriptor;
use runmat_builtins::{
    IMSHOW_ERROR_INTERNAL, IMSHOW_ERROR_INVALID_ARGUMENT, IMSHOW_FOUR_CHANNEL_IMAGE_EXTENSION,
};
use std::cell::RefCell;
use std::io::Cursor;
use std::rc::Rc;

use runmat_macros::runtime_builtin;
use runmat_plot::plots::{ColorMap, ShadingMode, SurfacePlot};
use runmat_value::{CharArray, IntegerStorage, NumericDType, StringArray, Tensor, Value};

use super::common::SurfaceDataInput;
use super::state::{render_active_plot, PlotRenderOptions};
use crate::builtins::common::spec::{
    BroadcastSemantics, BuiltinFusionSpec, BuiltinGpuSpec, ConstantStrategy, GpuOpKind,
    ReductionNaN, ResidencyPolicy, ShapeRequirements,
};
use crate::builtins::common::tensor;

use crate::{build_runtime_error, RuntimeError};

#[path = "imshow/filesystem.rs"]
mod filesystem;

const BUILTIN_NAME: &str = "imshow";

fn imshow_error_with_detail(
    error: &'static BuiltinErrorDescriptor,
    detail: impl AsRef<str>,
) -> RuntimeError {
    let raw = detail.as_ref().trim();
    let normalized = raw.strip_prefix("imshow:").map(str::trim).unwrap_or(raw);
    let message = if normalized.is_empty() {
        error.message.to_string()
    } else {
        format!("{}: {}", error.message, normalized)
    };
    let mut builder = build_runtime_error(message).with_builtin(BUILTIN_NAME);
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

fn imshow_invalid(detail: impl AsRef<str>) -> RuntimeError {
    imshow_error_with_detail(&IMSHOW_ERROR_INVALID_ARGUMENT, detail)
}

fn map_imshow_invalid(err: RuntimeError) -> RuntimeError {
    if err.identifier().is_some() {
        return err;
    }
    let mapped = imshow_error_with_detail(&IMSHOW_ERROR_INVALID_ARGUMENT, err.message.clone());
    let mut builder = crate::build_runtime_error(mapped.message)
        .with_builtin(BUILTIN_NAME)
        .with_source(err);
    if let Some(identifier) = mapped.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

fn map_imshow_internal(err: RuntimeError) -> RuntimeError {
    if err.identifier().is_some() {
        return err;
    }
    let mapped = imshow_error_with_detail(&IMSHOW_ERROR_INTERNAL, err.message.clone());
    let mut builder = crate::build_runtime_error(mapped.message)
        .with_builtin(BUILTIN_NAME)
        .with_source(err);
    if let Some(identifier) = mapped.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

#[runmat_macros::register_gpu_spec(builtin_path = "crate::builtins::plotting::imshow")]
pub const GPU_SPEC: BuiltinGpuSpec = BuiltinGpuSpec {
    name: "imshow",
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
    notes: "imshow is a plotting sink; grayscale GPU inputs may remain on device when a shared WGPU context is installed.",
};

#[runmat_macros::register_fusion_spec(builtin_path = "crate::builtins::plotting::imshow")]
pub const FUSION_SPEC: BuiltinFusionSpec = BuiltinFusionSpec {
    name: "imshow",
    shape: ShapeRequirements::Any,
    constant_strategy: ConstantStrategy::InlineLiteral,
    elementwise: None,
    reduction: None,
    emits_nan: false,
    notes: "imshow terminates fusion graphs and performs rendering.",
};

#[runtime_builtin(
    name = "imshow",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::imshow"
)]
pub async fn imshow_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<f64> {
    if matches!(crate::output_count::current_output_count(), Some(n) if n > 1) {
        return Err(crate::runtime_error::semantic_error(
            "RunMat:plotting:TooManyOutputs",
            "imshow: too many output arguments",
        ));
    }
    let work = super::coordinate_admission::CoordinateWork::admit(runtime.as_ref(), "imshow")?;
    let _arguments = args.fork();
    work.finish(imshow_impl(runtime.as_ref(), args, &work).await)
}
async fn imshow_impl(
    runtime: Option<&crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
    work: &super::coordinate_admission::CoordinateWork<'_>,
) -> crate::BuiltinResult<f64> {
    let file = args
        .first()
        .map(string_like_path)
        .transpose()?
        .flatten()
        .map(|path| filesystem::ImageFile::capture(&path))
        .transpose()?;
    let (image_value, range) = parse_args(args).await.map_err(map_imshow_invalid)?;
    work.check()?;

    if let Some(path) = string_like_path(&image_value)? {
        if range != DisplayRange::Default {
            return Err(imshow_error(
                "imshow: display ranges are only supported for numeric image data",
            ));
        }
        let tensor = tensor_from_image_file(
            &path,
            runtime,
            file.as_ref().expect("filename captured before suspension"),
        )
        .await
        .map_err(map_imshow_internal)?;
        file.as_ref().expect("captured filename").check()?;
        return render_truecolor_tensor(tensor, work).await;
    }

    if is_logical_truecolor_value(&image_value) {
        return Err(imshow_error(
            "imshow: truecolor image data must be single, double, uint8, or uint16",
        ));
    }
    if range == DisplayRange::Default && is_supported_four_channel_image(&image_value) {
        crate::compatibility::ensure_builtin_extension_enabled(
            &IMSHOW_FOUR_CHANNEL_IMAGE_EXTENSION,
            BUILTIN_NAME,
        )?;
    }
    let image_value = normalize_image_value(image_value).map_err(map_imshow_invalid)?;
    if is_truecolor_value(&image_value) {
        if range != DisplayRange::Default {
            return Err(imshow_error(
                "imshow: display ranges are only supported for grayscale image data",
            ));
        }
        let tensor = tensor_from_value(image_value)
            .await
            .map_err(map_imshow_invalid)?;
        return render_truecolor_tensor(tensor, work).await;
    }

    render_grayscale_value(image_value, range, work)
        .await
        .map_err(map_imshow_invalid)
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum DisplayRange {
    Default,
    Auto,
    Limits(f64, f64),
}

async fn parse_args(
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<(Value, DisplayRange)> {
    match args.len() {
        0 => Err(imshow_error("imshow: expected image data or filename")),
        1 => Ok((
            args.into_iter().next().expect("one arg"),
            DisplayRange::Default,
        )),
        2 => {
            let mut it = args.into_iter();
            let image_value = it.next().expect("image arg");
            let range_value = it.next().expect("range arg");
            Ok((image_value, parse_display_range(range_value).await?))
        }
        _ => Err(imshow_error("imshow: too many input arguments")),
    }
}

async fn parse_display_range(value: Value) -> crate::BuiltinResult<DisplayRange> {
    let host = crate::gather_if_needed_async(&value)
        .await
        .map_err(|flow| {
            crate::builtins::common::map_control_flow_with_builtin(flow, BUILTIN_NAME)
        })?;
    match host {
        Value::Tensor(tensor) if tensor::tensor_element_len(&tensor) == 0 => Ok(DisplayRange::Auto),
        Value::Tensor(tensor) if tensor::tensor_element_len(&tensor) == 2 => {
            let values = tensor::tensor_values_f64(&tensor);
            let lo = values[0];
            let hi = values[1];
            validate_display_limits(lo, hi)
        }
        _ => Err(imshow_error(
            "imshow: display range must be [] or a two-element numeric vector",
        )),
    }
}

fn validate_display_limits(lo: f64, hi: f64) -> crate::BuiltinResult<DisplayRange> {
    if !lo.is_finite() || !hi.is_finite() || lo >= hi {
        return Err(imshow_error(
            "imshow: display range must contain finite increasing limits",
        ));
    }
    Ok(DisplayRange::Limits(lo, hi))
}

fn normalize_image_value(value: Value) -> crate::BuiltinResult<Value> {
    match value {
        Value::LogicalArray(array) => tensor::logical_to_tensor(&array)
            .map(Value::Tensor)
            .map_err(|err| imshow_error(format!("imshow: {err}"))),
        Value::Bool(flag) => Tensor::new(vec![if flag { 1.0 } else { 0.0 }], vec![1, 1])
            .map(Value::Tensor)
            .map_err(|err| imshow_error(format!("imshow: {err}"))),
        Value::Num(value) => Tensor::new(vec![value], vec![1, 1])
            .map(Value::Tensor)
            .map_err(|err| imshow_error(format!("imshow: {err}"))),
        Value::Int(value) => Tensor::new_integer(IntegerStorage::from_scalar(value), vec![1, 1])
            .map(Value::Tensor)
            .map_err(|err| imshow_error(format!("imshow: {err}"))),
        other => Ok(other),
    }
}

fn is_logical_truecolor_value(value: &Value) -> bool {
    match value {
        Value::LogicalArray(array) => array
            .shape
            .get(2)
            .is_some_and(|&channels| channels == 3 || channels == 4),
        Value::GpuTensor(handle) => {
            runmat_accelerate_api::handle_is_logical(handle)
                && handle
                    .shape()
                    .get(2)
                    .is_some_and(|&channels| channels == 3 || channels == 4)
        }
        _ => false,
    }
}

fn is_supported_four_channel_image(value: &Value) -> bool {
    match value {
        Value::Tensor(tensor) if tensor.shape().get(2) == Some(&4) => matches!(
            tensor.numeric_dtype(),
            NumericDType::F64 | NumericDType::F32 | NumericDType::U8 | NumericDType::U16
        ),
        Value::GpuTensor(handle)
            if handle.shape().get(2) == Some(&4)
                && !runmat_accelerate_api::handle_is_logical(handle) =>
        {
            matches!(
                runmat_accelerate_api::handle_integer_type(handle),
                None | Some(
                    runmat_accelerate_api::IntegerElementType::U8
                        | runmat_accelerate_api::IntegerElementType::U16
                )
            )
        }
        _ => false,
    }
}

fn is_truecolor_value(value: &Value) -> bool {
    match value {
        Value::Tensor(tensor) => tensor
            .shape()
            .get(2)
            .copied()
            .is_some_and(|c| c == 3 || c == 4),
        Value::GpuTensor(handle) => handle
            .shape()
            .get(2)
            .copied()
            .is_some_and(|c| c == 3 || c == 4),
        _ => false,
    }
}

async fn tensor_from_value(value: Value) -> crate::BuiltinResult<Tensor> {
    match value {
        Value::GpuTensor(handle) => {
            super::common::gather_tensor_from_gpu_async(handle, BUILTIN_NAME).await
        }
        other => Tensor::try_from(&other).map_err(|err| imshow_error(format!("imshow: {err}"))),
    }
}

async fn render_grayscale_value(
    value: Value,
    range: DisplayRange,
    work: &super::coordinate_admission::CoordinateWork<'_>,
) -> crate::BuiltinResult<f64> {
    let retained = tensor_from_value(value.clone()).await?;
    let c_input = SurfaceDataInput::from_value(value, BUILTIN_NAME)?;
    let (rows, cols) = c_input.grid_shape(BUILTIN_NAME)?;
    let x_axis = default_axis_vec(cols);
    let y_axis = default_image_y_axis(rows);
    let color_limits = display_range_for_input(&c_input, range).await?;
    let mut surface = build_grayscale_image_surface(
        SurfaceDataInput::Host(retained.clone()),
        x_axis,
        y_axis,
        color_limits,
    )
    .await?;

    surface = surface
        .with_flatten_z(true)
        .with_image_mode(true)
        .with_colormap(ColorMap::Gray)
        .with_shading(ShadingMode::None)
        .with_color_limits(Some(color_limits));
    render_surface(surface, Some(color_limits), retained, work).await
}

async fn render_truecolor_tensor(
    tensor: Tensor,
    work: &super::coordinate_admission::CoordinateWork<'_>,
) -> crate::BuiltinResult<f64> {
    let (rows, cols) = truecolor_shape(&tensor)?;
    let x_host = default_axis_vec(cols);
    let y_host = default_image_y_axis(rows);
    let surface = build_truecolor_image_surface(tensor.clone(), x_host, y_host)?
        .with_flatten_z(true)
        .with_image_mode(true)
        .with_shading(ShadingMode::None);
    render_surface(surface, None, tensor, work).await
}

async fn render_surface(
    surface: SurfacePlot,
    color_limits: Option<(f64, f64)>,
    c_data: Tensor,
    work: &super::coordinate_admission::CoordinateWork<'_>,
) -> crate::BuiltinResult<f64> {
    // An intensity image sets the axes colormap to gray, as MATLAB's imshow does.
    let grayscale = color_limits.is_some() && surface.colormap == ColorMap::Gray;
    let mut surface = Some(surface);
    let plot_index_out = Rc::new(RefCell::new(None));
    let plot_index_slot = Rc::clone(&plot_index_out);
    let figure_handle = crate::builtins::plotting::current_figure_handle();
    let opts = PlotRenderOptions {
        axis_equal: Some(true),
        ..Default::default()
    };
    work.check()?;
    let render_result = render_active_plot(BUILTIN_NAME, opts, move |figure, axes| {
        if let Some(limits) = color_limits {
            figure.set_axes_color_limits(axes, Some(limits));
        }
        if grayscale {
            figure.set_axes_colormap(axes, ColorMap::Gray);
        }
        // MATLAB's imshow shows the image without axes.
        let mut style = figure
            .axes_metadata(axes)
            .map(|meta| meta.axes_style.clone())
            .unwrap_or_default();
        style.visible = false;
        figure.set_axes_style(axes, style);
        let plot_index = figure
            .add_surface_plot_on_axes(surface.take().expect("imshow plot consumed once"), axes);
        *plot_index_slot.borrow_mut() = Some((axes, plot_index));
        Ok(())
    });
    let Some((axes, plot_index)) = *plot_index_out.borrow() else {
        return render_result.map(|_| f64::NAN);
    };
    let handle = crate::builtins::plotting::state::register_image_handle(
        figure_handle,
        axes,
        plot_index,
        Some(c_data),
        "scaled",
    );
    if let Err(err) = render_result {
        if crate::builtins::plotting::state::presentation_unavailable(&err) {
            return Ok(handle);
        }
        return Err(map_imshow_internal(err));
    }
    Ok(handle)
}

async fn display_range_for_input(
    input: &SurfaceDataInput,
    range: DisplayRange,
) -> crate::BuiltinResult<(f64, f64)> {
    match range {
        DisplayRange::Default => {
            let limits = match input {
                SurfaceDataInput::Host(tensor) => dtype_default_limits(tensor.numeric_dtype()),
                SurfaceDataInput::Gpu(handle) => gpu_default_limits(handle),
            };
            Ok(limits)
        }
        DisplayRange::Limits(lo, hi) => Ok((lo, hi)),
        DisplayRange::Auto => {
            let (lo, hi) = match input {
                SurfaceDataInput::Host(tensor) => finite_tensor_bounds(tensor),
                SurfaceDataInput::Gpu(handle) => {
                    let (lo, hi) =
                        super::gpu_helpers::axis_bounds_async(handle, BUILTIN_NAME).await?;
                    (lo as f64, hi as f64)
                }
            };
            Ok(expand_degenerate_limits(lo, hi))
        }
    }
}

fn gpu_default_limits(handle: &runmat_accelerate_api::GpuTensorHandle) -> (f64, f64) {
    let Some(element_type) = runmat_accelerate_api::handle_integer_type(handle) else {
        return (0.0, 1.0);
    };
    let dtype = match element_type {
        runmat_accelerate_api::IntegerElementType::I8 => NumericDType::I8,
        runmat_accelerate_api::IntegerElementType::I16 => NumericDType::I16,
        runmat_accelerate_api::IntegerElementType::I32 => NumericDType::I32,
        runmat_accelerate_api::IntegerElementType::I64 => NumericDType::I64,
        runmat_accelerate_api::IntegerElementType::U8 => NumericDType::U8,
        runmat_accelerate_api::IntegerElementType::U16 => NumericDType::U16,
        runmat_accelerate_api::IntegerElementType::U32 => NumericDType::U32,
        runmat_accelerate_api::IntegerElementType::U64 => NumericDType::U64,
    };
    dtype_default_limits(dtype)
}

fn finite_tensor_bounds(tensor: &Tensor) -> (f64, f64) {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    let values = tensor::tensor_values_f64_cow(tensor);
    for &value in values.iter() {
        if value.is_finite() {
            lo = lo.min(value);
            hi = hi.max(value);
        }
    }
    if lo.is_finite() && hi.is_finite() {
        (lo, hi)
    } else {
        (0.0, 1.0)
    }
}

fn expand_degenerate_limits(lo: f64, hi: f64) -> (f64, f64) {
    if lo < hi {
        return (lo, hi);
    }
    if lo > 0.0 {
        (0.0, lo)
    } else if lo < 0.0 {
        (lo, 0.0)
    } else {
        (0.0, 1.0)
    }
}

fn dtype_default_limits(dtype: NumericDType) -> (f64, f64) {
    match dtype {
        NumericDType::I8 => (i8::MIN as f64, i8::MAX as f64),
        NumericDType::I16 => (i16::MIN as f64, i16::MAX as f64),
        NumericDType::I32 => (i32::MIN as f64, i32::MAX as f64),
        NumericDType::I64 => (i64::MIN as f64, i64::MAX as f64),
        NumericDType::U8 => (0.0, 255.0),
        NumericDType::U16 => (0.0, 65535.0),
        NumericDType::U32 => (0.0, u32::MAX as f64),
        NumericDType::U64 => (0.0, u64::MAX as f64),
        NumericDType::F32 | NumericDType::F64 => (0.0, 1.0),
    }
}

fn default_axis_vec(len: usize) -> Vec<f64> {
    (1..=len).map(|idx| idx as f64).collect()
}

fn default_image_y_axis(rows: usize) -> Vec<f64> {
    (1..=rows).rev().map(|idx| idx as f64).collect()
}

fn truecolor_shape(tensor: &Tensor) -> crate::BuiltinResult<(usize, usize)> {
    let shape = tensor.shape();
    let rows = shape.first().copied().unwrap_or(0);
    let cols = shape.get(1).or_else(|| shape.first()).copied().unwrap_or(0);
    let channels = shape.get(2).copied().unwrap_or(1);
    if rows == 0 || cols == 0 || (channels != 3 && channels != 4) {
        return Err(imshow_error(
            "imshow: truecolor image data must be MxNx3 or MxNx4",
        ));
    }
    let expected_len = rows * cols * channels;
    if tensor::tensor_element_len(tensor) != expected_len {
        return Err(imshow_error("imshow: truecolor image data length mismatch"));
    }
    Ok((rows, cols))
}

fn build_truecolor_image_surface(
    tensor: Tensor,
    x_axis: Vec<f64>,
    y_axis: Vec<f64>,
) -> crate::BuiltinResult<SurfacePlot> {
    let shape = tensor.shape();
    let image_rows = shape.first().copied().unwrap_or(0);
    let image_cols = shape.get(1).or_else(|| shape.first()).copied().unwrap_or(0);
    if x_axis.len() != image_cols || y_axis.len() != image_rows {
        return Err(imshow_error(
            "imshow: truecolor image axes must match image columns and rows",
        ));
    }
    let channels = shape.get(2).copied().unwrap_or(3);
    let dtype = tensor.numeric_dtype();
    let scale = match dtype {
        NumericDType::U8 => 1.0f32 / 255.0,
        NumericDType::U16 => 1.0f32 / 65535.0,
        NumericDType::F32 | NumericDType::F64 => 1.0,
        NumericDType::I8
        | NumericDType::I16
        | NumericDType::I32
        | NumericDType::I64
        | NumericDType::U32
        | NumericDType::U64 => {
            return Err(imshow_error(format!(
                "imshow: truecolor image data does not support {} values",
                dtype.class_name()
            )));
        }
    };
    let values = tensor::tensor_values_f64_cow(&tensor);
    let mut grid = vec![vec![glam::Vec4::ZERO; image_rows]; image_cols];
    for row in 0..image_rows {
        for col in 0..image_cols {
            let base = row + image_rows * col;
            let r = values[base] as f32 * scale;
            let g = values[base + image_rows * image_cols] as f32 * scale;
            let b = values[base + 2 * image_rows * image_cols] as f32 * scale;
            let a = if channels == 4 {
                values[base + 3 * image_rows * image_cols] as f32 * scale
            } else {
                1.0
            };
            grid[col][row] = glam::Vec4::new(r, g, b, a);
        }
    }
    let z = vec![vec![0.0; image_rows]; image_cols];
    Ok(SurfacePlot::new(x_axis, y_axis, z)
        .map_err(|err| imshow_error(format!("imshow: {err}")))?
        .with_flatten_z(true)
        .with_image_mode(true)
        .with_color_grid(grid)
        .with_shading(ShadingMode::None))
}

async fn build_grayscale_image_surface(
    input: SurfaceDataInput,
    x_axis: Vec<f64>,
    y_axis: Vec<f64>,
    color_limits: (f64, f64),
) -> crate::BuiltinResult<SurfacePlot> {
    let tensor = match input {
        SurfaceDataInput::Host(tensor) => tensor,
        SurfaceDataInput::Gpu(handle) => {
            super::common::gather_tensor_from_gpu_async(handle, BUILTIN_NAME).await?
        }
    };
    let grid = tensor_to_image_grid(tensor, x_axis.len(), y_axis.len())?;
    let color_grid = grayscale_color_grid(&grid, color_limits);
    Ok(SurfacePlot::new(x_axis, y_axis, grid)
        .map_err(|err| imshow_error(format!("imshow: {err}")))?
        .with_flatten_z(true)
        .with_image_mode(true)
        .with_colormap(ColorMap::Gray)
        .with_color_grid(color_grid)
        .with_shading(ShadingMode::None)
        .with_color_limits(Some(color_limits)))
}

fn tensor_to_image_grid(
    tensor: Tensor,
    cols: usize,
    rows: usize,
) -> crate::BuiltinResult<Vec<Vec<f64>>> {
    if tensor::tensor_element_len(&tensor) != rows * cols {
        return Err(imshow_error(format!(
            "imshow: image data must contain exactly {} values ({}x{})",
            rows * cols,
            rows,
            cols
        )));
    }
    let values = tensor::tensor_values_f64_cow(&tensor);
    let mut grid = vec![vec![0.0; rows]; cols];
    for row in 0..rows {
        for (col, col_vec) in grid.iter_mut().enumerate().take(cols) {
            col_vec[row] = values[row + rows * col];
        }
    }
    Ok(grid)
}

fn grayscale_color_grid(grid: &[Vec<f64>], color_limits: (f64, f64)) -> Vec<Vec<glam::Vec4>> {
    grid.iter()
        .map(|col| {
            col.iter()
                .map(|&value| {
                    let gray = grayscale_level(value, color_limits);
                    glam::Vec4::new(gray, gray, gray, 1.0)
                })
                .collect()
        })
        .collect()
}

fn grayscale_level(value: f64, color_limits: (f64, f64)) -> f32 {
    if !value.is_finite() {
        return 0.0;
    }
    let (lo, hi) = color_limits;
    let denom = hi - lo;
    if denom <= 0.0 || !denom.is_finite() {
        return 0.0;
    }
    ((value - lo) / denom).clamp(0.0, 1.0) as f32
}

async fn tensor_from_image_file(
    path: &str,
    runtime: Option<&crate::context::RuntimeContext>,
    file: &filesystem::ImageFile,
) -> crate::BuiltinResult<Tensor> {
    let bytes = file.read(runtime).await?;
    file.check()?;
    let reader = image::io::Reader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|err| {
            imshow_error(format!(
                "imshow: unable to identify image file '{path}' ({err})"
            ))
        })?;
    let image = reader.decode().map_err(|err| {
        imshow_error(format!(
            "imshow: unable to decode image file '{path}' ({err})"
        ))
    })?;
    let rgba = image.to_rgba8();
    let (width, height) = rgba.dimensions();
    let rows = height as usize;
    let cols = width as usize;
    let channels = 4;
    let plane = rows * cols;
    let mut data = vec![0.0; plane * channels];
    for row in 0..rows {
        for col in 0..cols {
            let pixel = rgba.get_pixel(col as u32, row as u32).0;
            let base = row + rows * col;
            data[base] = f64::from(pixel[0]) / 255.0;
            data[base + plane] = f64::from(pixel[1]) / 255.0;
            data[base + 2 * plane] = f64::from(pixel[2]) / 255.0;
            data[base + 3 * plane] = f64::from(pixel[3]) / 255.0;
        }
    }
    Tensor::new_with_dtype(data, vec![rows, cols, channels], NumericDType::F64)
        .map_err(|err| imshow_error(format!("imshow: {err}")))
}

fn string_like_path(value: &Value) -> crate::BuiltinResult<Option<String>> {
    match value {
        Value::String(runmat_value::StringElement::Text(s)) => Ok(Some(s.as_str().to_owned())),
        Value::StringArray(array) => scalar_string_array(array).map(Some),
        Value::CharArray(chars) => scalar_char_array(chars).map(Some),
        _ => Ok(None),
    }
}

fn scalar_string_array(array: &StringArray) -> crate::BuiltinResult<String> {
    if array.data().len() == 1 {
        array.data()[0]
            .as_str()
            .map(str::to_owned)
            .ok_or_else(|| imshow_error("imshow: filename must be a string scalar"))
    } else {
        Err(imshow_error("imshow: filename must be a string scalar"))
    }
}

fn scalar_char_array(chars: &CharArray) -> crate::BuiltinResult<String> {
    if chars.rows == 1 {
        Ok(
            runmat_value::decode_utf16_code_units(chars.data()).map_err(|source| {
                crate::builtins::plotting::plotting_error_with_source(
                    "imshow",
                    source.to_string(),
                    source,
                )
            })?,
        )
    } else {
        Err(imshow_error(
            "imshow: filename must be a character row vector",
        ))
    }
}

fn imshow_error(message: impl Into<String>) -> crate::RuntimeError {
    imshow_invalid(message.into())
}

#[cfg(test)]
#[path = "imshow_tests.rs"]
mod tests;
