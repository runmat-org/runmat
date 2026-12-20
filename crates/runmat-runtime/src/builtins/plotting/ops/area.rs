use runmat_builtins::BuiltinErrorDescriptor;
pub use runmat_builtins::{
    AREA_ERROR_INTERNAL, AREA_ERROR_INVALID_ARGUMENT, AREA_LINESPEC_EXTENSION,
};
use runmat_macros::runtime_builtin;
use runmat_plot::plots::AreaPlot;
use runmat_value::{IntegerStorage, NumericScalar, Tensor, Value};
use std::cell::RefCell;
use std::cmp::Ordering;
use std::rc::Rc;

use crate::builtins::common::spec::{
    BroadcastSemantics, BuiltinFusionSpec, BuiltinGpuSpec, ConstantStrategy, GpuOpKind,
    ReductionNaN, ResidencyPolicy, ShapeRequirements,
};
use crate::builtins::common::tensor as tensor_utils;
use crate::builtins::plotting::common::gather_tensor_from_gpu_async;

use super::op_common::line_inputs::NumericInput;
use super::state::{render_active_plot, PlotRenderOptions};
use super::style::{parse_line_style_args, LineStyleParseOptions};
use crate::build_runtime_error;

const BUILTIN_NAME: &str = "area";
type AreaSeries = Vec<(Vec<f64>, Vec<f64>, Option<Vec<f64>>)>;
const MATLAB_COLOR_ORDER: [glam::Vec4; 7] = [
    glam::Vec4::new(0.0, 0.447, 0.741, 0.4),
    glam::Vec4::new(0.85, 0.325, 0.098, 0.4),
    glam::Vec4::new(0.929, 0.694, 0.125, 0.4),
    glam::Vec4::new(0.494, 0.184, 0.556, 0.4),
    glam::Vec4::new(0.466, 0.674, 0.188, 0.4),
    glam::Vec4::new(0.301, 0.745, 0.933, 0.4),
    glam::Vec4::new(0.635, 0.078, 0.184, 0.4),
];

fn area_error_with_detail(
    error: &'static BuiltinErrorDescriptor,
    detail: impl AsRef<str>,
) -> crate::RuntimeError {
    let message = format!("{}: {}", error.message, detail.as_ref());
    let mut builder = build_runtime_error(message).with_builtin(BUILTIN_NAME);
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

#[runmat_macros::register_gpu_spec(builtin_path = "crate::builtins::plotting::area")]
pub const GPU_SPEC: BuiltinGpuSpec = BuiltinGpuSpec {
    name: "area",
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
    notes:
        "area is a plotting sink; GPU inputs may remain on device when a shared WGPU context is installed.",
};

#[runmat_macros::register_fusion_spec(builtin_path = "crate::builtins::plotting::area")]
pub const FUSION_SPEC: BuiltinFusionSpec = BuiltinFusionSpec {
    name: "area",
    shape: ShapeRequirements::Any,
    constant_strategy: ConstantStrategy::InlineLiteral,
    elementwise: None,
    reduction: None,
    emits_nan: false,
    notes: "area performs rendering and terminates fusion graphs.",
};

#[runtime_builtin(
    name = "area",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::area"
)]
pub async fn area_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    crate::output_count::validate_fixed_outputs(
        &runmat_builtins::AREA_DESCRIPTOR,
        &runmat_builtins::COORDINATE_ERROR_TOO_MANY_OUTPUTS,
        "area",
    )?;
    let work = super::coordinate_admission::CoordinateWork::admit(runtime.as_ref(), "area")?;
    // Keep the original rooted owner alive even when helpers extract native data.
    let _arguments = args.fork();
    work.finish(area_impl(args, &work).await)
}

async fn area_impl(
    args: crate::call::BuiltinArguments,
    work: &super::coordinate_admission::CoordinateWork<'_>,
) -> crate::BuiltinResult<Value> {
    let (target_axes, x_value, y_value, rest) = parse_area_args(args)?;
    if begins_with_linespec(&rest)? {
        crate::compatibility::ensure_builtin_extension_enabled(
            &AREA_LINESPEC_EXTENSION,
            BUILTIN_NAME,
        )?;
    }
    let x_input = area_numeric_input(x_value, "X")?;
    let y_input = area_numeric_input(y_value, "Y")?;
    let parsed = parse_area_style_args(&rest).await?;
    let mut prepared = prepare_area_plots(x_input, y_input, &parsed).await?;

    let plot_handles = Rc::new(RefCell::new(Vec::new()));
    let plot_handles_slot = Rc::clone(&plot_handles);
    let figure_handle = crate::builtins::plotting::current_figure_handle();
    work.check()?;
    let render_result = render_active_plot(
        BUILTIN_NAME,
        PlotRenderOptions::default(),
        move |figure, axes| {
            let axes = target_axes.unwrap_or(axes);
            for plot in prepared.drain(..) {
                let plot_index = figure.add_area_plot_on_axes(plot, axes);
                plot_handles_slot.borrow_mut().push((axes, plot_index));
            }
            Ok(())
        },
    );
    if let Err(err) = render_result {
        if !crate::builtins::plotting::state::presentation_unavailable(&err) {
            return Err(err);
        }
    }
    let handles = plot_handles
        .borrow()
        .iter()
        .map(|(axes, plot_index)| {
            crate::builtins::plotting::state::register_area_handle(
                figure_handle,
                *axes,
                *plot_index,
            )
        })
        .collect::<Vec<_>>();
    Ok(super::line::handles_value(handles))
}

async fn prepare_area_plots(
    x: NumericInput,
    y: NumericInput,
    parsed: &ParsedAreaStyle,
) -> crate::BuiltinResult<Vec<AreaPlot>> {
    if matches!(&x, NumericInput::Host(tensor) if host_x_is_nondecreasing_vector(tensor)) {
        if let Some(y_gpu) = y.gpu_handle() {
            if let Some(plots) = build_area_gpu_plots(&x, y_gpu, parsed).await? {
                return Ok(plots);
            }
        }
    }
    let x = x.into_tensor_async(BUILTIN_NAME).await?;
    let y = y.into_tensor_async(BUILTIN_NAME).await?;
    let series = area_series_from_tensors(&x, &y)?;
    series
        .into_iter()
        .enumerate()
        .map(|(idx, (x, upper, lower))| {
            let mut plot = AreaPlot::new(x, upper)
                .map_err(|e| area_error_with_detail(&AREA_ERROR_INTERNAL, &e))?;
            plot.baseline = parsed.base_value;
            if let Some(lower) = lower {
                plot = plot.with_lower_curve(lower);
            }
            plot.color = parsed
                .color
                .unwrap_or(MATLAB_COLOR_ORDER[idx % MATLAB_COLOR_ORDER.len()]);
            plot.label = Some(
                parsed
                    .label
                    .clone()
                    .unwrap_or_else(|| format!("Series {}", idx + 1)),
            );
            if let Some(visible) = parsed.visible {
                plot.set_visible(visible);
            }
            Ok(plot)
        })
        .collect()
}

async fn build_area_gpu_plots(
    x: &NumericInput,
    y: &runmat_accelerate_api::GpuTensorHandle,
    parsed: &ParsedAreaStyle,
) -> crate::BuiltinResult<Option<Vec<AreaPlot>>> {
    let mut gpu_exports = super::gpu_helpers::GpuBufferExports::default();
    let Some(y_ref) = gpu_exports.export(y, BUILTIN_NAME)? else {
        return Ok(None);
    };
    let context = super::gpu_helpers::ensure_shared_wgpu_context(BUILTIN_NAME)?;
    let (rows, cols) = area_shape_from_gpu_shape(&y_ref.shape, y_ref.len);
    let scalar = runmat_plot::gpu::ScalarType::from_is_f64(
        y_ref.precision == runmat_accelerate_api::ProviderPrecision::F64,
    );
    let (x_axis, x_source, x_bounds) = match x {
        NumericInput::Gpu(handle) => {
            let x_ref = gpu_exports.export(handle, BUILTIN_NAME)?.ok_or_else(|| {
                area_error_with_detail(&AREA_ERROR_INTERNAL, "unable to export GPU X data")
            })?;
            if x_ref.len != rows {
                return Err(area_error_with_detail(
                    &AREA_ERROR_INVALID_ARGUMENT,
                    "X length must match rows of Y",
                ));
            }
            let bounds = super::gpu_helpers::axis_bounds_async(handle, BUILTIN_NAME).await?;
            (
                runmat_plot::gpu::axis::AxisData::Buffer(x_ref.clone().into()),
                runmat_plot::gpu::axis::OwnedAxisData::Buffer(x_ref.clone().into()),
                bounds,
            )
        }
        NumericInput::Host(tensor) => {
            let values = vector_from_tensor(tensor)?;
            if values.len() != rows {
                return Err(area_error_with_detail(
                    &AREA_ERROR_INVALID_ARGUMENT,
                    "X length must match rows of Y",
                ));
            }
            let axis = match scalar {
                runmat_plot::gpu::ScalarType::F32 => {
                    let values_f32: Vec<f32> = values.iter().map(|v| *v as f32).collect();
                    let axis = runmat_plot::gpu::axis::AxisData::F32(&values_f32);
                    let buffer = context
                        .access
                        .with_shared(|emission| {
                            runmat_plot::gpu::axis::axis_storage_buffer(
                                emission,
                                "area host x axis",
                                &axis,
                                scalar,
                            )
                        })
                        .map_err(|error| error.to_string())
                        .and_then(|result| result)
                        .map_err(|e| area_error_with_detail(&AREA_ERROR_INTERNAL, e))?;
                    runmat_plot::gpu::axis::AxisData::Buffer(buffer)
                }
                runmat_plot::gpu::ScalarType::F64 => {
                    let axis = runmat_plot::gpu::axis::AxisData::F64(&values);
                    let buffer = context
                        .access
                        .with_shared(|emission| {
                            runmat_plot::gpu::axis::axis_storage_buffer(
                                emission,
                                "area host x axis",
                                &axis,
                                scalar,
                            )
                        })
                        .map_err(|error| error.to_string())
                        .and_then(|result| result)
                        .map_err(|e| area_error_with_detail(&AREA_ERROR_INTERNAL, e))?;
                    runmat_plot::gpu::axis::AxisData::Buffer(buffer)
                }
            };
            (
                axis,
                runmat_plot::gpu::axis::OwnedAxisData::F64(values.clone()),
                (
                    values.first().copied().unwrap_or(0.0) as f32,
                    values.last().copied().unwrap_or(0.0) as f32,
                ),
            )
        }
    };
    let mut plots = Vec::with_capacity(cols);
    let (min_cell, max_cell) = super::gpu_helpers::axis_bounds_async(y, BUILTIN_NAME).await?;
    let min_stack = if min_cell < 0.0 {
        parsed.base_value as f32 + (min_cell * cols as f32)
    } else {
        parsed.base_value as f32
    };
    let max_stack = if max_cell > 0.0 {
        parsed.base_value as f32 + (max_cell * cols as f32)
    } else {
        parsed.base_value as f32
    };
    for idx in 0..cols {
        let inputs = runmat_plot::gpu::area::AreaGpuInputs {
            x_axis: x_axis.clone(),
            y_buffer: y_ref.clone().into(),
            rows: rows as u32,
            cols: cols as u32,
            target_col: idx as u32,
            scalar,
        };
        let gpu_source = runmat_plot::plots::AreaGpuSource {
            x_axis: x_source.clone(),
            y_buffer: inputs.y_buffer.clone(),
            rows,
            cols,
            target_col: idx,
            scalar,
        };
        let gpu_vertices = context
            .access
            .with_shared(|emission| {
                runmat_plot::gpu::area::pack_vertices(
                    emission,
                    &inputs,
                    &runmat_plot::gpu::area::AreaGpuParams {
                        color: parsed
                            .color
                            .unwrap_or(MATLAB_COLOR_ORDER[idx % MATLAB_COLOR_ORDER.len()]),
                        baseline: parsed.base_value as f32,
                    },
                )
            })
            .map_err(|error| error.to_string())
            .and_then(|result| result)
            .map_err(|e| {
                area_error_with_detail(
                    &AREA_ERROR_INTERNAL,
                    format!("failed to build GPU vertices: {e}"),
                )
            })?;
        let mut plot = AreaPlot::from_gpu_buffer(
            parsed
                .color
                .unwrap_or(MATLAB_COLOR_ORDER[idx % MATLAB_COLOR_ORDER.len()]),
            parsed.base_value,
            None,
            gpu_vertices,
            (rows - 1) * 6,
            runmat_plot::core::BoundingBox::new(
                glam::Vec3::new(x_bounds.0, min_stack, 0.0),
                glam::Vec3::new(x_bounds.1, max_stack, 0.0),
            ),
        )
        .with_gpu_source(gpu_source);
        plot.label = Some(
            parsed
                .label
                .clone()
                .unwrap_or_else(|| format!("Series {}", idx + 1)),
        );
        if let Some(visible) = parsed.visible {
            plot.set_visible(visible);
        }
        plots.push(plot);
    }
    Ok(Some(plots))
}

struct ParsedAreaStyle {
    visible: Option<bool>,
    color: Option<glam::Vec4>,
    label: Option<String>,
    base_value: f64,
}

async fn parse_area_style_args(args: &[Value]) -> crate::BuiltinResult<ParsedAreaStyle> {
    let mut filtered = Vec::new();
    let mut base_values = Vec::new();
    let mut idx = 0usize;
    if let Some(value) = args.first().filter(|value| is_area_numeric_scalar(value)) {
        validate_area_scalar(value)?;
        base_values.push(value);
        idx = 1;
    }
    while idx < args.len() {
        if let Some(key) = super::style::value_as_string(&args[idx]).map_err(|source| {
            crate::builtins::plotting::plotting_error_with_source(
                "area",
                source.to_string(),
                source,
            )
        })? {
            if key.trim().eq_ignore_ascii_case("BaseValue") && idx + 1 < args.len() {
                validate_area_scalar(&args[idx + 1])?;
                base_values.push(&args[idx + 1]);
                idx += 2;
                continue;
            }
        }
        filtered.push(args[idx].clone());
        idx += 1;
    }
    let parsed = parse_line_style_args(&filtered, &LineStyleParseOptions::generic(BUILTIN_NAME))?;
    let explicit_color = area_color_was_explicit(&filtered)?;
    let mut base_value = 0.0;
    for value in base_values {
        base_value = area_scalar_f64(value).await?;
    }
    Ok(ParsedAreaStyle {
        visible: parsed.appearance.visible,
        color: explicit_color.then_some(parsed.appearance.color),
        label: parsed.label,
        base_value,
    })
}

fn begins_with_linespec(args: &[Value]) -> crate::BuiltinResult<bool> {
    Ok({
        let Some(token) = args
            .first()
            .map(super::style::value_as_string)
            .transpose()
            .map_err(|source| {
                crate::builtins::plotting::plotting_error_with_source(
                    "area",
                    source.to_string(),
                    source,
                )
            })?
            .flatten()
        else {
            return Ok(false);
        };
        let token = token.trim();
        !token.is_empty()
            && token.chars().all(|ch| {
                matches!(
                    ch,
                    '-' | ':'
                        | '.'
                        | 'r'
                        | 'g'
                        | 'b'
                        | 'c'
                        | 'm'
                        | 'y'
                        | 'k'
                        | 'w'
                        | 'o'
                        | '+'
                        | '*'
                        | 'x'
                        | 's'
                        | 'd'
                        | '^'
                        | 'v'
                        | '>'
                        | '<'
                        | 'p'
                        | 'h'
                )
            })
    })
}

fn area_color_was_explicit(args: &[Value]) -> crate::BuiltinResult<bool> {
    Ok({
        if let Some(token) = args
            .first()
            .map(super::style::value_as_string)
            .transpose()
            .map_err(|source| {
                crate::builtins::plotting::plotting_error_with_source(
                    "area",
                    source.to_string(),
                    source,
                )
            })?
            .flatten()
        {
            let mut chars = token.chars().peekable();
            while let Some(ch) = chars.next() {
                match ch {
                    'y' | 'm' | 'c' | 'r' | 'g' | 'b' | 'w' | 'k' => return Ok(true),
                    '-' | '.' => {
                        if matches!(chars.peek(), Some('-' | '.')) {
                            chars.next();
                        }
                    }
                    _ => {}
                }
            }
        }
        let mut idx = 0usize;
        while idx + 1 < args.len() {
            if let Some(key) = super::style::value_as_string(&args[idx]).map_err(|source| {
                crate::builtins::plotting::plotting_error_with_source(
                    "area",
                    source.to_string(),
                    source,
                )
            })? {
                if key.trim().eq_ignore_ascii_case("Color") {
                    return Ok(true);
                }
            }
            idx += 2;
        }
        false
    })
}

fn parse_area_args(
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<(Option<usize>, Value, Value, Vec<Value>)> {
    if args.is_empty() {
        return Err(area_error_with_detail(
            &AREA_ERROR_INVALID_ARGUMENT,
            "expected Y or X,Y inputs",
        ));
    }
    let mut it = args.into_iter();
    let mut target_axes = None;
    let first = it.next().unwrap();
    let first = if let Ok(crate::builtins::plotting::properties::PlotHandle::Axes(_, axes)) =
        crate::builtins::plotting::properties::resolve_plot_handle(&first, BUILTIN_NAME)
    {
        target_axes = Some(axes);
        it.next().ok_or_else(|| {
            area_error_with_detail(
                &AREA_ERROR_INVALID_ARGUMENT,
                "expected data after axes handle",
            )
        })?
    } else {
        first
    };
    let Some(second) = it.next() else {
        let x = implicit_area_x(&first)?;
        return Ok((target_axes, Value::Tensor(x), first, Vec::new()));
    };
    if matches!(second, Value::String(_) | Value::CharArray(_)) {
        let x = implicit_area_x(&first)?;
        let mut rest = vec![second];
        rest.extend(it);
        return Ok((target_axes, Value::Tensor(x), first, rest));
    }
    if is_area_numeric_scalar(&second) && area_value_len(&first).unwrap_or(1) > 1 {
        let x = implicit_area_x(&first)?;
        let mut rest = vec![second];
        rest.extend(it);
        return Ok((target_axes, Value::Tensor(x), first, rest));
    }
    Ok((target_axes, first, second, it.collect()))
}

fn implicit_area_x(y: &Value) -> crate::BuiltinResult<Tensor> {
    let rows = match y {
        Value::Num(_) | Value::Int(_) => 1,
        Value::Tensor(tensor) => area_shape_from_tensor(tensor).0,
        Value::GpuTensor(handle) => {
            if runmat_accelerate_api::handle_is_logical(handle)
                || runmat_accelerate_api::handle_storage(handle)
                    == runmat_accelerate_api::GpuTensorStorage::ComplexInterleaved
            {
                return Err(area_error_with_detail(
                    &AREA_ERROR_INVALID_ARGUMENT,
                    "Y must be real numeric data",
                ));
            }
            let len = handle.shape().iter().product();
            area_shape_from_gpu_shape(handle.shape(), len).0
        }
        _ => {
            return Err(area_error_with_detail(
                &AREA_ERROR_INVALID_ARGUMENT,
                "Y must be real numeric data",
            ));
        }
    };
    Tensor::new((1..=rows).map(|index| index as f64).collect(), vec![rows])
        .map_err(|error| area_error_with_detail(&AREA_ERROR_INTERNAL, error))
}

fn area_value_len(value: &Value) -> Option<usize> {
    match value {
        Value::Num(_) | Value::Int(_) => Some(1),
        Value::Tensor(tensor) => Some(tensor.len()),
        Value::GpuTensor(handle) => handle
            .shape()
            .iter()
            .try_fold(1usize, |size, &dim| size.checked_mul(dim)),
        _ => None,
    }
}

fn is_area_numeric_scalar(value: &Value) -> bool {
    match value {
        Value::Num(_) | Value::Int(_) => true,
        Value::Tensor(tensor) => tensor.len() == 1,
        Value::GpuTensor(handle) => {
            handle
                .shape()
                .iter()
                .try_fold(1usize, |size, &dim| size.checked_mul(dim))
                == Some(1)
        }
        _ => false,
    }
}

fn validate_area_scalar(value: &Value) -> crate::BuiltinResult<()> {
    match value {
        Value::GpuTensor(handle)
            if handle
                .shape()
                .iter()
                .try_fold(1usize, |size, &dim| size.checked_mul(dim))
                == Some(1)
                && !runmat_accelerate_api::handle_is_logical(handle)
                && runmat_accelerate_api::handle_storage(handle)
                    != runmat_accelerate_api::GpuTensorStorage::ComplexInterleaved =>
        {
            Ok(())
        }
        Value::GpuTensor(_) => Err(area_error_with_detail(
            &AREA_ERROR_INVALID_ARGUMENT,
            "BaseValue must be a real numeric scalar",
        )),
        other => area_host_scalar_f64(other).map(|_| ()),
    }
}

async fn area_scalar_f64(value: &Value) -> crate::BuiltinResult<f64> {
    validate_area_scalar(value)?;
    match value {
        Value::GpuTensor(handle) => {
            let tensor = gather_tensor_from_gpu_async(handle.clone(), BUILTIN_NAME).await?;
            area_host_scalar_f64(&Value::Tensor(tensor))
        }
        other => area_host_scalar_f64(other),
    }
}

fn area_host_scalar_f64(value: &Value) -> crate::BuiltinResult<f64> {
    match value {
        Value::Num(value) => Ok(*value),
        Value::Int(value) => Ok(NumericScalar::from(value.clone()).materialize_f64()),
        Value::Tensor(tensor) if tensor.len() == 1 => tensor
            .numeric_value_at(0)
            .map(NumericScalar::materialize_f64)
            .ok_or_else(|| {
                area_error_with_detail(&AREA_ERROR_INVALID_ARGUMENT, "BaseValue must be numeric")
            }),
        _ => Err(area_error_with_detail(
            &AREA_ERROR_INVALID_ARGUMENT,
            "BaseValue must be a real numeric scalar",
        )),
    }
}

fn area_numeric_input(value: Value, name: &str) -> crate::BuiltinResult<NumericInput> {
    match value {
        Value::Num(value) => NumericInput::from_value(Value::Num(value), BUILTIN_NAME),
        Value::Int(value) => {
            let tensor = Tensor::new_integer(IntegerStorage::from_scalar(value), vec![1, 1])
                .map_err(|error| area_error_with_detail(&AREA_ERROR_INTERNAL, error))?;
            Ok(NumericInput::Host(tensor))
        }
        Value::Tensor(tensor) => Ok(NumericInput::Host(tensor)),
        Value::GpuTensor(handle)
            if !runmat_accelerate_api::handle_is_logical(&handle)
                && runmat_accelerate_api::handle_storage(&handle)
                    == runmat_accelerate_api::GpuTensorStorage::Real =>
        {
            Ok(NumericInput::Gpu(handle))
        }
        _ => Err(area_error_with_detail(
            &AREA_ERROR_INVALID_ARGUMENT,
            format!("{name} must be real numeric data"),
        )),
    }
}

fn vector_from_tensor(tensor: &Tensor) -> crate::BuiltinResult<Vec<f64>> {
    if !area_tensor_is_vector(tensor) {
        return Err(area_error_with_detail(
            &AREA_ERROR_INVALID_ARGUMENT,
            "X input must be a vector matching the row count of Y",
        ));
    }
    Ok(tensor_utils::tensor_values_f64(tensor))
}

fn host_x_is_nondecreasing_vector(tensor: &Tensor) -> bool {
    if !area_tensor_is_vector(tensor) {
        return false;
    }
    (1..tensor.len()).all(|index| {
        let previous = tensor
            .numeric_value_at(index - 1)
            .expect("valid X tensor storage");
        let current = tensor
            .numeric_value_at(index)
            .expect("valid X tensor storage");
        compare_numeric_scalars(previous, current) != Ordering::Greater
    })
}

fn area_tensor_is_vector(tensor: &Tensor) -> bool {
    let shape = tensor.shape();
    shape.len() <= 1 || shape[0] == 1 || shape[1] == 1
}

fn area_shape_from_tensor(tensor: &Tensor) -> (usize, usize) {
    let shape = tensor.shape();
    if area_tensor_is_vector(tensor) {
        (tensor_utils::tensor_element_len(tensor).max(1), 1)
    } else {
        (shape[0].max(1), shape[1].max(1))
    }
}

fn area_shape_from_gpu_shape(shape: &[usize], len: usize) -> (usize, usize) {
    let rows = shape.first().copied().unwrap_or(len).max(1);
    let cols = shape.get(1).copied().unwrap_or(1).max(1);
    if shape.len() <= 1 || rows == 1 || cols == 1 {
        (len.max(1), 1)
    } else {
        (rows, cols)
    }
}

fn area_series_from_tensors(x: &Tensor, y: &Tensor) -> crate::BuiltinResult<AreaSeries> {
    let (rows, cols) = area_shape_from_tensor(y);
    let x_columns = area_x_columns(x, rows, cols)?;
    let mut cumulative = vec![0.0; rows];
    let mut out: AreaSeries = Vec::with_capacity(cols);
    for (col, x_column) in x_columns.into_iter().enumerate() {
        let mut order = (0..rows).collect::<Vec<_>>();
        order.sort_by(|left, right| compare_numeric_scalars(x_column[*left], x_column[*right]));
        let x_values = order
            .iter()
            .map(|row| x_column[*row].materialize_f64())
            .collect::<Vec<_>>();
        let lower_values = cumulative.clone();
        for row in 0..rows {
            let index = if cols == 1 { row } else { col * rows + row };
            cumulative[row] += y
                .numeric_value_at(index)
                .map(NumericScalar::materialize_f64)
                .unwrap_or(0.0);
        }
        let upper = order.iter().map(|row| cumulative[*row]).collect();
        let lower = (col > 0).then(|| order.iter().map(|row| lower_values[*row]).collect());
        out.push((x_values, upper, lower));
    }
    Ok(out)
}

fn area_x_columns(
    x: &Tensor,
    rows: usize,
    cols: usize,
) -> crate::BuiltinResult<Vec<Vec<NumericScalar>>> {
    if area_tensor_is_vector(x) {
        if x.len() != rows {
            return Err(area_error_with_detail(
                &AREA_ERROR_INVALID_ARGUMENT,
                "X length must match the number of rows in Y",
            ));
        }
        let column = (0..rows)
            .map(|index| x.numeric_value_at(index).expect("validated area X storage"))
            .collect::<Vec<_>>();
        return Ok(vec![column; cols]);
    }
    // This branch admits a matrix, not the normalized series extent. Keep
    // zero-sized axes intact when comparing X with Y's plotting dimensions.
    let shape = x.shape();
    if shape.len() > 2 || shape[0] != rows || shape[1] != cols {
        return Err(area_error_with_detail(
            &AREA_ERROR_INVALID_ARGUMENT,
            "matrix X must have the same size as matrix Y",
        ));
    }
    Ok((0..cols)
        .map(|col| {
            (0..rows)
                .map(|row| {
                    x.numeric_value_at(col * rows + row)
                        .expect("validated area X matrix storage")
                })
                .collect()
        })
        .collect())
}

fn compare_numeric_scalars(left: NumericScalar, right: NumericScalar) -> Ordering {
    match (left, right) {
        (NumericScalar::F64(left), NumericScalar::F64(right)) => compare_floating(left, right),
        (NumericScalar::F32(left), NumericScalar::F32(right)) => compare_floating(left, right),
        (NumericScalar::I8(left), NumericScalar::I8(right)) => left.cmp(&right),
        (NumericScalar::I16(left), NumericScalar::I16(right)) => left.cmp(&right),
        (NumericScalar::I32(left), NumericScalar::I32(right)) => left.cmp(&right),
        (NumericScalar::I64(left), NumericScalar::I64(right)) => left.cmp(&right),
        (NumericScalar::U8(left), NumericScalar::U8(right)) => left.cmp(&right),
        (NumericScalar::U16(left), NumericScalar::U16(right)) => left.cmp(&right),
        (NumericScalar::U32(left), NumericScalar::U32(right)) => left.cmp(&right),
        (NumericScalar::U64(left), NumericScalar::U64(right)) => left.cmp(&right),
        (left, right) => compare_floating(left.materialize_f64(), right.materialize_f64()),
    }
}

fn compare_floating<T: PartialOrd>(left: T, right: T) -> Ordering {
    left.partial_cmp(&right).unwrap_or(Ordering::Equal)
}

#[cfg(test)]
#[path = "area_tests.rs"]
mod tests;
