use std::cell::RefCell;
use std::rc::Rc;

use runmat_builtins::{
    BuiltinErrorDescriptor, GPU_CDATA_EXTENSION, HEATMAP_ERROR_INTERNAL,
    HEATMAP_ERROR_INVALID_ARGUMENT,
};
#[cfg(test)]
use runmat_builtins::{
    BuiltinIntegerInputAvailability, HEATMAP_DESCRIPTOR, HEATMAP_INTEGER_CAPABILITIES,
};
use runmat_macros::runtime_builtin;
use runmat_plot::plots::{ColorMap, ShadingMode};
use runmat_value::{IntegerStorage, Tensor, Value};

use super::common::{surface_matrix_dimensions, SurfaceDataInput};
use super::op_common::surface_inputs::AxisSource;
use super::state::{color_limits_snapshot, render_active_plot, PlotRenderOptions};
#[cfg(test)]
use crate::builtins::common::tensor as tensor_utils;
use crate::{build_runtime_error, RuntimeError};

const BUILTIN_NAME: &str = "heatmap";

fn heatmap_error_with_detail(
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

fn map_heatmap_invalid(err: RuntimeError) -> RuntimeError {
    if err.identifier().is_some() {
        return err;
    }
    heatmap_error_with_detail(&HEATMAP_ERROR_INVALID_ARGUMENT, err.message)
}

fn map_heatmap_internal(err: RuntimeError) -> RuntimeError {
    if err.identifier().is_some() {
        return err;
    }
    heatmap_error_with_detail(&HEATMAP_ERROR_INTERNAL, err.message)
}

fn heatmap_invalid(detail: impl AsRef<str>) -> RuntimeError {
    heatmap_error_with_detail(&HEATMAP_ERROR_INVALID_ARGUMENT, detail)
}

#[runtime_builtin(
    name = "heatmap",
    binding_variant = "default",
    builtin_path = "crate::builtins::plotting::heatmap"
)]
pub async fn heatmap_builtin(args: crate::call::BuiltinArguments) -> crate::BuiltinResult<f64> {
    gate_gpu_cdata_extension(args.view())?;
    let ParsedHeatmap {
        x_labels,
        y_labels,
        color_data,
        rest,
    } = parse_heatmap_args(args)
        .await
        .map_err(map_heatmap_invalid)?;

    crate::builtins::plotting::properties::validate_heatmap_property_pairs(
        &rest,
        x_labels.len(),
        y_labels.len(),
        BUILTIN_NAME,
    )
    .map_err(map_heatmap_invalid)?;

    let (rows, cols) = surface_matrix_dimensions(&color_data);
    let integer_color_data = color_data.integer_storage().is_some();
    let public_color_limit_value = integer_public_color_limit_value(&color_data);
    let public_color_limits = integer_public_color_limits(&color_data);
    // MATLAB draws the first row of a heatmap at the top; the y axis runs upward, so the
    // rows are drawn in reverse order (and their labels with them).
    let render_data = flip_rows(&normalize_integer_color_data(&color_data));
    let x_axis = AxisSource::Host(default_axis(cols));
    let y_axis = AxisSource::Host(default_axis(rows));
    let color_limits = if integer_color_data {
        Some((0.0, 1.0))
    } else {
        color_limits_snapshot()
    };
    let mut surface = super::image::build_indexed_image_surface(
        &SurfaceDataInput::Host(render_data),
        &x_axis,
        &y_axis,
        ColorMap::Parula,
        color_limits,
        "scaled",
    )
    .await
    .map_err(map_heatmap_invalid)?;
    surface = surface
        .with_flatten_z(true)
        .with_image_mode(true)
        .with_colormap(ColorMap::Parula)
        .with_shading(ShadingMode::None)
        .with_cell_labels(
            heatmap_cell_labels(&color_data)
                .into_iter()
                .map(|mut column| {
                    column.reverse();
                    column
                })
                .collect(),
        );
    if color_limits.is_some() {
        surface = surface.with_color_limits(color_limits);
    }

    let mut surface = Some(surface);
    let plot_index_out = Rc::new(RefCell::new(None));
    let plot_index_slot = Rc::clone(&plot_index_out);
    let render_x_labels = x_labels.clone();
    let render_y_labels: Vec<String> = y_labels.iter().rev().cloned().collect();
    let figure_handle = crate::builtins::plotting::current_figure_handle();
    let render_result = render_active_plot(
        BUILTIN_NAME,
        PlotRenderOptions {
            // Heatmap cells fill the chart area, as in MATLAB; they are not kept square.
            axis_equal: Some(false),
            ..Default::default()
        },
        move |figure, axes| {
            let plot_index = figure.add_surface_plot_on_axes(
                surface.take().expect("heatmap plot consumed once"),
                axes,
            );
            figure.set_axes_colorbar_enabled(axes, true);
            figure.set_axes_tick_labels(
                axes,
                Some(render_x_labels.clone()),
                Some(render_y_labels.clone()),
            );
            *plot_index_slot.borrow_mut() = Some((axes, plot_index));
            Ok(())
        },
    );
    let Some((axes, plot_index)) = *plot_index_out.borrow() else {
        return render_result.map(|_| f64::NAN);
    };
    let handle = crate::builtins::plotting::state::register_heatmap_handle(
        figure_handle,
        axes,
        plot_index,
        x_labels,
        y_labels,
        color_data,
        public_color_limit_value,
    );
    if let Some(public_limits) = public_color_limits {
        crate::builtins::plotting::state::set_color_limits_for_axes(
            figure_handle,
            axes,
            Some(public_limits),
        )
        .map_err(|err| heatmap_invalid(err.to_string()))?;
        crate::builtins::plotting::state::update_plot_element(figure_handle, plot_index, |plot| {
            if let runmat_plot::plots::PlotElement::Surface(surface) = plot {
                surface.set_color_limits(Some((0.0, 1.0)));
            }
        })
        .map_err(|err| heatmap_invalid(err.to_string()))?;
    }
    if !rest.is_empty() {
        let plot_handle = crate::builtins::plotting::properties::resolve_plot_handle(
            &Value::Num(handle),
            BUILTIN_NAME,
        )?;
        crate::builtins::plotting::properties::set_properties(plot_handle, &rest, BUILTIN_NAME)
            .map_err(map_heatmap_invalid)?;
    }
    if let Err(err) = render_result {
        if crate::builtins::plotting::state::presentation_unavailable(&err) {
            return Ok(handle);
        }
        return Err(map_heatmap_internal(err));
    }
    Ok(handle)
}

struct ParsedHeatmap {
    x_labels: Vec<String>,
    y_labels: Vec<String>,
    color_data: Tensor,
    rest: Vec<Value>,
}

async fn parse_heatmap_args(
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<ParsedHeatmap> {
    if let Some(Value::Object(table)) = args.first() {
        if crate::builtins::table::is_tabular_object(table) {
            return parse_table_heatmap_args_view(args.view());
        }
    }
    let cdata_with_properties = args.len() >= 3
        && args.len() % 2 == 1
        && crate::builtins::plotting::properties::is_heatmap_property_name(&args[1]);
    if cdata_with_properties {
        let mut it = args.into_iter();
        let color_data = cdata_tensor(it.next().expect("CData")).await?;
        let (rows, cols) = surface_matrix_dimensions(&color_data);
        let x_labels = default_labels(cols);
        let y_labels = default_labels(rows);
        return Ok(ParsedHeatmap {
            x_labels,
            y_labels,
            color_data,
            rest: it.collect(),
        });
    }
    match args.len() {
        0 => Err(heatmap_invalid(
            "expected CData or XValues,YValues,CData input",
        )),
        1 => {
            let color_data = cdata_tensor(args.into_iter().next().expect("one arg")).await?;
            let (rows, cols) = surface_matrix_dimensions(&color_data);
            let x_labels = default_labels(cols);
            let y_labels = default_labels(rows);
            Ok(ParsedHeatmap {
                x_labels,
                y_labels,
                color_data,
                rest: Vec::new(),
            })
        }
        2 => Err(heatmap_invalid(
            "expected CData or XValues,YValues,CData input",
        )),
        _ => {
            let mut it = args.into_iter();
            let x = it.next().expect("x labels");
            let y = it.next().expect("y labels");
            let c = it.next().expect("cdata");
            let rest: Vec<Value> = it.collect();
            let color_data = cdata_tensor(c).await?;
            let (rows, cols) = surface_matrix_dimensions(&color_data);
            let x_labels = labels_from_value(&x, cols, "XValues")?;
            let y_labels = labels_from_value(&y, rows, "YValues")?;
            Ok(ParsedHeatmap {
                x_labels,
                y_labels,
                color_data,
                rest,
            })
        }
    }
}

#[cfg(test)]
fn parse_table_heatmap_args(args: &[Value]) -> crate::BuiltinResult<ParsedHeatmap> {
    parse_table_heatmap_args_view(crate::call::FunctionArgumentView::from_slice(args))
}

fn parse_table_heatmap_args_view(
    args: crate::call::FunctionArgumentView<'_>,
) -> crate::BuiltinResult<ParsedHeatmap> {
    let (Some(Value::Object(table)), Some(x), Some(y)) = (args.first(), args.get(1), args.get(2))
    else {
        return Err(heatmap_invalid(
            "table heatmap requires SourceTable, XVariable, and YVariable",
        ));
    };
    let options = args.range(3..).expect("validated table heatmap prefix");
    if !options.len().is_multiple_of(2) {
        return Err(heatmap_invalid(
            "table heatmap properties must be name/value pairs",
        ));
    }
    let mut color_variable = None;
    let mut method = None;
    let mut rest = Vec::new();
    for pair in options.chunks_exact(2) {
        let name =
            crate::builtins::plotting::properties::property_name_text(&pair[0], BUILTIN_NAME)
                .map_err(map_heatmap_invalid)?;
        if name.eq_ignore_ascii_case("ColorVariable") {
            color_variable = Some(pair.get(1).expect("heatmap option value"));
        } else if name.eq_ignore_ascii_case("ColorMethod") {
            let value =
                crate::builtins::plotting::properties::property_name_text(&pair[1], BUILTIN_NAME)
                    .map_err(map_heatmap_invalid)?;
            method = Some(
                crate::builtins::table::HeatmapAggregation::parse(&value)
                    .ok_or_else(|| heatmap_invalid("unsupported table ColorMethod"))?,
            );
        } else {
            rest.extend(pair.iter().cloned());
        }
    }
    let method = method.unwrap_or(if color_variable.is_some() {
        crate::builtins::table::HeatmapAggregation::Mean
    } else {
        crate::builtins::table::HeatmapAggregation::Count
    });
    let aggregated =
        crate::builtins::table::aggregate_heatmap_table(table, x, y, color_variable, method)
            .map_err(map_heatmap_invalid)?;
    Ok(ParsedHeatmap {
        x_labels: aggregated.x_labels,
        y_labels: aggregated.y_labels,
        color_data: aggregated.color_data,
        rest,
    })
}

async fn cdata_tensor(value: Value) -> crate::BuiltinResult<Tensor> {
    let tensor = match value {
        Value::GpuTensor(handle) => {
            if handle.shape().first().copied().unwrap_or(0) == 0
                || handle.shape().get(1).copied().unwrap_or(0) == 0
                || handle
                    .shape()
                    .iter()
                    .skip(2)
                    .any(|&dimension| dimension != 1)
            {
                return Err(heatmap_invalid(
                    "CData must be a nonempty 2-D numeric matrix",
                ));
            }
            let provider =
                runmat_accelerate_api::provider_for_handle(&handle).ok_or_else(|| {
                    heatmap_invalid("no acceleration provider owns the GPU CData handle")
                })?;
            let downloaded =
                crate::builtins::common::gpu_helpers::download_value_preserving_residency_async(
                    provider, &handle,
                )
                .await
                .map_err(map_heatmap_invalid)?;
            Tensor::try_from(&downloaded).map_err(|e| heatmap_invalid(&e))?
        }
        other => Tensor::try_from(&other).map_err(|e| heatmap_invalid(&e))?,
    };
    let (rows, cols) = surface_matrix_dimensions(&tensor);
    if rows == 0 || cols == 0 {
        return Err(heatmap_invalid("CData must contain at least a 2-D grid"));
    }
    if tensor
        .shape()
        .iter()
        .skip(2)
        .any(|&dimension| dimension != 1)
    {
        return Err(heatmap_invalid("CData must be a 2-D numeric matrix"));
    }
    Ok(tensor)
}

fn gate_gpu_cdata_extension(
    args: crate::call::FunctionArgumentView<'_>,
) -> crate::BuiltinResult<()> {
    if matches!(args.first(), Some(Value::Object(table)) if crate::builtins::table::is_tabular_object(table))
    {
        return Ok(());
    }
    let cdata_with_properties = args.len() >= 3
        && args.len() % 2 == 1
        && crate::builtins::plotting::properties::is_heatmap_property_name(&args[1]);
    let cdata = match args.len() {
        1 => args.first(),
        _ if cdata_with_properties => args.first(),
        3.. => args.get(2),
        _ => None,
    };
    if matches!(cdata, Some(Value::GpuTensor(_))) {
        crate::compatibility::ensure_builtin_extension_enabled(&GPU_CDATA_EXTENSION, BUILTIN_NAME)?;
    }
    Ok(())
}

fn integer_public_color_limits(tensor: &Tensor) -> Option<(f64, f64)> {
    let limits = integer_public_color_limit_value(tensor)?;
    let values = limits.materialize_f64();
    let (minimum, maximum) = (values[0], values[1]);
    if minimum < maximum {
        Some((minimum, maximum))
    } else if minimum.is_finite() {
        Some((minimum, next_f64_up(minimum)))
    } else {
        None
    }
}

fn integer_public_color_limit_value(tensor: &Tensor) -> Option<Tensor> {
    let storage = tensor.integer_storage()?;
    macro_rules! limits {
        ($variant:ident, $values:expr) => {{
            let minimum = *$values.iter().min()?;
            let maximum = *$values.iter().max()?;
            if minimum == maximum {
                let (lower, upper) = match maximum.checked_add(1) {
                    Some(upper) => (minimum, upper),
                    None => (minimum.checked_sub(1)?, maximum),
                };
                IntegerStorage::$variant(vec![lower, upper])
            } else {
                IntegerStorage::$variant(vec![minimum, maximum])
            }
        }};
    }
    let limits = match storage {
        IntegerStorage::I8(values) => limits!(I8, values),
        IntegerStorage::I16(values) => limits!(I16, values),
        IntegerStorage::I32(values) => limits!(I32, values),
        IntegerStorage::I64(values) => limits!(I64, values),
        IntegerStorage::U8(values) => limits!(U8, values),
        IntegerStorage::U16(values) => limits!(U16, values),
        IntegerStorage::U32(values) => limits!(U32, values),
        IntegerStorage::U64(values) => limits!(U64, values),
    };
    Tensor::new_integer(limits, vec![1, 2]).ok()
}

pub(crate) fn public_color_limits_for_value(
    value: &Value,
    builtin: &'static str,
) -> crate::BuiltinResult<(f64, f64)> {
    if let Ok(tensor) = Tensor::try_from(value) {
        if integer_limits_are_ordered(&tensor) {
            let values = tensor.materialize_f64();
            return Ok((
                values[0],
                if values[0] < values[1] {
                    values[1]
                } else {
                    next_f64_up(values[0])
                },
            ));
        }
    }
    let (lo, hi) = crate::builtins::plotting::op_common::limits::limits_from_value(value, builtin)?;
    if lo < hi {
        return Ok((lo, hi));
    }
    Ok((lo, next_f64_up(lo)))
}

fn next_f64_up(value: f64) -> f64 {
    if value == 0.0 {
        f64::from_bits(1)
    } else if value > 0.0 {
        f64::from_bits(value.to_bits() + 1)
    } else {
        f64::from_bits(value.to_bits() - 1)
    }
}

pub(crate) fn renderer_color_limits_for_value(
    color_data: &Tensor,
    value: &Value,
    builtin: &'static str,
) -> crate::BuiltinResult<(f64, f64)> {
    let limits =
        Tensor::try_from(value).map_err(|error| heatmap_invalid(format!("{builtin}: {error}")))?;
    if let Some(exact) = exact_integer_renderer_limits(color_data, &limits) {
        return Ok(exact);
    }
    let public = crate::builtins::plotting::op_common::limits::limits_from_value(value, builtin)?;
    let Some((source_lo, source_hi)) = integer_public_color_limits(color_data) else {
        return Ok(public);
    };
    let span = source_hi - source_lo;
    if !span.is_finite() || span <= 0.0 {
        return Ok((0.0, 1.0));
    }
    Ok(((public.0 - source_lo) / span, (public.1 - source_lo) / span))
}

fn integer_limits_are_ordered(tensor: &Tensor) -> bool {
    if tensor.len() != 2 {
        return false;
    }
    match tensor.integer_storage() {
        Some(IntegerStorage::I8(values)) => values[0] < values[1],
        Some(IntegerStorage::I16(values)) => values[0] < values[1],
        Some(IntegerStorage::I32(values)) => values[0] < values[1],
        Some(IntegerStorage::I64(values)) => values[0] < values[1],
        Some(IntegerStorage::U8(values)) => values[0] < values[1],
        Some(IntegerStorage::U16(values)) => values[0] < values[1],
        Some(IntegerStorage::U32(values)) => values[0] < values[1],
        Some(IntegerStorage::U64(values)) => values[0] < values[1],
        None => false,
    }
}

fn exact_integer_renderer_limits(color_data: &Tensor, limits: &Tensor) -> Option<(f64, f64)> {
    let source = color_data.integer_storage()?;
    let limit_storage = limits.integer_storage()?;
    macro_rules! signed_limits {
        ($source:expr, $limits:expr) => {{
            let minimum = $source.iter().copied().min()? as i128;
            let maximum = $source.iter().copied().max()? as i128;
            let lo = *$limits.first()? as i128;
            let hi = *$limits.get(1)? as i128;
            let span = maximum.checked_sub(minimum)?;
            if span == 0 {
                Some((0.0, 1.0))
            } else {
                Some((
                    (lo - minimum) as f64 / span as f64,
                    (hi - minimum) as f64 / span as f64,
                ))
            }
        }};
    }
    macro_rules! unsigned_limits {
        ($source:expr, $limits:expr) => {{
            let minimum = $source.iter().copied().min()? as u128;
            let maximum = $source.iter().copied().max()? as u128;
            let lo = *$limits.first()? as u128;
            let hi = *$limits.get(1)? as u128;
            let span = maximum.checked_sub(minimum)?;
            if span == 0 {
                Some((0.0, 1.0))
            } else {
                let normalized = |value: u128| {
                    if value >= minimum {
                        (value - minimum) as f64 / span as f64
                    } else {
                        -((minimum - value) as f64 / span as f64)
                    }
                };
                Some((normalized(lo), normalized(hi)))
            }
        }};
    }
    match (source, limit_storage) {
        (IntegerStorage::I8(source), IntegerStorage::I8(limits)) => signed_limits!(source, limits),
        (IntegerStorage::I16(source), IntegerStorage::I16(limits)) => {
            signed_limits!(source, limits)
        }
        (IntegerStorage::I32(source), IntegerStorage::I32(limits)) => {
            signed_limits!(source, limits)
        }
        (IntegerStorage::I64(source), IntegerStorage::I64(limits)) => {
            signed_limits!(source, limits)
        }
        (IntegerStorage::U8(source), IntegerStorage::U8(limits)) => {
            unsigned_limits!(source, limits)
        }
        (IntegerStorage::U16(source), IntegerStorage::U16(limits)) => {
            unsigned_limits!(source, limits)
        }
        (IntegerStorage::U32(source), IntegerStorage::U32(limits)) => {
            unsigned_limits!(source, limits)
        }
        (IntegerStorage::U64(source), IntegerStorage::U64(limits)) => {
            unsigned_limits!(source, limits)
        }
        _ => None,
    }
}

/// The text printed in each cell, indexed `[column][row]` like the image surface, formatted
/// as MATLAB's default `CellLabelFormat` (`%0.4g`); integer data prints exactly.
fn heatmap_cell_labels(tensor: &Tensor) -> Vec<Vec<String>> {
    let rows = tensor.rows();
    let cols = tensor.cols();
    let text = |index: usize| -> String {
        if let Some(storage) = tensor.integer_storage() {
            return match storage {
                IntegerStorage::I8(v) => v[index].to_string(),
                IntegerStorage::I16(v) => v[index].to_string(),
                IntegerStorage::I32(v) => v[index].to_string(),
                IntegerStorage::I64(v) => v[index].to_string(),
                IntegerStorage::U8(v) => v[index].to_string(),
                IntegerStorage::U16(v) => v[index].to_string(),
                IntegerStorage::U32(v) => v[index].to_string(),
                IntegerStorage::U64(v) => v[index].to_string(),
            };
        }
        tensor
            .as_f64_slice()
            .and_then(|data| data.get(index).copied())
            .map(|value| crate::builtins::strings::core::num2str::format_general(value, 4, false))
            .unwrap_or_default()
    };
    (0..cols)
        .map(|col| (0..rows).map(|row| text(row + col * rows)).collect())
        .collect()
}

/// The matrix with its rows in reverse order (column-major data).
fn flip_rows(tensor: &Tensor) -> Tensor {
    let (rows, cols) = (tensor.rows(), tensor.cols());
    let Some(data) = tensor.as_f64_slice() else {
        return tensor.clone();
    };
    let mut flipped = Vec::with_capacity(data.len());
    for col in 0..cols {
        for row in (0..rows).rev() {
            flipped.push(data[row + col * rows]);
        }
    }
    Tensor::new(flipped, tensor.shape().to_vec()).expect("flipped heatmap shape")
}

fn normalize_integer_color_data(tensor: &Tensor) -> Tensor {
    let Some(storage) = tensor.integer_storage() else {
        return tensor.clone();
    };
    let normalized = match storage {
        IntegerStorage::I8(values) => normalize_signed(values.iter().map(|&v| i128::from(v))),
        IntegerStorage::I16(values) => normalize_signed(values.iter().map(|&v| i128::from(v))),
        IntegerStorage::I32(values) => normalize_signed(values.iter().map(|&v| i128::from(v))),
        IntegerStorage::I64(values) => normalize_signed(values.iter().map(|&v| i128::from(v))),
        IntegerStorage::U8(values) => normalize_unsigned(values.iter().map(|&v| u128::from(v))),
        IntegerStorage::U16(values) => normalize_unsigned(values.iter().map(|&v| u128::from(v))),
        IntegerStorage::U32(values) => normalize_unsigned(values.iter().map(|&v| u128::from(v))),
        IntegerStorage::U64(values) => normalize_unsigned(values.iter().map(|&v| u128::from(v))),
    };
    Tensor::new(normalized, tensor.shape().to_vec()).expect("normalized heatmap shape")
}

fn normalize_signed(values: impl Iterator<Item = i128> + Clone) -> Vec<f64> {
    let Some(minimum) = values.clone().min() else {
        return Vec::new();
    };
    let maximum = values.clone().max().expect("nonempty integer color data");
    if minimum == maximum {
        return values.map(|_| 0.5).collect();
    }
    let span = (maximum - minimum) as f64;
    values
        .map(|value| (value - minimum) as f64 / span)
        .collect()
}

fn normalize_unsigned(values: impl Iterator<Item = u128> + Clone) -> Vec<f64> {
    let Some(minimum) = values.clone().min() else {
        return Vec::new();
    };
    let maximum = values.clone().max().expect("nonempty integer color data");
    if minimum == maximum {
        return values.map(|_| 0.5).collect();
    }
    let span = (maximum - minimum) as f64;
    values
        .map(|value| (value - minimum) as f64 / span)
        .collect()
}

fn labels_from_value(
    value: &Value,
    expected_len: usize,
    axis_name: &str,
) -> crate::BuiltinResult<Vec<String>> {
    let labels = crate::builtins::plotting::properties::label_strings_from_value(
        value,
        BUILTIN_NAME,
        axis_name,
    )
    .map_err(map_heatmap_invalid)?;
    if labels.len() != expected_len {
        return Err(heatmap_invalid(format!(
            "{axis_name} must have {expected_len} labels"
        )));
    }
    Ok(labels)
}

fn default_labels(len: usize) -> Vec<String> {
    (1..=len).map(|idx| idx.to_string()).collect()
}

fn default_axis(len: usize) -> Vec<f64> {
    (1..=len).map(|idx| idx as f64).collect()
}

#[cfg(test)]
fn transpose_for_surface(tensor: &Tensor) -> Tensor {
    let (rows, cols) = surface_matrix_dimensions(tensor);
    let mut indices = vec![0; tensor_utils::tensor_element_len(tensor)];
    for row in 0..rows {
        for col in 0..cols {
            let src = row + rows * col;
            let dst = col + cols * row;
            indices[dst] = src;
        }
    }
    let storage = tensor
        .clone()
        .into_numeric_storage()
        .and_then(|storage| storage.reorder(&indices))
        .expect("heatmap transpose permutation");
    Tensor::from_numeric_storage(storage, vec![cols, rows]).expect("heatmap transpose shape")
}
#[cfg(test)]
#[path = "heatmap_tests.rs"]
mod tests;
