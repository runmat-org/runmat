//! MATLAB-compatible `triplot` builtin.
use runmat_builtins::BuiltinErrorDescriptor;
pub use runmat_builtins::{
    TRIPLOT_ERROR_INTERNAL, TRIPLOT_ERROR_INVALID_ARGUMENT, TRIPLOT_GPU_INPUT_EXTENSION,
    TRIPLOT_INTEGER_CONNECTIVITY_EXTENSION, TRIPLOT_INTEGER_COORDINATE_EXTENSION,
};

use runmat_macros::runtime_builtin;
use runmat_value::NumericScalar;
use runmat_value::{ObjectInstance, StructValue, Tensor, Value};

use crate::builtins::common::spec::{
    BroadcastSemantics, BuiltinFusionSpec, BuiltinGpuSpec, ConstantStrategy, GpuOpKind,
    ReductionNaN, ResidencyPolicy, ShapeRequirements,
};
use crate::builtins::common::tensor as tensor_utils;

use crate::{build_runtime_error, BuiltinResult, RuntimeError};

use super::op_common::line_inputs::NumericInput;
use super::op_common::{apply_axes_target, split_leading_axes_arguments, AxesTarget};
use super::plot::build_line_plot_for_builtin;
use super::properties::{resolve_plot_handle, PlotHandle};
use super::state::{
    current_axes_state, current_figure_handle, line_color_for_target_axes_series_index,
    register_line_handle, render_active_plot, PlotRenderOptions,
};
use super::style::{parse_line_style_args, value_as_bool, value_as_string, LineStyleParseOptions};

const BUILTIN_NAME: &str = "triplot";
type TriangulationArgs = (Value, Value, Value, crate::call::BuiltinArguments);

#[runmat_macros::register_gpu_spec(builtin_path = "crate::builtins::plotting::triplot")]
pub const GPU_SPEC: BuiltinGpuSpec = BuiltinGpuSpec {
    name: "triplot",
    op_kind: GpuOpKind::PlotRender,
    supported_precisions: &[],
    broadcast: BroadcastSemantics::None,
    provider_hooks: &[],
    constant_strategy: ConstantStrategy::InlineLiteral,
    residency: ResidencyPolicy::GatherImmediately,
    nan_mode: ReductionNaN::Include,
    two_pass_threshold: None,
    workgroup_size: None,
    accepts_nan_mode: false,
    notes: "triplot is a plotting sink that builds a triangle-edge line object from connectivity; inputs are gathered before line rendering.",
};

#[runmat_macros::register_fusion_spec(builtin_path = "crate::builtins::plotting::triplot")]
pub const FUSION_SPEC: BuiltinFusionSpec = BuiltinFusionSpec {
    name: "triplot",
    shape: ShapeRequirements::Any,
    constant_strategy: ConstantStrategy::InlineLiteral,
    elementwise: None,
    reduction: None,
    emits_nan: false,
    notes: "triplot performs rendering and terminates fusion graphs.",
};

#[runtime_builtin(
    name = "triplot",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::triplot"
)]
pub async fn triplot_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<f64> {
    if matches!(crate::output_count::current_output_count(), Some(n) if n > 1) {
        return Err(crate::runtime_error::semantic_error(
            "RunMat:plotting:TooManyOutputs",
            "triplot: expected at most one output",
        ));
    }
    let work = super::coordinate_admission::CoordinateWork::admit(runtime.as_ref(), "triplot")?;
    let _arguments = args.fork();
    work.finish(triplot_impl(args, &work).await)
}

async fn triplot_impl(
    args: crate::call::BuiltinArguments,
    work: &super::coordinate_admission::CoordinateWork<'_>,
) -> crate::BuiltinResult<f64> {
    let (leading_axes, args) = split_leading_axes_arguments(args, BUILTIN_NAME)?;
    let parsed = parse_triplot_args(leading_axes, args).await?;

    let color_target = parsed.axes_target.unwrap_or_else(|| {
        let axes = current_axes_state();
        (axes.handle, axes.active_index)
    });
    let style = parse_line_style_args(
        &parsed.style_tokens,
        &LineStyleParseOptions::generic(BUILTIN_NAME),
    )
    .map_err(map_triplot_invalid)?;
    let mut appearance = style.appearance;
    if !style.color_explicit {
        appearance.color =
            line_color_for_target_axes_series_index(color_target.0, color_target.1, 0);
    }
    let label = style.label.unwrap_or_default();
    let mut plot = build_line_plot_for_builtin(
        BUILTIN_NAME,
        parsed.x_edges,
        parsed.y_edges,
        &label,
        &appearance,
    )
    .map_err(map_triplot_internal)?;
    if label.is_empty() {
        plot.label = None;
    }
    if let Some(visible) = parsed.visible {
        plot.set_visible(visible);
    }

    work.check()?;
    apply_axes_target(parsed.axes_target, BUILTIN_NAME).map_err(map_triplot_invalid)?;
    let figure_handle = current_figure_handle();
    let mut plot_slot = Some(plot);
    let plot_index_out = std::rc::Rc::new(std::cell::RefCell::new(None));
    let plot_index_slot = std::rc::Rc::clone(&plot_index_out);
    let target_axes = parsed.axes_target.map(|(_, axes)| axes);
    work.check()?;
    let render_result = render_active_plot(
        BUILTIN_NAME,
        PlotRenderOptions::default(),
        move |figure, axes| {
            let axes = target_axes.unwrap_or(axes);
            let plot = plot_slot
                .take()
                .expect("triplot plot consumed exactly once");
            let plot_index = figure.add_line_plot_on_axes(plot, axes);
            *plot_index_slot.borrow_mut() = Some((axes, plot_index));
            Ok(())
        },
    );

    let Some((axes, plot_index)) = *plot_index_out.borrow() else {
        return render_result.map(|_| f64::NAN);
    };
    let handle = register_line_handle(figure_handle, axes, plot_index);
    if let Err(err) = render_result {
        if crate::builtins::plotting::state::presentation_unavailable(&err) {
            return Ok(handle);
        }
        return Err(map_triplot_internal(err));
    }
    Ok(handle)
}

struct ParsedTriplot {
    axes_target: AxesTarget,
    x_edges: Vec<f64>,
    y_edges: Vec<f64>,
    style_tokens: Vec<Value>,
    visible: Option<bool>,
}

async fn parse_triplot_args(
    leading_axes: AxesTarget,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<ParsedTriplot> {
    if args.is_empty() {
        return Err(triplot_invalid("expected TRI,X,Y or triangulation input"));
    }

    let (mut axes_target, args) = peel_parent_value(leading_axes, args)?;
    let (tri, x, y, rest) = if let Some((tri, x, y, rest)) = parse_triangulation_struct(&args)? {
        (tri, x, y, rest)
    } else {
        if args.len() < 3 {
            return Err(triplot_invalid("expected TRI, X, and Y inputs"));
        }
        (
            args[0].clone(),
            args[1].clone(),
            args[2].clone(),
            args.range(3..)?,
        )
    };
    let StyleArgs {
        tokens,
        parent_axes,
        visible,
    } = extract_triplot_style_args(rest)?;
    if let Some(parent_axes) = parent_axes {
        axes_target = Some(parent_axes);
    }

    if crate::builtins::common::validation::value_contains_native_integer_class(&tri) {
        crate::compatibility::ensure_builtin_extension_enabled(
            &TRIPLOT_INTEGER_CONNECTIVITY_EXTENSION,
            BUILTIN_NAME,
        )?;
    }
    crate::builtins::common::validation::ensure_runmat_integer_f64_boundary(
        &x,
        &TRIPLOT_INTEGER_COORDINATE_EXTENSION,
        BUILTIN_NAME,
        "x coordinates",
    )
    .await?;
    crate::builtins::common::validation::ensure_runmat_integer_f64_boundary(
        &y,
        &TRIPLOT_INTEGER_COORDINATE_EXTENSION,
        BUILTIN_NAME,
        "y coordinates",
    )
    .await?;
    if crate::builtins::common::validation::value_contains_explicit_gpu(&tri)
        || crate::builtins::common::validation::value_contains_explicit_gpu(&x)
        || crate::builtins::common::validation::value_contains_explicit_gpu(&y)
    {
        crate::compatibility::ensure_builtin_extension_enabled(
            &TRIPLOT_GPU_INPUT_EXTENSION,
            BUILTIN_NAME,
        )?;
    }

    let tri = NumericInput::from_value(tri, BUILTIN_NAME)?
        .into_tensor_async(BUILTIN_NAME)
        .await?;
    let x = NumericInput::from_value(x, BUILTIN_NAME)?
        .into_tensor_async(BUILTIN_NAME)
        .await?;
    let y = NumericInput::from_value(y, BUILTIN_NAME)?
        .into_tensor_async(BUILTIN_NAME)
        .await?;
    let (x_edges, y_edges) = build_triangle_edges(&tri, &x, &y)?;
    Ok(ParsedTriplot {
        axes_target,
        x_edges,
        y_edges,
        style_tokens: tokens,
        visible,
    })
}

fn peel_parent_value(
    leading_axes: AxesTarget,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<(AxesTarget, crate::call::BuiltinArguments)> {
    if leading_axes.is_none() {
        if let Some(first) = args.first() {
            if let Ok(PlotHandle::Axes(figure, axes)) = resolve_plot_handle(first, BUILTIN_NAME) {
                return Ok((Some((figure, axes)), args.into_range(1..)?));
            }
        }
    }
    Ok((leading_axes, args))
}

fn parse_triangulation_struct(
    args: &crate::call::BuiltinArguments,
) -> BuiltinResult<Option<TriangulationArgs>> {
    let Some(first) = args.first() else {
        return Ok(None);
    };
    if !matches!(first, Value::Struct(_) | Value::Object(_)) {
        return Ok(None);
    }
    let tri = lookup_triangulation_value(first, "ConnectivityList")
        .or_else(|| lookup_triangulation_value(first, "triangulation"))
        .or_else(|| lookup_triangulation_value(first, "tri"))
        .or_else(|| lookup_triangulation_value(first, "Triangulation"))
        .cloned()
        .ok_or_else(|| triplot_invalid("triangulation input must contain ConnectivityList"))?;
    let points = lookup_triangulation_value(first, "Points")
        .or_else(|| lookup_triangulation_value(first, "vertices"))
        .or_else(|| lookup_triangulation_value(first, "X"))
        .cloned()
        .ok_or_else(|| triplot_invalid("triangulation input must contain Points"))?;
    let points = Tensor::try_from(&points)
        .map_err(|e| triplot_invalid(format!("Points must be numeric: {e}")))?;
    let (point_rows, point_cols) = triplot_matrix_dimensions(&points);
    if point_cols < 2 || point_rows == 0 {
        return Err(triplot_invalid(
            "Points must be an N-by-2 or N-by-more coordinate matrix",
        ));
    }
    let x = column_tensor(&points, 0)?;
    let y = column_tensor(&points, 1)?;
    Ok(Some((
        tri,
        Value::Tensor(x),
        Value::Tensor(y),
        args.range(1..)?,
    )))
}

fn lookup_triangulation_value<'a>(value: &'a Value, name: &str) -> Option<&'a Value> {
    match value {
        Value::Struct(st) => lookup_field_case_insensitive(st, name),
        Value::Object(object) => lookup_object_property_case_insensitive(object, name),
        _ => None,
    }
}

fn lookup_field_case_insensitive<'a>(st: &'a StructValue, name: &str) -> Option<&'a Value> {
    st.fields
        .iter()
        .find(|(key, _)| key.eq_ignore_ascii_case(name))
        .map(|(_, value)| value)
}

fn lookup_object_property_case_insensitive<'a>(
    object: &'a ObjectInstance,
    name: &str,
) -> Option<&'a Value> {
    object
        .properties()
        .iter()
        .find(|(key, _)| key.eq_ignore_ascii_case(name))
        .map(|(_, value)| value)
}

struct StyleArgs {
    tokens: Vec<Value>,
    parent_axes: AxesTarget,
    visible: Option<bool>,
}

fn extract_triplot_style_args(args: crate::call::BuiltinArguments) -> BuiltinResult<StyleArgs> {
    let mut tokens = Vec::new();
    let mut parent_axes = None;
    let mut visible = None;
    let mut idx = 0usize;
    while idx < args.len() {
        let token = args[idx].clone();
        let Some(name) = value_as_string(&token).map_err(|source| {
            crate::builtins::plotting::plotting_error_with_source(
                "triplot",
                source.to_string(),
                source,
            )
        })?
        else {
            return Err(triplot_invalid("style arguments must be strings"));
        };
        let lower = name.trim().to_ascii_lowercase();
        if lower == "parent" {
            if idx + 1 >= args.len() {
                return Err(triplot_invalid("Parent requires an axes handle"));
            }
            let PlotHandle::Axes(figure, axes) = resolve_plot_handle(&args[idx + 1], BUILTIN_NAME)?
            else {
                return Err(triplot_invalid("Parent must be an axes handle"));
            };
            parent_axes = Some((figure, axes));
            idx += 2;
            continue;
        }
        if lower == "visible" {
            if idx + 1 >= args.len() {
                return Err(triplot_invalid("Visible requires a value"));
            }
            visible = Some(
                value_as_bool(&args[idx + 1])
                    .ok_or_else(|| triplot_invalid("Visible must be logical or on/off"))?,
            );
            idx += 2;
            continue;
        }
        tokens.push(token);
        if idx == 0 && is_line_spec_token(&name) {
            idx += 1;
            continue;
        }
        if idx + 1 >= args.len() {
            return Err(triplot_invalid("name-value arguments must come in pairs"));
        }
        tokens.push(args[idx + 1].clone());
        idx += 2;
    }
    Ok(StyleArgs {
        tokens,
        parent_axes,
        visible,
    })
}

fn is_line_spec_token(token: &str) -> bool {
    !token.trim().is_empty()
        && token
            .chars()
            .all(|ch| "-:.+*ox^v<>sdphrgbcmykw".contains(ch))
}

fn build_triangle_edges(
    tri: &Tensor,
    x: &Tensor,
    y: &Tensor,
) -> BuiltinResult<(Vec<f64>, Vec<f64>)> {
    let (tri_rows, tri_cols) = triplot_matrix_dimensions(tri);
    if tri_cols != 3 {
        return Err(triplot_invalid("TRI must be an M-by-3 connectivity matrix"));
    }
    let point_count = tensor_utils::tensor_element_len(x);
    if !is_vector_tensor(x)
        || !is_vector_tensor(y)
        || point_count != tensor_utils::tensor_element_len(y)
    {
        return Err(triplot_invalid(
            "X and Y must be coordinate vectors with the same length",
        ));
    }
    if tri_rows == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    if point_count == 0 {
        return Err(triplot_invalid("X and Y must contain at least one point"));
    }

    let x_values = tensor_utils::tensor_values_f64(x);
    let y_values = tensor_utils::tensor_values_f64(y);
    let edge_count = tri_rows
        .checked_mul(5)
        .ok_or_else(|| triplot_invalid("triangle edge count overflows"))?;
    let mut x_edges = Vec::new();
    let mut y_edges = Vec::new();
    x_edges.try_reserve_exact(edge_count).map_err(|cause| {
        crate::runtime_error::semantic_error_with_source(
            "RunMat:triplot:InvalidArgument",
            "triangle edge storage unavailable",
            cause,
        )
    })?;
    y_edges.try_reserve_exact(edge_count).map_err(|cause| {
        crate::runtime_error::semantic_error_with_source(
            "RunMat:triplot:InvalidArgument",
            "triangle edge storage unavailable",
            cause,
        )
    })?;
    for row in 0..tri_rows {
        let a = vertex_index_at(tri, row, point_count)?;
        let b = vertex_index_at(tri, row + tri_rows, point_count)?;
        let c = vertex_index_at(tri, row + 2 * tri_rows, point_count)?;
        for idx in [a, b, c, a] {
            x_edges.push(x_values[idx]);
            y_edges.push(y_values[idx]);
        }
        x_edges.push(f64::NAN);
        y_edges.push(f64::NAN);
    }
    Ok((x_edges, y_edges))
}

fn vertex_index_at(tensor: &Tensor, index: usize, point_count: usize) -> BuiltinResult<usize> {
    let value = tensor
        .numeric_value_at(index)
        .ok_or_else(|| triplot_invalid("TRI index is out of range"))?;
    if let Some(integer) = value.into_int_value() {
        let one_based = integer.try_to_usize().ok_or_else(|| {
            triplot_invalid("TRI indices must be positive integers in the runtime index range")
        })?;
        if one_based == 0 || one_based > point_count {
            return Err(triplot_invalid("TRI references a vertex outside X/Y"));
        }
        return Ok(one_based - 1);
    }
    match value {
        NumericScalar::F64(value) => vertex_index(value, point_count),
        NumericScalar::F32(value) => vertex_index(f64::from(value), point_count),
        _ => unreachable!("integer scalar handled above"),
    }
}

fn vertex_index(value: f64, point_count: usize) -> BuiltinResult<usize> {
    if !value.is_finite() || value < 1.0 || value.fract() != 0.0 {
        return Err(triplot_invalid(
            "TRI indices must be positive finite integers",
        ));
    }
    let idx = value as usize;
    if idx == 0 || idx > point_count {
        return Err(triplot_invalid("TRI references a vertex outside X/Y"));
    }
    Ok(idx - 1)
}

fn column_tensor(tensor: &Tensor, col: usize) -> BuiltinResult<Tensor> {
    let (rows, _) = triplot_matrix_dimensions(tensor);
    let indices = (0..rows).map(|row| row + col * rows).collect::<Vec<_>>();
    super::op_common::line_inputs::select_native(tensor, &indices, vec![rows, 1], BUILTIN_NAME)
}

fn triplot_matrix_dimensions(tensor: &Tensor) -> (usize, usize) {
    match tensor.shape() {
        [] => (0, 0),
        [columns] => (1, *columns),
        [rows, columns, ..] => (*rows, *columns),
    }
}

fn is_vector_tensor(tensor: &Tensor) -> bool {
    let (rows, cols) = triplot_matrix_dimensions(tensor);
    rows == 1 || cols == 1
}

fn triplot_invalid(detail: impl AsRef<str>) -> RuntimeError {
    triplot_error_with_detail(&TRIPLOT_ERROR_INVALID_ARGUMENT, detail)
}

fn triplot_error_with_detail(
    error: &'static BuiltinErrorDescriptor,
    detail: impl AsRef<str>,
) -> RuntimeError {
    let raw = detail.as_ref().trim();
    let normalized = raw.strip_prefix("triplot:").map(str::trim).unwrap_or(raw);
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

fn map_triplot_invalid(err: RuntimeError) -> RuntimeError {
    if err.identifier().is_some() {
        return err;
    }
    let mapped = triplot_error_with_detail(&TRIPLOT_ERROR_INVALID_ARGUMENT, err.message.clone());
    let mut builder = crate::build_runtime_error(mapped.message)
        .with_builtin(BUILTIN_NAME)
        .with_source(err);
    if let Some(identifier) = mapped.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

fn map_triplot_internal(err: RuntimeError) -> RuntimeError {
    if err.identifier().is_some() {
        return err;
    }
    let mapped = triplot_error_with_detail(&TRIPLOT_ERROR_INTERNAL, err.message.clone());
    let mut builder = crate::build_runtime_error(mapped.message)
        .with_builtin(BUILTIN_NAME)
        .with_source(err);
    if let Some(identifier) = mapped.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

#[cfg(test)]
#[path = "triplot_tests.rs"]
mod tests;
