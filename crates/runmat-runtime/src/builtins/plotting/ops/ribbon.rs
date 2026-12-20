//! MATLAB-compatible `ribbon` builtin.
use runmat_builtins::BuiltinErrorDescriptor;
use runmat_builtins::{RIBBON_ERROR_INTERNAL, RIBBON_ERROR_INVALID_ARGUMENT};

use runmat_macros::runtime_builtin;
use runmat_plot::plots::NumericPlotData;
use runmat_plot::plots::{ColorMap, ShadingMode, SurfacePlot};
use runmat_value::NumericStorage;
use runmat_value::{Tensor, Value};

use crate::builtins::common::spec::{
    BroadcastSemantics, BuiltinFusionSpec, BuiltinGpuSpec, ConstantStrategy, GpuOpKind,
    ReductionNaN, ResidencyPolicy, ShapeRequirements,
};
use crate::builtins::common::tensor as tensor_utils;

use crate::{build_runtime_error, BuiltinResult, RuntimeError};

use super::op_common::{apply_axes_target, split_leading_axes_arguments};
use super::state::{render_active_plot, PlotRenderOptions};
use super::style::{parse_surface_style_args, SurfaceStyle, SurfaceStyleDefaults};

const BUILTIN_NAME: &str = "ribbon";
const DEFAULT_RIBBON_WIDTH: f64 = 0.75;

#[runmat_macros::register_gpu_spec(builtin_path = "crate::builtins::plotting::ribbon")]
pub const GPU_SPEC: BuiltinGpuSpec = BuiltinGpuSpec {
    name: "ribbon",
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
    notes: "ribbon lowers input columns to surface strips and currently gathers any gpuArray input before constructing the ribbon coordinate grids.",
};

#[runmat_macros::register_fusion_spec(builtin_path = "crate::builtins::plotting::ribbon")]
pub const FUSION_SPEC: BuiltinFusionSpec = BuiltinFusionSpec {
    name: "ribbon",
    shape: ShapeRequirements::Any,
    constant_strategy: ConstantStrategy::InlineLiteral,
    elementwise: None,
    reduction: None,
    emits_nan: false,
    notes: "ribbon performs rendering and terminates fusion graphs.",
};

#[runtime_builtin(
    name = "ribbon",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::ribbon"
)]
pub fn ribbon_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    if matches!(crate::output_count::current_output_count(), Some(n) if n > 1) {
        return Err(crate::runtime_error::semantic_error(
            "RunMat:plotting:TooManyOutputs",
            "ribbon: too many output arguments",
        ));
    }
    let work = super::coordinate_admission::CoordinateWork::admit(runtime.as_ref(), "ribbon")?;
    let _arguments = args.fork();
    work.finish(ribbon_impl(args, &work))
}
fn ribbon_impl(
    args: crate::call::BuiltinArguments,
    work: &super::coordinate_admission::CoordinateWork<'_>,
) -> crate::BuiltinResult<Value> {
    let (axes_target, args) =
        split_leading_axes_arguments(args, BUILTIN_NAME).map_err(map_invalid_argument)?;
    work.check()?;
    apply_axes_target(axes_target, BUILTIN_NAME).map_err(map_invalid_argument)?;

    let parsed = parse_ribbon_args(args)?;
    let mut surfaces = Vec::with_capacity(parsed.y.cols);
    for col in 0..parsed.y.cols {
        let mut surface = build_ribbon_surface(&parsed.x, &parsed.y, col, parsed.width)?;
        parsed.style.apply_to_plot(&mut surface);
        surfaces.push(surface);
    }

    render_ribbons(work, surfaces).map_err(map_internal)
}

struct RibbonData {
    rows: usize,
    cols: usize,
    storage: NumericStorage,
}

struct ParsedRibbon {
    x: NumericStorage,
    y: RibbonData,
    width: f64,
    style: SurfaceStyle,
}

fn parse_ribbon_args(args: crate::call::BuiltinArguments) -> BuiltinResult<ParsedRibbon> {
    if args.is_empty() {
        return Err(invalid_argument("expected Y data"));
    }
    let property_start = find_property_start(args.view());
    let positional = args.view().range(..property_start)?;
    let rest = args.view().range(property_start..)?;
    if positional.is_empty() || positional.len() > 3 {
        return Err(invalid_argument(
            "expected ribbon(Y), ribbon(Y,width), ribbon(X,Y), or ribbon(X,Y,width)",
        ));
    }

    let (x_value, y_value, width_value) = match positional.len() {
        1 => (None, &positional[0], None),
        2 if scalar_f64(&positional[1]).is_some() => (None, &positional[0], Some(&positional[1])),
        2 => (Some(&positional[0]), &positional[1], None),
        3 => (Some(&positional[0]), &positional[1], Some(&positional[2])),
        _ => unreachable!(),
    };

    let y = ribbon_data_from_value(y_value)?;
    let x = if let Some(x_value) = x_value {
        let x = numeric_vector(x_value, "X")?;
        if x.len() != y.rows {
            return Err(invalid_argument(format!(
                "X length ({}) must match the number of Y rows ({})",
                x.len(),
                y.rows
            )));
        }
        x
    } else {
        NumericStorage::F64((1..=y.rows).map(|idx| idx as f64).collect())
    };
    if x.materialize_f64().iter().any(|value| !value.is_finite()) {
        return Err(invalid_argument("X coordinates must be finite"));
    }

    let width = width_value
        .map(|value| {
            scalar_f64(value).ok_or_else(|| invalid_argument("width must be a numeric scalar"))
        })
        .transpose()?
        .unwrap_or(DEFAULT_RIBBON_WIDTH);
    if !width.is_finite() || width <= 0.0 {
        return Err(invalid_argument("width must be a positive finite scalar"));
    }

    let style = parse_surface_style_args(
        BUILTIN_NAME,
        rest,
        SurfaceStyleDefaults::new(
            ColorMap::Parula,
            ShadingMode::Smooth,
            false,
            1.0,
            false,
            true,
        ),
    )
    .map_err(map_invalid_argument)?;

    Ok(ParsedRibbon { x, y, width, style })
}

fn ribbon_matrix_dimensions(tensor: &Tensor) -> (usize, usize) {
    match tensor.shape() {
        [] => (0, 0),
        [columns] => (1, *columns),
        [rows, columns, ..] => (*rows, *columns),
    }
}

fn ribbon_data_from_value(value: &Value) -> BuiltinResult<RibbonData> {
    let tensor = Tensor::try_from(value)
        .map_err(|err| invalid_argument(format!("Y must be numeric: {err}")))?;
    if tensor_utils::tensor_element_len(&tensor) == 0 {
        return Err(invalid_argument("Y must be non-empty"));
    }
    if tensor.shape().len() > 2 {
        return Err(invalid_argument("Y must be a vector or 2-D matrix"));
    }
    let (rows, cols) = ribbon_matrix_dimensions(&tensor);
    if tensor.shape().len() == 1 || rows == 1 || cols == 1 {
        let storage = tensor.into_numeric_storage().map_err(invalid_argument)?;
        return Ok(RibbonData {
            rows: storage.len(),
            cols: 1,
            storage,
        });
    }
    let storage = tensor.into_numeric_storage().map_err(invalid_argument)?;
    Ok(RibbonData {
        rows,
        cols,
        storage,
    })
}

fn numeric_vector(value: &Value, name: &str) -> BuiltinResult<NumericStorage> {
    let tensor =
        Tensor::try_from(value).map_err(|err| invalid_argument(format!("{name}: {err}")))?;
    let (rows, cols) = ribbon_matrix_dimensions(&tensor);
    if tensor.shape().len() > 2 || (rows > 1 && cols > 1) {
        return Err(invalid_argument(format!("{name} must be a vector")));
    }
    tensor.into_numeric_storage().map_err(invalid_argument)
}

fn scalar_f64(value: &Value) -> Option<f64> {
    match value {
        Value::Num(value) => Some(*value),
        Value::Int(value) => Some(value.to_f64()),
        Value::Bool(value) => Some(if *value { 1.0 } else { 0.0 }),
        Value::Tensor(tensor) if tensor_utils::is_scalar_tensor(tensor) => {
            Some(tensor_utils::tensor_value_f64(tensor, 0))
        }
        _ => None,
    }
}

fn find_property_start(args: crate::call::FunctionArgumentView<'_>) -> usize {
    args.iter()
        .position(|value| matches!(value, Value::String(_) | Value::CharArray(_)))
        .unwrap_or(args.len())
}

fn build_ribbon_surface(
    x: &NumericStorage,
    y: &RibbonData,
    col: usize,
    width: f64,
) -> BuiltinResult<SurfacePlot> {
    let center = col as f64 + 1.0;
    let lower = center - width / 2.0;
    let upper = center + width / 2.0;
    let x_values = x.materialize_f64();
    let column_indices = (0..y.rows)
        .map(|row| row + col * y.rows)
        .collect::<Vec<_>>();
    let heights = y
        .storage
        .gather(&column_indices)
        .map_err(invalid_argument)?
        .materialize_f64();
    let x_grid = vec![x_values.clone(), x_values];
    let y_grid = vec![vec![lower; y.rows], vec![upper; y.rows]];
    let z_grid = vec![heights.clone(), heights];
    let mut surface = SurfacePlot::from_coordinate_grids(x_grid, y_grid, z_grid)
        .map(|surface| {
            surface
                .with_colormap(ColorMap::Parula)
                .with_shading(ShadingMode::Smooth)
        })
        .map_err(|err| invalid_argument(format!("failed to build ribbon surface: {err}")))?;
    let x_indices = (0..y.rows).chain(0..y.rows).collect::<Vec<_>>();
    let z_indices = (0..y.rows)
        .map(|row| row + col * y.rows)
        .chain((0..y.rows).map(|row| row + col * y.rows))
        .collect::<Vec<_>>();
    let source_x = NumericPlotData::new(
        x.gather(&x_indices).map_err(invalid_argument)?,
        vec![y.rows, 2],
    )
    .map_err(invalid_argument)?;
    let source_z = NumericPlotData::new(
        y.storage.gather(&z_indices).map_err(invalid_argument)?,
        vec![y.rows, 2],
    )
    .map_err(invalid_argument)?;
    super::mesh::retain_surface_source_data(&mut surface, Some(source_x), None, Some(source_z));
    Ok(surface)
}

fn render_ribbons(
    work: &super::coordinate_admission::CoordinateWork<'_>,
    surfaces: Vec<SurfacePlot>,
) -> BuiltinResult<Value> {
    let mut surfaces = Some(surfaces);
    let plot_indices_out = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
    let plot_indices_slot = std::rc::Rc::clone(&plot_indices_out);
    let figure_handle = crate::builtins::plotting::current_figure_handle();
    work.check()?;
    let render_result = render_active_plot(
        BUILTIN_NAME,
        PlotRenderOptions {
            axis_equal: Some(false),
            ..Default::default()
        },
        move |figure, axes| {
            let surfaces = surfaces.take().expect("ribbon surfaces consumed once");
            let mut plot_indices = Vec::with_capacity(surfaces.len());
            for surface in surfaces {
                let plot_index = figure.add_surface_plot_on_axes(surface, axes);
                plot_indices.push((axes, plot_index));
            }
            figure.set_axes_view(axes, -37.5, 30.0);
            figure.set_axes_zlabel(axes, "Y");
            *plot_indices_slot.borrow_mut() = plot_indices;
            Ok(())
        },
    );

    let plot_indices = plot_indices_out.borrow().clone();
    if plot_indices.is_empty() {
        return render_result.map(|_| Value::Num(f64::NAN));
    }
    if let Err(err) = render_result {
        if !crate::builtins::plotting::state::presentation_unavailable(&err) {
            return Err(err);
        }
    }
    let handles = plot_indices
        .into_iter()
        .map(|(axes, plot_index)| {
            crate::builtins::plotting::state::register_surface_handle(
                figure_handle,
                axes,
                plot_index,
            )
        })
        .collect::<Vec<_>>();
    Ok(handles_value(handles))
}

fn handles_value(handles: Vec<f64>) -> Value {
    if handles.len() == 1 {
        Value::Num(handles[0])
    } else {
        let len = handles.len();
        Value::Tensor(Tensor::new_2d(handles, 1, len).expect("valid handle vector"))
    }
}

fn error_with_detail(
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

fn map_invalid_argument(err: RuntimeError) -> RuntimeError {
    if err.identifier().is_some() {
        return err;
    }
    let mapped = error_with_detail(&RIBBON_ERROR_INVALID_ARGUMENT, err.message.clone());
    let mut builder = crate::build_runtime_error(mapped.message)
        .with_builtin(BUILTIN_NAME)
        .with_source(err);
    if let Some(identifier) = mapped.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

fn map_internal(err: RuntimeError) -> RuntimeError {
    if err.identifier().is_some() {
        return err;
    }
    let mapped = error_with_detail(&RIBBON_ERROR_INTERNAL, err.message.clone());
    let mut builder = crate::build_runtime_error(mapped.message)
        .with_builtin(BUILTIN_NAME)
        .with_source(err);
    if let Some(identifier) = mapped.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

fn invalid_argument(detail: impl AsRef<str>) -> RuntimeError {
    error_with_detail(&RIBBON_ERROR_INVALID_ARGUMENT, detail)
}

#[cfg(test)]
#[path = "ribbon_tests.rs"]
mod tests;
