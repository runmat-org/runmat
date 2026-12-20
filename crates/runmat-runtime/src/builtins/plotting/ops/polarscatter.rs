//! MATLAB-compatible `polarscatter` builtin.
use runmat_builtins::BuiltinErrorDescriptor;
use runmat_builtins::{POLARSCATTER_ERROR_INTERNAL, POLARSCATTER_ERROR_INVALID_ARGUMENT};

use runmat_macros::runtime_builtin;
use runmat_plot::plots::AxesKind;
use runmat_value::Value;

use crate::builtins::common::spec::{
    BroadcastSemantics, BuiltinFusionSpec, BuiltinGpuSpec, ConstantStrategy, GpuOpKind,
    ReductionNaN, ResidencyPolicy, ShapeRequirements,
};
use crate::builtins::common::tensor as tensor_utils;
use crate::{build_runtime_error, BuiltinResult, RuntimeError};

use super::line::handles_value;
use super::op_common::polar::{
    evaluate_theta_rho_tensors, is_real_numeric_value, polar_to_cartesian, real_tensor_from_value,
    tensor_cols, tensor_is_vector, tensor_rows, EvaluatedPolarData,
};
use super::op_common::{apply_axes_target, split_leading_axes_arguments};
use super::plotting_error;
use super::scatter::build_scatter_plot_from_args_async;
use super::state::{
    current_figure_handle, register_scatter_handle, render_active_plot, PlotRenderOptions,
};

const BUILTIN_NAME: &str = "polarscatter";

#[runmat_macros::register_gpu_spec(builtin_path = "crate::builtins::plotting::polarscatter")]
pub const GPU_SPEC: BuiltinGpuSpec = BuiltinGpuSpec {
    name: "polarscatter",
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
    notes: "polarscatter converts theta/rho inputs to cartesian scatter coordinates before rendering; GPU-resident real inputs are gathered for the conversion.",
};

#[runmat_macros::register_fusion_spec(builtin_path = "crate::builtins::plotting::polarscatter")]
pub const FUSION_SPEC: BuiltinFusionSpec = BuiltinFusionSpec {
    name: "polarscatter",
    shape: ShapeRequirements::Any,
    constant_strategy: ConstantStrategy::InlineLiteral,
    elementwise: None,
    reduction: None,
    emits_nan: false,
    notes: "polarscatter performs rendering and terminates fusion graphs.",
};

#[runtime_builtin(
    name = "polarscatter",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::polarscatter"
)]
pub async fn polarscatter_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    if matches!(crate::output_count::current_output_count(), Some(n) if n > 1) {
        return Err(crate::runtime_error::semantic_error(
            "RunMat:plotting:TooManyOutputs",
            "polarscatter: too many output arguments",
        ));
    }
    let work =
        super::coordinate_admission::CoordinateWork::admit(runtime.as_ref(), "polarscatter")?;
    let _arguments = args.fork();
    work.finish(polarscatter_impl(args, &work).await)
}
async fn polarscatter_impl(
    args: crate::call::BuiltinArguments,
    work: &super::coordinate_admission::CoordinateWork<'_>,
) -> crate::BuiltinResult<Value> {
    let (axes_target, args) =
        split_leading_axes_arguments(args, BUILTIN_NAME).map_err(map_invalid_argument)?;
    work.check()?;
    apply_axes_target(axes_target, BUILTIN_NAME).map_err(map_invalid_argument)?;
    let parsed = parse_polarscatter_args(args)
        .await
        .map_err(map_invalid_argument)?;
    render_polarscatter(work, parsed)
        .await
        .map_err(map_internal)
}

struct ParsedPolarScatter {
    series: Vec<EvaluatedPolarData>,
    size_arg: Option<Value>,
    color_arg: Option<Value>,
    tail_args: crate::call::BuiltinArguments,
}

async fn parse_polarscatter_args(
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<ParsedPolarScatter> {
    if args.len() < 2 {
        return Err(polarscatter_err(
            "expected theta and rho data after optional axes handle",
        ));
    }
    if !is_real_numeric_value(&args[0]) || !is_real_numeric_value(&args[1]) {
        return Err(polarscatter_err(
            "theta and rho must be real numeric scalar, vector, or matrix data",
        ));
    }

    let theta = real_tensor_from_value(args[0].clone(), BUILTIN_NAME).await?;
    let rho = real_tensor_from_value(args[1].clone(), BUILTIN_NAME).await?;
    let series = evaluate_theta_rho_tensors(theta, rho, BUILTIN_NAME)?;
    if series.is_empty() || series.iter().any(|data| data.theta.is_empty()) {
        return Err(polarscatter_err("theta and rho data cannot be empty"));
    }

    let mut rest = args.into_range(2..)?;
    let size_arg = if rest.first().is_some_and(is_real_numeric_value) {
        rest.pop_front()
    } else {
        None
    };
    let color_arg = if rest.first().is_some_and(is_real_numeric_value) {
        rest.pop_front()
    } else {
        None
    };

    Ok(ParsedPolarScatter {
        series,
        size_arg,
        color_arg,
        tail_args: rest,
    })
}

async fn render_polarscatter(
    work: &super::coordinate_admission::CoordinateWork<'_>,
    parsed: ParsedPolarScatter,
) -> BuiltinResult<Value> {
    let ParsedPolarScatter {
        series,
        size_arg,
        color_arg,
        tail_args,
    } = parsed;
    let total_series = series.len();
    let mut plots = Vec::with_capacity(total_series);
    let mut max_radius = 1.0_f64;

    for (series_idx, data) in series.iter().enumerate() {
        max_radius = max_radius.max(
            data.rho
                .iter()
                .filter(|v| v.is_finite())
                .map(|v| v.abs())
                .fold(0.0, f64::max),
        );
        let (x, y) = polar_to_cartesian(&data.theta, &data.rho, BUILTIN_NAME)?;
        let mut style_args = Vec::new();
        if let Some(size) = size_arg.as_ref() {
            style_args.push(series_style_value(
                size,
                series_idx,
                total_series,
                data.theta.len(),
                false,
            )?);
        }
        if let Some(color) = color_arg.as_ref() {
            style_args.push(series_style_value(
                color,
                series_idx,
                total_series,
                data.theta.len(),
                true,
            )?);
        }
        style_args.extend(tail_args.iter().cloned());
        let mut plot = build_scatter_plot_from_args_async(x, y, &style_args, BUILTIN_NAME)
            .await
            .map_err(map_invalid_argument)?;
        plot = plot.with_polar_data(data.theta.clone(), data.rho.clone());
        plots.push(plot);
    }

    let limit = max_radius.max(1.0);
    let figure_handle = current_figure_handle();
    let plot_indices_out = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
    let plot_indices_slot = std::rc::Rc::clone(&plot_indices_out);
    let mut plots_opt = Some(plots);
    let opts = PlotRenderOptions {
        axis_equal: Some(true),
        grid: Some(true),
        ..Default::default()
    };
    work.check()?;
    let render_result = render_active_plot(BUILTIN_NAME, opts, move |figure, axes_index| {
        figure.set_axes_kind(axes_index, AxesKind::Polar);
        figure.set_axes_axis_equal(axes_index, true);
        figure.set_axes_limits(axes_index, Some((-limit, limit)), Some((-limit, limit)));
        figure.set_axes_labels(axes_index, "", "");

        let plots = plots_opt
            .take()
            .expect("polarscatter plots consumed exactly once");
        let mut indices = plot_indices_slot.borrow_mut();
        for plot in plots {
            let plot_index = figure.add_scatter_plot_on_axes(plot, axes_index);
            indices.push((axes_index, plot_index));
        }
        Ok(())
    });

    let plot_indices = plot_indices_out.borrow();
    if plot_indices.is_empty() {
        return render_result.map(|_| Value::Num(f64::NAN));
    }
    let handles: Vec<f64> = plot_indices
        .iter()
        .map(|(axes_index, plot_index)| {
            register_scatter_handle(figure_handle, *axes_index, *plot_index)
        })
        .collect();
    if let Err(err) = render_result {
        if crate::builtins::plotting::state::presentation_unavailable(&err) {
            return Ok(handles_value(handles));
        }
        return Err(err);
    }
    Ok(handles_value(handles))
}

fn series_style_value(
    value: &Value,
    series_idx: usize,
    series_count: usize,
    point_count: usize,
    is_color_arg: bool,
) -> BuiltinResult<Value> {
    let Value::Tensor(tensor) = value else {
        return Ok(value.clone());
    };
    if tensor_utils::tensor_element_len(tensor) <= 1 || tensor_is_vector(tensor) {
        return Ok(value.clone());
    }
    let rows = tensor_rows(tensor);
    let cols = tensor_cols(tensor);
    if rows == point_count && cols == series_count {
        let start = series_idx * point_count;
        let indices: Vec<usize> = (start..start + point_count).collect();
        return super::op_common::line_inputs::select_native(
            tensor,
            &indices,
            vec![point_count, 1],
            BUILTIN_NAME,
        )
        .map(Value::Tensor);
    }
    if is_color_arg && (cols == 3 || cols == 4) && rows == point_count {
        return Ok(value.clone());
    }
    Ok(value.clone())
}

fn polarscatter_error_with_detail(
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
    let mapped =
        polarscatter_error_with_detail(&POLARSCATTER_ERROR_INVALID_ARGUMENT, err.message.clone());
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
    let mapped = polarscatter_error_with_detail(&POLARSCATTER_ERROR_INTERNAL, err.message.clone());
    let mut builder = crate::build_runtime_error(mapped.message)
        .with_builtin(BUILTIN_NAME)
        .with_source(err);
    if let Some(identifier) = mapped.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

fn polarscatter_err(msg: impl Into<String>) -> RuntimeError {
    plotting_error(BUILTIN_NAME, format!("polarscatter: {}", msg.into()))
}

#[cfg(test)]
#[path = "polarscatter_tests.rs"]
mod tests;
