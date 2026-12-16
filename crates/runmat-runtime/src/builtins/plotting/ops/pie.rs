use runmat_builtins::BuiltinErrorDescriptor;
use runmat_builtins::{PIE_ERROR_INVALID_ARGUMENT, PIE_INTEGER_VALUES_EXTENSION};
use runmat_macros::runtime_builtin;
use runmat_plot::plots::PieChart;
use runmat_value::{Tensor, Value};

use crate::builtins::common::spec::{
    BroadcastSemantics, BuiltinFusionSpec, BuiltinGpuSpec, ConstantStrategy, GpuOpKind,
    ReductionNaN, ResidencyPolicy, ShapeRequirements,
};
use crate::builtins::common::tensor as tensor_utils;

use crate::{build_runtime_error, RuntimeError};

use super::common::gather_tensor_from_gpu_async;
use super::op_common::value_as_text_string;
use super::state::{render_active_plot, PlotRenderOptions};

const BUILTIN_NAME: &str = "pie";

fn pie_error_with_detail(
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

fn pie_invalid(detail: impl AsRef<str>) -> RuntimeError {
    pie_error_with_detail(&PIE_ERROR_INVALID_ARGUMENT, detail)
}

fn map_pie_invalid(err: RuntimeError) -> RuntimeError {
    if err.identifier().is_some() {
        return err;
    }
    let mapped = pie_error_with_detail(&PIE_ERROR_INVALID_ARGUMENT, err.message.clone());
    let mut builder = crate::build_runtime_error(mapped.message)
        .with_builtin(BUILTIN_NAME)
        .with_source(err);
    if let Some(identifier) = mapped.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

#[runmat_macros::register_gpu_spec(builtin_path = "crate::builtins::plotting::pie")]
pub const GPU_SPEC: BuiltinGpuSpec = BuiltinGpuSpec {
    name: "pie",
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
    notes: "pie is a plotting sink; GPU inputs may remain on device until host fallback is needed for pie geometry generation.",
};

#[runmat_macros::register_fusion_spec(builtin_path = "crate::builtins::plotting::pie")]
pub const FUSION_SPEC: BuiltinFusionSpec = BuiltinFusionSpec {
    name: "pie",
    shape: ShapeRequirements::Any,
    constant_strategy: ConstantStrategy::InlineLiteral,
    elementwise: None,
    reduction: None,
    emits_nan: false,
    notes: "pie terminates fusion graphs and performs rendering.",
};

#[runtime_builtin(
    name = "pie",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::pie"
)]
pub async fn pie_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<f64> {
    if matches!(crate::output_count::current_output_count(), Some(n) if n > 1) {
        return Err(crate::runtime_error::semantic_error(
            "RunMat:plotting:TooManyOutputs",
            "pie: too many output arguments",
        ));
    }
    let work = super::coordinate_admission::CoordinateWork::admit(runtime.as_ref(), "pie")?;
    let _arguments = args.fork();
    work.finish(pie_impl(args, &work).await)
}
async fn pie_impl(
    args: crate::call::BuiltinArguments,
    work: &super::coordinate_admission::CoordinateWork<'_>,
) -> crate::BuiltinResult<f64> {
    let (target_axes, args) = parse_axes_target(args).map_err(map_pie_invalid)?;
    super::op_common::apply_axes_target(target_axes, BUILTIN_NAME)?;
    if let Some(values) = args.first() {
        crate::builtins::common::validation::reject_typed_complex_integer(values, BUILTIN_NAME)?;
        crate::builtins::common::validation::ensure_runmat_integer_f64_boundary(
            values,
            &PIE_INTEGER_VALUES_EXTENSION,
            BUILTIN_NAME,
            "slice",
        )
        .await?;
    }
    let (values, explode, labels) = parse_pie_args(args).await.map_err(map_pie_invalid)?;
    let mut chart = PieChart::new(values, None).map_err(|e| pie_invalid(&e))?;
    if let Some(explode) = explode {
        chart = chart.with_explode(explode);
    }
    if let Some(labels) = labels {
        match labels {
            PieLabelsArg::Explicit(labels) => {
                chart = chart.with_slice_labels(labels);
            }
            PieLabelsArg::Format(fmt) => {
                chart = chart.with_label_format(fmt);
            }
        }
    }
    let mut chart = Some(chart);
    let plot_index_out = std::rc::Rc::new(std::cell::RefCell::new(None));
    let plot_index_slot = std::rc::Rc::clone(&plot_index_out);
    let figure_handle = crate::builtins::plotting::current_figure_handle();
    work.check()?;
    let render_result = render_active_plot(
        BUILTIN_NAME,
        PlotRenderOptions {
            axis_equal: Some(true),
            grid: Some(false),
            ..Default::default()
        },
        move |figure, axes| {
            let plot_index =
                figure.add_pie_chart_on_axes(chart.take().expect("pie consumed once"), axes);
            // MATLAB's pie hides its axes (as `axis off`).
            let mut style = figure
                .axes_metadata(axes)
                .map(|meta| meta.axes_style.clone())
                .unwrap_or_default();
            style.visible = false;
            figure.set_axes_style(axes, style);
            *plot_index_slot.borrow_mut() = Some((axes, plot_index));
            Ok(())
        },
    );
    let Some((axes, plot_index)) = *plot_index_out.borrow() else {
        return render_result.map(|_| f64::NAN);
    };
    let handle =
        crate::builtins::plotting::state::register_pie_handle(figure_handle, axes, plot_index);
    if let Err(err) = render_result {
        if crate::builtins::plotting::state::presentation_unavailable(&err) {
            return Ok(handle);
        }
        return Err(map_pie_invalid(err));
    }
    Ok(handle)
}

enum PieLabelsArg {
    Explicit(Vec<String>),
    Format(String),
}

async fn parse_pie_args(
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<(Vec<f64>, Option<Vec<bool>>, Option<PieLabelsArg>)> {
    if args.is_empty() {
        return Err(pie_invalid("expected values input"));
    }
    let values = tensor_from_value(args[0].clone()).await?;
    let values = tensor_utils::tensor_into_values_f64(values);
    if values.iter().any(|v| !v.is_finite() || *v < 0.0) {
        return Err(pie_invalid("values must be finite and nonnegative"));
    }
    let mut explode: Option<Vec<bool>> = None;
    let mut labels: Option<PieLabelsArg> = None;
    for arg in args.into_iter().skip(1) {
        if explode.is_none()
            && matches!(
                arg,
                Value::Num(_)
                    | Value::Int(_)
                    | Value::Bool(_)
                    | Value::Tensor(_)
                    | Value::LogicalArray(_)
                    | Value::GpuTensor(_)
            )
        {
            let t = tensor_from_value(arg.clone()).await?;
            let explode_values = tensor_utils::tensor_values_f64(&t);
            if explode_values.len() == values.len() && explode_values.iter().all(|v| v.is_finite())
            {
                explode = Some(explode_values.into_iter().map(|v| v != 0.0).collect());
                continue;
            }
        }
        labels = Some(parse_labels(arg, values.len())?);
    }
    if let Some(explode) = explode.as_ref() {
        if explode.len() != values.len() {
            return Err(pie_invalid("explode vector must match values length"));
        }
    }
    if let Some(PieLabelsArg::Explicit(labels)) = labels.as_ref() {
        if labels.len() != values.len() {
            return Err(pie_invalid("labels must match values length"));
        }
    }
    Ok((values, explode, labels))
}

fn parse_axes_target(
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<(super::op_common::AxesTarget, crate::call::BuiltinArguments)> {
    super::op_common::split_leading_axes_arguments(args, BUILTIN_NAME)
}

async fn tensor_from_value(value: Value) -> crate::BuiltinResult<Tensor> {
    match value {
        Value::GpuTensor(handle) => gather_tensor_from_gpu_async(handle, BUILTIN_NAME).await,
        other => Tensor::try_from(&other).map_err(|e| pie_invalid(&e)),
    }
}

fn parse_labels(value: Value, value_len: usize) -> crate::BuiltinResult<PieLabelsArg> {
    match value {
        Value::StringArray(arr) => Ok(PieLabelsArg::Explicit(
            arr.data()
                .iter()
                .map(|text| {
                    text.as_str().map(str::to_owned).ok_or_else(|| {
                        pie_error_with_detail(
                            &PIE_ERROR_INVALID_ARGUMENT,
                            "pie: labels must be text",
                        )
                    })
                })
                .collect::<crate::BuiltinResult<Vec<_>>>()?,
        )),
        Value::Cell(cell) => {
            let mut labels = Vec::new();
            for row in 0..cell.rows {
                for col in 0..cell.cols {
                    let v = cell.get(row, col).map_err(|e| pie_invalid(&e))?;
                    labels.push(
                        value_as_text_string(&v)
                            .map_err(|source| {
                                crate::builtins::plotting::plotting_error_with_source(
                                    "pie",
                                    source.to_string(),
                                    source,
                                )
                            })?
                            .ok_or_else(|| pie_invalid("labels must be strings"))?,
                    );
                }
            }
            Ok(PieLabelsArg::Explicit(labels))
        }
        other => {
            let text = value_as_text_string(&other)
                .map_err(|source| {
                    crate::builtins::plotting::plotting_error_with_source(
                        "pie",
                        source.to_string(),
                        source,
                    )
                })?
                .ok_or_else(|| pie_invalid("labels must be strings"))?;
            if value_len > 1 && text.contains('%') {
                Ok(PieLabelsArg::Format(text))
            } else {
                Ok(PieLabelsArg::Explicit(vec![text]))
            }
        }
    }
}

#[cfg(test)]
#[path = "pie_tests.rs"]
mod tests;
