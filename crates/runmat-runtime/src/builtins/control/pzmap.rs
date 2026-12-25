//! Pole-zero map plotting and extraction for SISO transfer-function and state-space models.

use num_complex::Complex64;
#[cfg(feature = "plot-core")]
use runmat_builtins::PZMAP_ERROR_PLOT_FAILED;
use runmat_builtins::{
    BuiltinErrorDescriptor, PZMAP_ERROR_INTERNAL, PZMAP_ERROR_INVALID_ARGUMENT,
    PZMAP_ERROR_INVALID_MODEL, PZMAP_ERROR_UNSUPPORTED_MODEL,
};
#[cfg(test)]
use runmat_builtins::{
    BuiltinIntegerInputAvailability, PZMAP_DESCRIPTOR, PZMAP_INTEGER_CAPABILITIES,
};
use runmat_macros::runtime_builtin;
#[cfg(any(feature = "plot-core", test))]
use runmat_value::Tensor;
use runmat_value::Value;

use crate::builtins::common::spec::{
    BroadcastSemantics, BuiltinFusionSpec, BuiltinGpuSpec, ConstantStrategy, GpuOpKind,
    ReductionNaN, ResidencyPolicy, ShapeRequirements,
};
use crate::builtins::control::model_polynomial::ss_object_to_tf_async;
use crate::builtins::control::tf_model::{output_complex_column, TfModel, SS_CLASS, TF_CLASS};
#[cfg(feature = "plot-core")]
use crate::builtins::plotting::style::{parse_line_style_args, LineStyleParseOptions};
#[cfg(feature = "plot-core")]
use crate::plotting_hooks::{presentation_failed, with_render_cause};
use crate::{BuiltinResult, RuntimeError};

const BUILTIN_NAME: &str = "pzmap";

#[runmat_macros::register_gpu_spec(builtin_path = "crate::builtins::control::pzmap")]
pub const GPU_SPEC: BuiltinGpuSpec = BuiltinGpuSpec {
    name: "pzmap",
    op_kind: GpuOpKind::Custom("control-pole-zero-map"),
    supported_precisions: &[],
    broadcast: BroadcastSemantics::None,
    provider_hooks: &[],
    constant_strategy: ConstantStrategy::InlineLiteral,
    residency: ResidencyPolicy::GatherImmediately,
    nan_mode: ReductionNaN::Include,
    two_pass_threshold: None,
    workgroup_size: None,
    accepts_nan_mode: false,
    notes: "pzmap computes roots from host-side transfer-function metadata and plots through host rendering.",
};

#[runmat_macros::register_fusion_spec(builtin_path = "crate::builtins::control::pzmap")]
pub const FUSION_SPEC: BuiltinFusionSpec = BuiltinFusionSpec {
    name: "pzmap",
    shape: ShapeRequirements::Any,
    constant_strategy: ConstantStrategy::InlineLiteral,
    elementwise: None,
    reduction: None,
    emits_nan: false,
    notes: "pzmap is model analysis and plotting; it terminates numeric fusion chains.",
};

#[runtime_builtin(
    name = "pzmap",
    binding_variant = "default",
    builtin_path = "crate::builtins::control::pzmap"
)]
async fn pzmap_builtin(sys: Value, rest: crate::call::BuiltinArguments) -> BuiltinResult<Value> {
    if crate::output_count::current_output_count().is_some_and(|count| count > 2) {
        return Err(pzmap_error(
            "pzmap: too many output arguments",
            &PZMAP_ERROR_INVALID_ARGUMENT,
        ));
    }
    if is_plot_form_call() {
        plot_pole_zero_map_statement(sys, rest).await?;
        return Ok(Value::output_list(Vec::new()));
    }

    if !rest.is_empty() {
        return Err(pzmap_error(
            "pzmap: output forms support exactly one system",
            &PZMAP_ERROR_INVALID_ARGUMENT,
        ));
    }

    let eval = PoleZeroMap::from_value_async(sys).await?;
    if let Some(out_count) = crate::output_count::current_output_count() {
        if out_count == 0 {
            render_pole_zero_map(&eval, None, 0).await?;
            return Ok(Value::output_list(Vec::new()));
        }
        return match out_count {
            1 => Ok(Value::output_list(vec![eval.poles_value()?])),
            2 => Ok(Value::output_list(eval.outputs()?)),
            _ => Err(pzmap_error(
                "pzmap: too many output arguments",
                &PZMAP_ERROR_INVALID_ARGUMENT,
            )),
        };
    }

    eval.poles_value()
}

fn is_plot_form_call() -> bool {
    matches!(crate::output_count::current_output_count(), Some(0))
        || (crate::output_context::requested_output_count() == Some(0)
            && crate::output_count::current_output_count().is_none())
}

#[cfg(feature = "plot-core")]
async fn plot_pole_zero_map_statement(
    first_sys: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<()> {
    let mut systems = vec![(first_sys, None)];
    for arg in rest {
        if is_plot_style_arg(&arg) {
            if let Some((_, style)) = systems.last_mut() {
                if style.is_some() {
                    return Err(pzmap_error(
                        "pzmap: only one style argument is supported per system",
                        &PZMAP_ERROR_INVALID_ARGUMENT,
                    ));
                }
                parse_line_style_args(
                    std::slice::from_ref(&arg),
                    &LineStyleParseOptions::generic(BUILTIN_NAME),
                )
                .map_err(|err| {
                    pzmap_error(err.message().to_string(), &PZMAP_ERROR_INVALID_ARGUMENT)
                })?;
                *style = Some(arg);
                continue;
            }
        }
        if is_dynamic_model_object(&arg) {
            systems.push((arg, None));
            continue;
        }
        return Err(pzmap_error(
            "pzmap: statement-form plots accept one or more tf or ss systems with optional styles",
            &PZMAP_ERROR_INVALID_ARGUMENT,
        ));
    }

    let mut args = Vec::new();
    let mut points = Vec::new();
    for (idx, (system, style)) in systems.into_iter().enumerate() {
        let eval = PoleZeroMap::from_value_async(system).await?;
        push_pole_zero_map_series(&mut args, &eval, style.as_ref(), idx)?;
        points.extend(eval.poles.iter().chain(eval.zeros.iter()).copied());
    }
    render_pole_zero_map_args(args).await?;
    super::frame_complex_plane(&points, 0.15).await;
    Ok(())
}

#[cfg(not(feature = "plot-core"))]
async fn plot_pole_zero_map_statement(
    _first_sys: Value,
    _rest: crate::call::BuiltinArguments,
) -> BuiltinResult<()> {
    Err(crate::plotting_hooks::unavailable_presentation())
}

#[cfg(feature = "plot-core")]
fn is_dynamic_model_object(value: &Value) -> bool {
    matches!(value, Value::Object(object) if object.is_class(TF_CLASS) || object.is_class(SS_CLASS))
}

#[cfg(feature = "plot-core")]
fn is_plot_style_arg(value: &Value) -> bool {
    matches!(
        value,
        Value::String(_) | Value::StringArray(_) | Value::CharArray(_)
    )
}

#[derive(Clone, Debug)]
struct PoleZeroMap {
    poles: Vec<Complex64>,
    zeros: Vec<Complex64>,
}

impl PoleZeroMap {
    async fn from_value_async(value: Value) -> BuiltinResult<Self> {
        let model = match value {
            Value::Object(object) if object.is_class(TF_CLASS) => {
                TfModel::from_value_async(Value::Object(object), BUILTIN_NAME).await?
            }
            Value::Object(object) if object.is_class(SS_CLASS) => {
                ss_object_to_tf_async(object, BUILTIN_NAME).await?
            }
            Value::Object(object) => {
                return Err(pzmap_error(
                    format!(
                        "pzmap: unsupported model class '{}'; supported classes are tf and ss",
                        object.class_name()
                    ),
                    &PZMAP_ERROR_UNSUPPORTED_MODEL,
                ));
            }
            other => {
                return Err(pzmap_error(
                    format!(
                        "pzmap: expected a tf or ss object, got {__vt_other}",
                        __vt_other = crate::value_text!(other)
                    ),
                    &PZMAP_ERROR_INVALID_MODEL,
                ));
            }
        };
        if model.input_delay != 0.0 || model.output_delay != 0.0 {
            return Err(pzmap_error(
                "pzmap: transfer functions with input or output delays are not supported",
                &PZMAP_ERROR_UNSUPPORTED_MODEL,
            ));
        }
        Ok(Self {
            poles: model.poles().map_err(map_model_error)?,
            zeros: model.zeros().map_err(map_model_error)?,
        })
    }

    fn outputs(&self) -> BuiltinResult<Vec<Value>> {
        Ok(vec![self.poles_value()?, self.zeros_value()?])
    }

    fn poles_value(&self) -> BuiltinResult<Value> {
        output_complex_column(self.poles.clone(), BUILTIN_NAME)
    }

    fn zeros_value(&self) -> BuiltinResult<Value> {
        output_complex_column(self.zeros.clone(), BUILTIN_NAME)
    }
}

#[cfg(feature = "plot-core")]
async fn render_pole_zero_map(
    eval: &PoleZeroMap,
    style: Option<&Value>,
    series_index: usize,
) -> BuiltinResult<()> {
    let mut args = Vec::new();
    push_pole_zero_map_series(&mut args, eval, style, series_index)?;
    render_pole_zero_map_args(args).await?;
    let points: Vec<Complex64> = eval
        .poles
        .iter()
        .chain(eval.zeros.iter())
        .copied()
        .collect();
    super::frame_complex_plane(&points, 0.15).await;
    Ok(())
}

#[cfg(not(feature = "plot-core"))]
async fn render_pole_zero_map(
    _eval: &PoleZeroMap,
    _style: Option<&Value>,
    _series_index: usize,
) -> BuiltinResult<()> {
    Err(crate::plotting_hooks::unavailable_presentation())
}

#[cfg(feature = "plot-core")]
fn push_pole_zero_map_series(
    args: &mut Vec<Value>,
    eval: &PoleZeroMap,
    style: Option<&Value>,
    series_index: usize,
) -> BuiltinResult<()> {
    let color = style_color(style, series_index)?;
    push_marker_series(args, &eval.poles, color, 'x')?;
    push_marker_series(args, &eval.zeros, color, 'o')?;
    Ok(())
}

#[cfg(feature = "plot-core")]
async fn render_pole_zero_map_args(args: Vec<Value>) -> BuiltinResult<()> {
    crate::context::computation_only::refuse_drawing("pzmap")?;
    if args.is_empty() {
        return Ok(());
    }
    if let Err(err) = crate::call_builtin_async("plot", &args).await {
        if presentation_failed(&err) {
            return Ok(());
        }
        return Err(with_render_cause(
            pzmap_error(
                format!("pzmap: plotting failed: {}", err.message()),
                &PZMAP_ERROR_PLOT_FAILED,
            ),
            err,
        ));
    }
    let _ = crate::call_builtin_async("title", &[Value::from("Pole-Zero Map")]).await;
    let _ = crate::call_builtin_async("xlabel", &[Value::from("Real Axis")]).await;
    let _ = crate::call_builtin_async("ylabel", &[Value::from("Imaginary Axis")]).await;
    let _ = crate::call_builtin_async("grid", &[Value::from("on")]).await;
    Ok(())
}

#[cfg(feature = "plot-core")]
fn push_marker_series(
    args: &mut Vec<Value>,
    values: &[Complex64],
    color: glam::Vec4,
    marker: char,
) -> BuiltinResult<()> {
    let mut x = Vec::new();
    let mut y = Vec::new();
    for value in values {
        if value.re.is_finite() && value.im.is_finite() {
            x.push(value.re);
            y.push(value.im);
        }
    }
    if !x.is_empty() {
        args.push(column_tensor(x)?);
        args.push(column_tensor(y)?);
        args.push(Value::from(marker.to_string()));
        args.push(Value::from("Color"));
        args.push(color_value(color)?);
    }
    Ok(())
}

#[cfg(feature = "plot-core")]
fn style_color(style: Option<&Value>, series_index: usize) -> BuiltinResult<glam::Vec4> {
    if let Some(style) = style {
        let parsed = parse_line_style_args(
            std::slice::from_ref(style),
            &LineStyleParseOptions::generic(BUILTIN_NAME),
        )
        .map_err(|err| pzmap_error(err.message().to_string(), &PZMAP_ERROR_INVALID_ARGUMENT))?;
        if parsed.color_explicit {
            return Ok(parsed.appearance.color);
        }
    }
    Ok(crate::builtins::plotting::state::line_color_for_series_index(series_index))
}

#[cfg(feature = "plot-core")]
fn color_value(color: glam::Vec4) -> BuiltinResult<Value> {
    Tensor::new(
        vec![color.x as f64, color.y as f64, color.z as f64],
        vec![1, 3],
    )
    .map(Value::Tensor)
    .map_err(|err| {
        pzmap_error(
            format!("pzmap: failed to build color value: {err}"),
            &PZMAP_ERROR_INTERNAL,
        )
    })
}

#[cfg(feature = "plot-core")]
fn column_tensor(data: Vec<f64>) -> BuiltinResult<Value> {
    let rows = data.len();
    Tensor::new(data, vec![rows, 1])
        .map(Value::Tensor)
        .map_err(|err| {
            pzmap_error(
                format!("pzmap: failed to build plot vector: {err}"),
                &PZMAP_ERROR_INTERNAL,
            )
        })
}

fn map_model_error(err: RuntimeError) -> RuntimeError {
    pzmap_error(err.message().to_string(), &PZMAP_ERROR_INTERNAL)
}

fn pzmap_error(message: impl Into<String>, error: &'static BuiltinErrorDescriptor) -> RuntimeError {
    let mut builder = crate::build_runtime_error(message).with_builtin(BUILTIN_NAME);
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

#[cfg(test)]
mod tests;
