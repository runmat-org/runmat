//! MATLAB-compatible `spline` builtin backed by piecewise-polynomial structs.

use runmat_builtins::{
    BuiltinErrorDescriptor, SPLINE_ERROR_INTERNAL, SPLINE_ERROR_INVALID_ARGUMENT,
    SPLINE_ERROR_INVALID_INPUT, SPLINE_INTEGER_XQ_EXTENSION, SPLINE_INTEGER_X_EXTENSION,
    SPLINE_INTEGER_Y_EXTENSION,
};
use runmat_macros::runtime_builtin;
use runmat_value::Value;

use crate::builtins::common::spec::{
    BroadcastSemantics, BuiltinFusionSpec, BuiltinGpuSpec, ConstantStrategy, GpuOpKind,
    ReductionNaN, ResidencyPolicy, ScalarType, ShapeRequirements,
};

use super::pp::{
    build_spline_pp_with_slopes, evaluate_pp, is_spline_execution_failure, pp_to_value,
    query_points, spline_samples_from_values, Extrapolation, PpOutputLayout, SampleAxis,
};
use crate::{build_runtime_error, RuntimeError};

const NAME: &str = "spline";

fn spline_error_with_message(
    message: impl Into<String>,
    error: &'static BuiltinErrorDescriptor,
) -> RuntimeError {
    let mut builder = build_runtime_error(message).with_builtin(NAME);
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

fn spline_invalid_argument(detail: impl AsRef<str>) -> RuntimeError {
    spline_error_with_message(
        format!(
            "{}: {}",
            SPLINE_ERROR_INVALID_ARGUMENT.message,
            detail.as_ref()
        ),
        &SPLINE_ERROR_INVALID_ARGUMENT,
    )
}

#[runmat_macros::register_gpu_spec(builtin_path = "crate::builtins::math::interpolation::spline")]
pub const GPU_SPEC: BuiltinGpuSpec = BuiltinGpuSpec {
    name: NAME,
    op_kind: GpuOpKind::Custom("cubic-spline"),
    supported_precisions: &[ScalarType::F32, ScalarType::F64],
    broadcast: BroadcastSemantics::Matlab,
    provider_hooks: &[],
    constant_strategy: ConstantStrategy::InlineLiteral,
    residency: ResidencyPolicy::GatherImmediately,
    nan_mode: ReductionNaN::Include,
    two_pass_threshold: None,
    workgroup_size: None,
    accepts_nan_mode: false,
    notes: "Spline coefficient construction and evaluation currently run on the CPU reference path after gathering GPU inputs.",
};

#[runmat_macros::register_fusion_spec(
    builtin_path = "crate::builtins::math::interpolation::spline"
)]
pub const FUSION_SPEC: BuiltinFusionSpec = BuiltinFusionSpec {
    name: NAME,
    shape: ShapeRequirements::Any,
    constant_strategy: ConstantStrategy::InlineLiteral,
    elementwise: None,
    reduction: None,
    emits_nan: false,
    notes: "Spline builds a piecewise-polynomial representation and is not fused.",
};

#[runtime_builtin(
    name = "spline",
    binding_variant = "default",
    builtin_path = "crate::builtins::math::interpolation::spline",
    context = true
)]
async fn spline_builtin_registered(
    runtime: Option<crate::context::RuntimeContext>,
    x: Value,
    y: Value,
    rest: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    crate::builtins::common::validation::ensure_runmat_integer_f64_boundary(
        &x,
        &SPLINE_INTEGER_X_EXTENSION,
        NAME,
        "sample location",
    )
    .await?;
    crate::builtins::common::validation::ensure_runmat_integer_f64_boundary(
        &y,
        &SPLINE_INTEGER_Y_EXTENSION,
        NAME,
        "sample value",
    )
    .await?;
    if let Some(query) = rest.first() {
        crate::builtins::common::validation::ensure_runmat_integer_f64_boundary(
            query,
            &SPLINE_INTEGER_XQ_EXTENSION,
            NAME,
            "query point",
        )
        .await?;
    }
    let samples = spline_samples_from_values(x, y, NAME)
        .await
        .map_err(|err| {
            spline_error_with_message(err.message().to_string(), &SPLINE_ERROR_INVALID_INPUT)
        })?;
    let output_layout = match samples.series.sample_axis {
        SampleAxis::First => PpOutputLayout::QueryLeading,
        SampleAxis::Last => PpOutputLayout::ComponentLeading,
    };
    let mut work = runtime
        .as_ref()
        .map(crate::context::RuntimeContext::cpu_cooperation);
    let pp = build_spline_pp_with_slopes(
        &samples.series,
        samples.endpoint_slopes.as_deref(),
        NAME,
        &mut work,
    )
    .await
    .map_err(|err| {
        if is_spline_execution_failure(&err) {
            crate::builtins::common::map_control_flow_with_builtin(err, NAME)
        } else {
            spline_error_with_message(err.message().to_string(), &SPLINE_ERROR_INTERNAL)
        }
    })?;
    match rest.len() {
        0 => pp_to_value(pp, NAME).map_err(|err| {
            spline_error_with_message(err.message().to_string(), &SPLINE_ERROR_INTERNAL)
        }),
        1 => {
            let query = query_points(rest.into_iter().next().expect("query"), NAME)
                .await
                .map_err(|err| {
                    spline_error_with_message(
                        err.message().to_string(),
                        &SPLINE_ERROR_INVALID_INPUT,
                    )
                })?;
            evaluate_pp(
                &pp,
                &query,
                &Extrapolation::Extrapolate,
                output_layout,
                NAME,
            )
            .map_err(|err| {
                spline_error_with_message(err.message().to_string(), &SPLINE_ERROR_INTERNAL)
            })
        }
        _ => Err(spline_invalid_argument("too many input arguments")),
    }
}

#[cfg(test)]
async fn spline_builtin(x: Value, y: Value, rest: Vec<Value>) -> crate::BuiltinResult<Value> {
    spline_builtin_registered(
        None,
        x,
        y,
        crate::builtins::common::test_support::builtin_arguments(rest),
    )
    .await
}

#[cfg(test)]
mod tests;
