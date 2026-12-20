//! MATLAB-compatible `pchip` builtin for shape-preserving cubic interpolation.

use runmat_builtins::{
    BuiltinErrorDescriptor, BuiltinExtensionDescriptor, PCHIP_ERROR_INTERNAL,
    PCHIP_ERROR_INVALID_ARGUMENT, PCHIP_ERROR_INVALID_INPUT, PCHIP_INTEGER_QUERY_EXTENSION,
    PCHIP_INTEGER_SAMPLE_LOCATIONS_EXTENSION, PCHIP_INTEGER_SAMPLE_VALUES_EXTENSION,
};
use runmat_macros::runtime_builtin;
use runmat_value::Value;

use crate::builtins::common::spec::{
    BroadcastSemantics, BuiltinFusionSpec, BuiltinGpuSpec, ConstantStrategy, GpuOpKind,
    ReductionNaN, ResidencyPolicy, ScalarType, ShapeRequirements,
};

use super::pp::{
    build_pchip_pp, evaluate_pp, pp_to_value, query_points, series_from_values_on_axis,
    Extrapolation, PpOutputLayout, SampleAxis,
};
use crate::{build_runtime_error, RuntimeError};

const NAME: &str = "pchip";

fn pchip_error_with_message(
    message: impl Into<String>,
    error: &'static BuiltinErrorDescriptor,
) -> RuntimeError {
    let mut builder = build_runtime_error(message).with_builtin(NAME);
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

fn pchip_invalid_argument(detail: impl AsRef<str>) -> RuntimeError {
    pchip_error_with_message(
        format!(
            "{}: {}",
            PCHIP_ERROR_INVALID_ARGUMENT.message,
            detail.as_ref()
        ),
        &PCHIP_ERROR_INVALID_ARGUMENT,
    )
}

#[runmat_macros::register_gpu_spec(builtin_path = "crate::builtins::math::interpolation::pchip")]
pub const GPU_SPEC: BuiltinGpuSpec = BuiltinGpuSpec {
    name: NAME,
    op_kind: GpuOpKind::Custom("pchip"),
    supported_precisions: &[ScalarType::F32, ScalarType::F64],
    broadcast: BroadcastSemantics::Matlab,
    provider_hooks: &[],
    constant_strategy: ConstantStrategy::InlineLiteral,
    residency: ResidencyPolicy::GatherImmediately,
    nan_mode: ReductionNaN::Include,
    two_pass_threshold: None,
    workgroup_size: None,
    accepts_nan_mode: false,
    notes: "PCHIP coefficient construction and evaluation currently run on the CPU reference path after gathering GPU inputs.",
};

#[runmat_macros::register_fusion_spec(builtin_path = "crate::builtins::math::interpolation::pchip")]
pub const FUSION_SPEC: BuiltinFusionSpec = BuiltinFusionSpec {
    name: NAME,
    shape: ShapeRequirements::Any,
    constant_strategy: ConstantStrategy::InlineLiteral,
    elementwise: None,
    reduction: None,
    emits_nan: false,
    notes: "PCHIP builds a piecewise-polynomial representation and is not fused.",
};

#[runtime_builtin(
    name = "pchip",
    binding_variant = "default",
    builtin_path = "crate::builtins::math::interpolation::pchip"
)]
async fn pchip_builtin(
    x: Value,
    y: Value,
    rest: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    ensure_pchip_integer_boundary(&x, &PCHIP_INTEGER_SAMPLE_LOCATIONS_EXTENSION, "X").await?;
    ensure_pchip_integer_boundary(&y, &PCHIP_INTEGER_SAMPLE_VALUES_EXTENSION, "Y").await?;
    if let Some(query) = rest.first() {
        ensure_pchip_integer_boundary(query, &PCHIP_INTEGER_QUERY_EXTENSION, "Xq").await?;
    }
    let series = series_from_values_on_axis(x, y, SampleAxis::Last, NAME)
        .await
        .map_err(|err| {
            pchip_error_with_message(err.message().to_string(), &PCHIP_ERROR_INVALID_INPUT)
        })?;
    let output_layout = match series.sample_axis {
        SampleAxis::First => PpOutputLayout::QueryLeading,
        SampleAxis::Last => PpOutputLayout::ComponentLeading,
    };
    let pp = build_pchip_pp(&series, NAME).map_err(|err| {
        pchip_error_with_message(err.message().to_string(), &PCHIP_ERROR_INTERNAL)
    })?;
    match rest.len() {
        0 => pp_to_value(pp, NAME).map_err(|err| {
            pchip_error_with_message(err.message().to_string(), &PCHIP_ERROR_INTERNAL)
        }),
        1 => {
            let query = query_points(rest.into_iter().next().expect("query"), NAME)
                .await
                .map_err(|err| {
                    pchip_error_with_message(err.message().to_string(), &PCHIP_ERROR_INVALID_INPUT)
                })?;
            evaluate_pp(
                &pp,
                &query,
                &Extrapolation::Extrapolate,
                output_layout,
                NAME,
            )
            .map_err(|err| {
                pchip_error_with_message(err.message().to_string(), &PCHIP_ERROR_INTERNAL)
            })
        }
        _ => Err(pchip_invalid_argument("too many input arguments")),
    }
}

async fn ensure_pchip_integer_boundary(
    value: &Value,
    extension: &'static BuiltinExtensionDescriptor,
    role: &str,
) -> crate::BuiltinResult<()> {
    use crate::builtins::common::validation::{
        native_integer_value_is_exact_f64_async, value_has_native_integer_class,
    };
    if !value_has_native_integer_class(value) {
        return Ok(());
    }
    crate::compatibility::ensure_builtin_extension_enabled(extension, NAME)?;
    if !native_integer_value_is_exact_f64_async(value).await? {
        return Err(pchip_error_with_message(
            format!("pchip: integer {role} values must be exactly representable as double"),
            &PCHIP_ERROR_INVALID_INPUT,
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests;
