//! Evaluate piecewise-polynomial structs produced by `spline` and `pchip`.

use runmat_builtins::{
    BuiltinErrorDescriptor, PPVAL_ERROR_INTERNAL, PPVAL_ERROR_INVALID_ARGUMENT,
    PPVAL_ERROR_INVALID_INPUT, PPVAL_INTEGER_QUERY_EXTENSION,
};
use runmat_macros::runtime_builtin;
use runmat_value::Value;

use crate::builtins::common::spec::{
    BroadcastSemantics, BuiltinFusionSpec, BuiltinGpuSpec, ConstantStrategy, GpuOpKind,
    ReductionNaN, ResidencyPolicy, ScalarType, ShapeRequirements,
};

use super::pp::{evaluate_pp, pp_from_value, query_points, Extrapolation, PpOutputLayout};
use crate::{build_runtime_error, RuntimeError};

const NAME: &str = "ppval";

fn ppval_error_with_message(
    message: impl Into<String>,
    error: &'static BuiltinErrorDescriptor,
) -> RuntimeError {
    let mut builder = build_runtime_error(message).with_builtin(NAME);
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

#[runmat_macros::register_gpu_spec(builtin_path = "crate::builtins::math::interpolation::ppval")]
pub const GPU_SPEC: BuiltinGpuSpec = BuiltinGpuSpec {
    name: NAME,
    op_kind: GpuOpKind::Custom("piecewise-polynomial-eval"),
    supported_precisions: &[ScalarType::F32, ScalarType::F64],
    broadcast: BroadcastSemantics::Matlab,
    provider_hooks: &[],
    constant_strategy: ConstantStrategy::UniformBuffer,
    residency: ResidencyPolicy::GatherImmediately,
    nan_mode: ReductionNaN::Include,
    two_pass_threshold: None,
    workgroup_size: None,
    accepts_nan_mode: false,
    notes:
        "Initial implementation evaluates pp structs on the CPU after gathering GPU query points.",
};

#[runmat_macros::register_fusion_spec(builtin_path = "crate::builtins::math::interpolation::ppval")]
pub const FUSION_SPEC: BuiltinFusionSpec = BuiltinFusionSpec {
    name: NAME,
    shape: ShapeRequirements::Any,
    constant_strategy: ConstantStrategy::UniformBuffer,
    elementwise: None,
    reduction: None,
    emits_nan: true,
    notes: "ppval is currently a runtime sink.",
};

#[runtime_builtin(
    name = "ppval",
    binding_variant = "default",
    builtin_path = "crate::builtins::math::interpolation::ppval"
)]
async fn ppval_builtin(pp: Value, xq: Value) -> crate::BuiltinResult<Value> {
    crate::builtins::common::validation::reject_typed_complex_integer(&xq, NAME)?;
    crate::builtins::common::validation::ensure_runmat_integer_f64_boundary(
        &xq,
        &PPVAL_INTEGER_QUERY_EXTENSION,
        NAME,
        "query point",
    )
    .await?;
    let parsed = pp_from_value(pp, NAME).await.map_err(|err| {
        ppval_error_with_message(err.message().to_string(), &PPVAL_ERROR_INVALID_ARGUMENT)
    })?;
    let query = query_points(xq, NAME).await.map_err(|err| {
        ppval_error_with_message(err.message().to_string(), &PPVAL_ERROR_INVALID_INPUT)
    })?;
    evaluate_pp(
        &parsed,
        &query,
        &Extrapolation::Extrapolate,
        PpOutputLayout::ComponentLeading,
        NAME,
    )
    .map_err(|err| ppval_error_with_message(err.message().to_string(), &PPVAL_ERROR_INTERNAL))
}

#[cfg(test)]
mod tests;
