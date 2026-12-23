//! MATLAB-compatible `ode23` builtin.

#[cfg(test)]
use runmat_builtins::ODE23_DESCRIPTOR;
use runmat_builtins::{
    BuiltinErrorDescriptor, ODE23_ERROR_INTERNAL, ODE23_ERROR_INVALID_ARGUMENT,
    ODE23_ERROR_INVALID_INPUT, ODE23_INTEGER_CALLBACK_EXTENSION as INTEGER_CALLBACK_EXTENSION,
    ODE23_INTEGER_OPTION_EXTENSION as INTEGER_OPTION_EXTENSION,
    ODE23_INTEGER_TSPAN_EXTENSION as INTEGER_TSPAN_EXTENSION,
    ODE23_INTEGER_Y0_EXTENSION as INTEGER_Y0_EXTENSION,
    ODE23_LOGICAL_NUMERIC_EXTENSION as LOGICAL_NUMERIC_EXTENSION,
    ODE23_RESIDENT_INPUT_EXTENSION as RESIDENT_INPUT_EXTENSION,
};
use runmat_macros::runtime_builtin;
use runmat_value::Value;

use crate::builtins::common::spec::{
    BroadcastSemantics, BuiltinFusionSpec, BuiltinGpuSpec, ConstantStrategy, GpuOpKind,
    ReductionNaN, ResidencyPolicy, ShapeRequirements,
};
use crate::builtins::math::ode::common::{
    build_ode_output, check_cancellation, parse_ode_input, OdeCompatibilityExtensions, OdeMethod,
};
use crate::builtins::math::ode::options;
use crate::builtins::math::ode::solver::solve_ode;
use crate::{build_runtime_error, BuiltinResult, RuntimeError};

const NAME: &str = "ode23";

pub(crate) const ODE_COMPATIBILITY_EXTENSIONS: OdeCompatibilityExtensions =
    OdeCompatibilityExtensions {
        integer_tspan: &INTEGER_TSPAN_EXTENSION,
        integer_y0: &INTEGER_Y0_EXTENSION,
        integer_option: &INTEGER_OPTION_EXTENSION,
        integer_callback: &INTEGER_CALLBACK_EXTENSION,
        logical_numeric: &LOGICAL_NUMERIC_EXTENSION,
        resident_input: &RESIDENT_INPUT_EXTENSION,
    };

fn ode23_error_with_detail(
    error: &'static BuiltinErrorDescriptor,
    detail: impl AsRef<str>,
) -> RuntimeError {
    let detail = detail.as_ref();
    let message = if detail.starts_with("ode23:") {
        detail.to_string()
    } else {
        format!("{}: {}", error.message, detail)
    };
    let mut builder = build_runtime_error(message).with_builtin(NAME);
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

fn ode23_map_error(err: RuntimeError, fallback: &'static BuiltinErrorDescriptor) -> RuntimeError {
    if err.identifier().is_some() {
        err
    } else {
        ode23_error_with_detail(fallback, err.message())
    }
}

#[runmat_macros::register_gpu_spec(builtin_path = "crate::builtins::math::ode::ode23")]
pub const GPU_SPEC: BuiltinGpuSpec = BuiltinGpuSpec {
    name: "ode23",
    op_kind: GpuOpKind::Custom("ode-solve"),
    supported_precisions: &[],
    broadcast: BroadcastSemantics::None,
    provider_hooks: &[],
    constant_strategy: ConstantStrategy::InlineLiteral,
    residency: ResidencyPolicy::GatherImmediately,
    nan_mode: ReductionNaN::Include,
    two_pass_threshold: None,
    workgroup_size: None,
    accepts_nan_mode: false,
    notes: "Adaptive ODE integration runs on the host. RHS callbacks may call GPU-aware builtins.",
};

#[runmat_macros::register_fusion_spec(builtin_path = "crate::builtins::math::ode::ode23")]
pub const FUSION_SPEC: BuiltinFusionSpec = BuiltinFusionSpec {
    name: "ode23",
    shape: ShapeRequirements::Any,
    constant_strategy: ConstantStrategy::InlineLiteral,
    elementwise: None,
    reduction: None,
    emits_nan: false,
    notes: "ODE integration repeatedly invokes user callbacks and terminates fusion planning.",
};

#[runtime_builtin(
    name = "ode23",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::math::ode::ode23"
)]
async fn ode23_builtin_registered(
    runtime: Option<crate::context::RuntimeContext>,
    function: Value,
    tspan: Value,
    y0: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    ode23_in_runtime(runtime.as_ref(), function, tspan, y0, rest).await
}

#[cfg(test)]
async fn ode23_builtin(
    function: Value,
    tspan: Value,
    y0: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    ode23_in_runtime(None, function, tspan, y0, rest).await
}

async fn ode23_in_runtime(
    runtime: Option<&crate::context::RuntimeContext>,
    function: Value,
    tspan: Value,
    y0: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    super::resource_ingress::require_unbounded(NAME, runtime)?;
    check_cancellation(NAME, runtime)?;
    if rest.len() > 1 {
        return Err(ode23_error_with_detail(
            &ODE23_ERROR_INVALID_ARGUMENT,
            "too many input arguments",
        ));
    }
    let options = options::parse(NAME, rest.into_iter().next())
        .map_err(|err| ode23_map_error(err, &ODE23_ERROR_INVALID_ARGUMENT))?;
    let opts = options::admit(NAME, options, ODE_COMPATIBILITY_EXTENSIONS)
        .await
        .map_err(|err| ode23_map_error(err, &ODE23_ERROR_INVALID_ARGUMENT))?;
    check_cancellation(NAME, runtime)?;
    let input = parse_ode_input(NAME, tspan, y0, ODE_COMPATIBILITY_EXTENSIONS, runtime)
        .await
        .map_err(|err| ode23_map_error(err, &ODE23_ERROR_INVALID_INPUT))?;
    let result = solve_ode(NAME, OdeMethod::Ode23, &function, &input, &opts)
        .await
        .map_err(|err| ode23_map_error(err, &ODE23_ERROR_INVALID_INPUT))?;
    check_cancellation(NAME, runtime)?;
    build_ode_output(NAME, result).map_err(|err| ode23_map_error(err, &ODE23_ERROR_INTERNAL))
}

#[cfg(test)]
mod tests;
