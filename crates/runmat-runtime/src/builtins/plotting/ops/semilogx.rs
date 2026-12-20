use runmat_builtins::BuiltinErrorDescriptor;
pub use runmat_builtins::{SEMILOGX_ERROR_LOG_AXIS_FAILED, SEMILOGX_ERROR_PLOT_FAILED};
use runmat_macros::runtime_builtin;
use runmat_value::Value;

use super::plot::{line_handles_value, plot_handles_with_runtime};
use super::state::{current_axes_state, set_log_modes_for_axes, FigureError};
use crate::builtins::common::spec::{
    BroadcastSemantics, BuiltinFusionSpec, BuiltinGpuSpec, ConstantStrategy, GpuOpKind,
    ReductionNaN, ResidencyPolicy, ShapeRequirements,
};
use crate::{build_runtime_error, RuntimeError};

const BUILTIN_NAME: &str = "semilogx";

fn semilogx_error_with_message(
    message: impl Into<String>,
    error: &'static BuiltinErrorDescriptor,
) -> RuntimeError {
    let mut builder = build_runtime_error(message).with_builtin(BUILTIN_NAME);
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

fn semilogx_map_plot_error(err: RuntimeError) -> RuntimeError {
    let mut builder = build_runtime_error(format!(
        "{}: {}",
        SEMILOGX_ERROR_PLOT_FAILED.message,
        err.message()
    ))
    .with_builtin(BUILTIN_NAME);
    if let Some(identifier) = SEMILOGX_ERROR_PLOT_FAILED.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.with_source(err).build()
}

fn semilogx_map_axes_error(err: FigureError) -> RuntimeError {
    semilogx_error_with_message(
        format!("{}: {}", SEMILOGX_ERROR_LOG_AXIS_FAILED.message, err),
        &SEMILOGX_ERROR_LOG_AXIS_FAILED,
    )
}

#[runmat_macros::register_gpu_spec(builtin_path = "crate::builtins::plotting::semilogx")]
pub const GPU_SPEC: BuiltinGpuSpec = BuiltinGpuSpec {
    name: "semilogx",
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
    notes: "semilogx is a plotting sink; GPU inputs may remain on device when a shared WGPU context is installed.",
};

#[runmat_macros::register_fusion_spec(builtin_path = "crate::builtins::plotting::semilogx")]
pub const FUSION_SPEC: BuiltinFusionSpec = BuiltinFusionSpec {
    name: "semilogx",
    shape: ShapeRequirements::Any,
    constant_strategy: ConstantStrategy::InlineLiteral,
    elementwise: None,
    reduction: None,
    emits_nan: false,
    notes: "semilogx performs rendering and terminates fusion graphs.",
};

#[runtime_builtin(
    name = "semilogx",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::semilogx"
)]
pub async fn semilogx_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    crate::output_count::validate_fixed_outputs(
        &runmat_builtins::SEMILOGX_DESCRIPTOR,
        &runmat_builtins::COORDINATE_ERROR_TOO_MANY_OUTPUTS,
        "semilogx",
    )?;
    let work = super::coordinate_admission::CoordinateWork::admit(runtime.as_ref(), "semilogx")?;
    // Keep the original rooted owner alive even when helpers extract native data.
    let _arguments = args.fork();
    work.finish(semilogx_impl(runtime.as_ref(), args, &work).await)
}

async fn semilogx_impl(
    runtime: Option<&crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
    work: &super::coordinate_admission::CoordinateWork<'_>,
) -> crate::BuiltinResult<Value> {
    let result = plot_handles_with_runtime(runtime, args)
        .await
        .map_err(semilogx_map_plot_error)?;
    work.check()?;
    let axes = current_axes_state();
    set_log_modes_for_axes(axes.handle, axes.active_index, true, false)
        .map_err(semilogx_map_axes_error)?;
    Ok(line_handles_value(result))
}

#[cfg(test)]
#[path = "semilogx_tests.rs"]
mod tests;
