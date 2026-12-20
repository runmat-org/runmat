use runmat_builtins::BuiltinErrorDescriptor;
pub use runmat_builtins::{SEMILOGY_ERROR_LOG_AXIS_FAILED, SEMILOGY_ERROR_PLOT_FAILED};
use runmat_macros::runtime_builtin;
use runmat_value::Value;

use super::plot::{line_handles_value, plot_handles_with_runtime};
use super::state::{current_axes_state, set_log_modes_for_axes, FigureError};
use crate::builtins::common::spec::{
    BroadcastSemantics, BuiltinFusionSpec, BuiltinGpuSpec, ConstantStrategy, GpuOpKind,
    ReductionNaN, ResidencyPolicy, ShapeRequirements,
};
use crate::{build_runtime_error, RuntimeError};

const BUILTIN_NAME: &str = "semilogy";

fn semilogy_error_with_message(
    message: impl Into<String>,
    error: &'static BuiltinErrorDescriptor,
) -> RuntimeError {
    let mut builder = build_runtime_error(message).with_builtin(BUILTIN_NAME);
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

fn semilogy_map_plot_error(err: RuntimeError) -> RuntimeError {
    let mut builder = build_runtime_error(format!(
        "{}: {}",
        SEMILOGY_ERROR_PLOT_FAILED.message,
        err.message()
    ))
    .with_builtin(BUILTIN_NAME);
    if let Some(identifier) = SEMILOGY_ERROR_PLOT_FAILED.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.with_source(err).build()
}

fn semilogy_map_axes_error(err: FigureError) -> RuntimeError {
    semilogy_error_with_message(
        format!("{}: {}", SEMILOGY_ERROR_LOG_AXIS_FAILED.message, err),
        &SEMILOGY_ERROR_LOG_AXIS_FAILED,
    )
}

#[runmat_macros::register_gpu_spec(builtin_path = "crate::builtins::plotting::semilogy")]
pub const GPU_SPEC: BuiltinGpuSpec = BuiltinGpuSpec {
    name: "semilogy",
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
    notes: "semilogy is a plotting sink; GPU inputs may remain on device when a shared WGPU context is installed.",
};

#[runmat_macros::register_fusion_spec(builtin_path = "crate::builtins::plotting::semilogy")]
pub const FUSION_SPEC: BuiltinFusionSpec = BuiltinFusionSpec {
    name: "semilogy",
    shape: ShapeRequirements::Any,
    constant_strategy: ConstantStrategy::InlineLiteral,
    elementwise: None,
    reduction: None,
    emits_nan: false,
    notes: "semilogy performs rendering and terminates fusion graphs.",
};

#[runtime_builtin(
    name = "semilogy",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::semilogy"
)]
pub async fn semilogy_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    crate::output_count::validate_fixed_outputs(
        &runmat_builtins::SEMILOGY_DESCRIPTOR,
        &runmat_builtins::COORDINATE_ERROR_TOO_MANY_OUTPUTS,
        "semilogy",
    )?;
    let work = super::coordinate_admission::CoordinateWork::admit(runtime.as_ref(), "semilogy")?;
    // Keep the original rooted owner alive even when helpers extract native data.
    let _arguments = args.fork();
    work.finish(semilogy_impl(runtime.as_ref(), args, &work).await)
}

async fn semilogy_impl(
    runtime: Option<&crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
    work: &super::coordinate_admission::CoordinateWork<'_>,
) -> crate::BuiltinResult<Value> {
    let result = plot_handles_with_runtime(runtime, args)
        .await
        .map_err(semilogy_map_plot_error)?;
    work.check()?;
    let axes = current_axes_state();
    set_log_modes_for_axes(axes.handle, axes.active_index, false, true)
        .map_err(semilogy_map_axes_error)?;
    Ok(line_handles_value(result))
}

#[cfg(test)]
#[path = "semilogy_tests.rs"]
mod tests;
