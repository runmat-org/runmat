use crate::builtins::common::spec::{
    BroadcastSemantics, BuiltinFusionSpec, BuiltinGpuSpec, ConstantStrategy, GpuOpKind,
    ProviderHook, ReductionNaN, ResidencyPolicy, ScalarType, ShapeRequirements,
};
use crate::{build_runtime_error, RuntimeError};
use runmat_builtins::{
    BuiltinErrorDescriptor, BLACKMAN_ERROR_ARG_COUNT, BLACKMAN_ERROR_INTERNAL,
    BLACKMAN_ERROR_INVALID_LENGTH, BLACKMAN_ERROR_INVALID_OPTION, BLACKMAN_ERROR_UNKNOWN_OPTION,
    BLACKMAN_LOGICAL_LENGTH_EXTENSION,
};
use runmat_macros::runtime_builtin;

use crate::builtins::math::signal::common::window_provider::{try_generate, CosineWindow};
use crate::builtins::math::signal::common::{
    is_scalar_logical_window_length, parse_window_controls_view, window_allocation_error,
    window_options_from_length, window_tensor, SignalCooperation, WindowArgError,
};
use crate::builtins::math::trigonometry::pi_helpers::cospi_real;

const BUILTIN_NAME: &str = "blackman";

fn blackman_error(error: &'static BuiltinErrorDescriptor) -> RuntimeError {
    blackman_error_with_message(error.message, error)
}

fn blackman_error_with_detail(
    error: &'static BuiltinErrorDescriptor,
    detail: impl AsRef<str>,
) -> RuntimeError {
    blackman_error_with_message(format!("{}: {}", error.message, detail.as_ref()), error)
}

fn blackman_error_with_message(
    message: impl Into<String>,
    error: &'static BuiltinErrorDescriptor,
) -> RuntimeError {
    let mut builder = build_runtime_error(message).with_builtin(BUILTIN_NAME);
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

fn blackman_map_window_error(error: WindowArgError) -> RuntimeError {
    match error {
        WindowArgError::Text(source) => {
            let mut error = blackman_error(&BLACKMAN_ERROR_INVALID_OPTION);
            error.source = Some(Box::new(source));
            error
        }
        WindowArgError::TooManyOptions => blackman_error(&BLACKMAN_ERROR_ARG_COUNT),
        WindowArgError::InvalidLength => blackman_error(&BLACKMAN_ERROR_INVALID_LENGTH),
        WindowArgError::InvalidOptionType => blackman_error(&BLACKMAN_ERROR_INVALID_OPTION),
        WindowArgError::UnknownOption(option) => {
            blackman_error_with_detail(&BLACKMAN_ERROR_UNKNOWN_OPTION, format!("'{option}'"))
        }
        WindowArgError::Allocation(cause) => {
            window_allocation_error(BUILTIN_NAME, &BLACKMAN_ERROR_INTERNAL, cause)
        }
        WindowArgError::TensorBuild(detail) => {
            blackman_error_with_detail(&BLACKMAN_ERROR_INTERNAL, detail)
        }
    }
}

#[runmat_macros::register_gpu_spec(builtin_path = "crate::builtins::math::signal::blackman")]
pub const GPU_SPEC: BuiltinGpuSpec = BuiltinGpuSpec {
    name: "blackman",
    op_kind: GpuOpKind::Custom("window"),
    supported_precisions: &[ScalarType::F32, ScalarType::F64],
    broadcast: BroadcastSemantics::None,
    provider_hooks: &[ProviderHook::Custom("blackman_window")],
    constant_strategy: ConstantStrategy::InlineLiteral,
    residency: ResidencyPolicy::NewHandle,
    nan_mode: ReductionNaN::Include,
    two_pass_threshold: None,
    workgroup_size: None,
    accepts_nan_mode: false,
    notes: "Generates the Blackman window directly on the active provider when supported; only a typed unsupported hook falls back to host construction.",
};

#[runmat_macros::register_fusion_spec(builtin_path = "crate::builtins::math::signal::blackman")]
pub const FUSION_SPEC: BuiltinFusionSpec = BuiltinFusionSpec {
    name: "blackman",
    shape: ShapeRequirements::Any,
    constant_strategy: ConstantStrategy::InlineLiteral,
    elementwise: None,
    reduction: None,
    emits_nan: false,
    notes: "blackman materialises a new window vector and is not currently fused.",
};

#[runtime_builtin(
    name = "blackman",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::math::signal::blackman"
)]
async fn blackman_builtin_registered(
    runtime: Option<crate::context::RuntimeContext>,
    n: runmat_value::Value,
    varargin: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<runmat_value::Value> {
    blackman_in_runtime(runtime.as_ref(), n, varargin).await
}

#[cfg(test)]
async fn blackman_builtin(
    n: runmat_value::Value,
    varargin: Vec<runmat_value::Value>,
) -> crate::BuiltinResult<runmat_value::Value> {
    blackman_in_runtime(
        None,
        n,
        crate::call::BuiltinArguments::from_borrowed(&varargin, None)?,
    )
    .await
}

async fn blackman_in_runtime(
    runtime: Option<&crate::context::RuntimeContext>,
    n: runmat_value::Value,
    varargin: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<runmat_value::Value> {
    let controls =
        parse_window_controls_view(varargin.view(), true).map_err(blackman_map_window_error)?;
    if is_scalar_logical_window_length(&n) {
        crate::compatibility::ensure_builtin_extension_enabled(
            &BLACKMAN_LOGICAL_LENGTH_EXTENSION,
            BUILTIN_NAME,
        )?;
    }
    let options = window_options_from_length(n, controls).map_err(blackman_map_window_error)?;
    let mut cooperation = SignalCooperation::new(runtime, BUILTIN_NAME);
    cooperation.completed(0).await?;
    if let Some(value) = try_generate(CosineWindow::Blackman, options)? {
        return Ok(value);
    }
    window_tensor(
        options,
        |idx, total| {
            let denom = (total - 1) as f64;
            let first = 2.0 * idx as f64 / denom;
            let second = 4.0 * idx as f64 / denom;
            0.42 - 0.5 * cospi_real(first) + 0.08 * cospi_real(second)
        },
        &mut cooperation,
    )
    .await?
    .map_err(blackman_map_window_error)
}

#[cfg(test)]
mod tests;
