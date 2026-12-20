use runmat_builtins::{CLIM_DESCRIPTOR, CLIM_ERROR_TOO_MANY_OUTPUTS};
use runmat_macros::runtime_builtin;
use runmat_value::Value;

use super::op_common::color_limits::apply_color_limits;

#[runtime_builtin(
    name = "clim",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::clim"
)]
pub fn clim_builtin_registered(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    clim_with_runtime(runtime.as_ref(), args)
}

#[cfg(test)]
pub fn clim_builtin(args: Vec<Value>) -> crate::BuiltinResult<Value> {
    clim_with_runtime(
        None,
        crate::builtins::common::test_support::builtin_arguments(args),
    )
}

fn clim_with_runtime(
    runtime: Option<&crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    crate::output_count::validate_fixed_outputs(
        &CLIM_DESCRIPTOR,
        &CLIM_ERROR_TOO_MANY_OUTPUTS,
        "clim",
    )?;
    apply_color_limits(runtime, "clim", args)
}

#[cfg(test)]
#[path = "clim_tests.rs"]
mod tests;
