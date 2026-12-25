use runmat_builtins::{XSCALE_DESCRIPTOR, XSCALE_ERROR_TOO_MANY_OUTPUTS};
use runmat_macros::runtime_builtin;
use runmat_value::Value;

use super::axis_scale::axis_scale_builtin;
use super::axis_ticks::TickAxis;

#[runtime_builtin(
    name = "xscale",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::xscale"
)]
pub fn xscale_builtin_registered(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    xscale_with_runtime(runtime.as_ref(), args)
}

#[cfg(test)]
pub fn xscale_builtin(args: Vec<Value>) -> crate::BuiltinResult<Value> {
    xscale_with_runtime(
        None,
        crate::builtins::common::test_support::builtin_arguments(args),
    )
}

fn xscale_with_runtime(
    runtime: Option<&crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    crate::output_count::validate_fixed_outputs(
        &XSCALE_DESCRIPTOR,
        &XSCALE_ERROR_TOO_MANY_OUTPUTS,
        "xscale",
    )?;
    axis_scale_builtin(runtime, "xscale", TickAxis::X, args)
}

#[cfg(test)]
#[path = "xscale_tests.rs"]
mod tests;
