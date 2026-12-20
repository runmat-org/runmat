use runmat_builtins::{YSCALE_DESCRIPTOR, YSCALE_ERROR_TOO_MANY_OUTPUTS};
use runmat_macros::runtime_builtin;
use runmat_value::Value;

use super::axis_scale::axis_scale_builtin;
use super::axis_ticks::TickAxis;

#[runtime_builtin(
    name = "yscale",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::yscale"
)]
pub fn yscale_builtin_registered(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    yscale_with_runtime(runtime.as_ref(), args)
}

#[cfg(test)]
pub fn yscale_builtin(args: Vec<Value>) -> crate::BuiltinResult<Value> {
    yscale_with_runtime(
        None,
        crate::builtins::common::test_support::builtin_arguments(args),
    )
}

fn yscale_with_runtime(
    runtime: Option<&crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    crate::output_count::validate_fixed_outputs(
        &YSCALE_DESCRIPTOR,
        &YSCALE_ERROR_TOO_MANY_OUTPUTS,
        "yscale",
    )?;
    axis_scale_builtin(runtime, "yscale", TickAxis::Y, args)
}

#[cfg(test)]
#[path = "yscale_tests.rs"]
mod tests;
