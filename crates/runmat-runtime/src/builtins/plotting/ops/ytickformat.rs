use runmat_builtins::{YTICKFORMAT_DESCRIPTOR, YTICKFORMAT_ERROR_TOO_MANY_OUTPUTS};
use runmat_macros::runtime_builtin;
use runmat_value::Value;

use super::axis_tick_format::axis_tick_format_builtin;
use super::axis_ticks::TickAxis;

#[runtime_builtin(
    name = "ytickformat",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::ytickformat"
)]
pub fn ytickformat_builtin_registered(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    ytickformat_with_runtime(runtime.as_ref(), args)
}

#[cfg(test)]
pub fn ytickformat_builtin(args: Vec<Value>) -> crate::BuiltinResult<Value> {
    ytickformat_with_runtime(
        None,
        crate::builtins::common::test_support::builtin_arguments(args),
    )
}

fn ytickformat_with_runtime(
    runtime: Option<&crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    crate::output_count::validate_fixed_outputs(
        &YTICKFORMAT_DESCRIPTOR,
        &YTICKFORMAT_ERROR_TOO_MANY_OUTPUTS,
        "ytickformat",
    )?;
    axis_tick_format_builtin(runtime, "ytickformat", TickAxis::Y, args)
}

#[cfg(test)]
#[path = "ytickformat_tests.rs"]
mod tests;
