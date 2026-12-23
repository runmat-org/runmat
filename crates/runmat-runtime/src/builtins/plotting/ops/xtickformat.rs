use runmat_builtins::{XTICKFORMAT_DESCRIPTOR, XTICKFORMAT_ERROR_TOO_MANY_OUTPUTS};
use runmat_macros::runtime_builtin;
use runmat_value::Value;

use super::axis_tick_format::axis_tick_format_builtin;
use super::axis_ticks::TickAxis;

#[runtime_builtin(
    name = "xtickformat",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::xtickformat"
)]
pub fn xtickformat_builtin_registered(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    xtickformat_with_runtime(runtime.as_ref(), args)
}

#[cfg(test)]
pub fn xtickformat_builtin(args: Vec<Value>) -> crate::BuiltinResult<Value> {
    xtickformat_with_runtime(
        None,
        crate::builtins::common::test_support::builtin_arguments(args),
    )
}

fn xtickformat_with_runtime(
    runtime: Option<&crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    crate::output_count::validate_fixed_outputs(
        &XTICKFORMAT_DESCRIPTOR,
        &XTICKFORMAT_ERROR_TOO_MANY_OUTPUTS,
        "xtickformat",
    )?;
    axis_tick_format_builtin(runtime, "xtickformat", TickAxis::X, args)
}

#[cfg(test)]
#[path = "xtickformat_tests.rs"]
mod tests;
