use runmat_builtins::{
    YTICKANGLE_DESCRIPTOR, YTICKANGLE_ERROR_TOO_MANY_OUTPUTS, YTICKANGLE_INTEGER_AXES_EXTENSION,
};
use runmat_macros::runtime_builtin;
use runmat_value::Value;

use super::axis_tick_angle::axis_tick_angle_builtin;
use super::axis_ticks::TickAxis;

#[runtime_builtin(
    name = "ytickangle",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::ytickangle"
)]
pub fn ytickangle_builtin_registered(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    ytickangle_with_runtime(runtime.as_ref(), args)
}

#[cfg(test)]
pub fn ytickangle_builtin(args: Vec<Value>) -> crate::BuiltinResult<Value> {
    ytickangle_with_runtime(
        None,
        crate::builtins::common::test_support::builtin_arguments(args),
    )
}

fn ytickangle_with_runtime(
    runtime: Option<&crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    crate::output_count::validate_fixed_outputs(
        &YTICKANGLE_DESCRIPTOR,
        &YTICKANGLE_ERROR_TOO_MANY_OUTPUTS,
        "ytickangle",
    )?;
    if args.len() == 2
        && args
            .first()
            .is_some_and(crate::builtins::common::validation::value_has_native_integer_class)
    {
        crate::compatibility::ensure_builtin_extension_enabled(
            &YTICKANGLE_INTEGER_AXES_EXTENSION,
            "ytickangle",
        )?;
    }
    axis_tick_angle_builtin(runtime, "ytickangle", TickAxis::Y, args)
}

#[cfg(test)]
#[path = "ytickangle_tests.rs"]
mod tests;
