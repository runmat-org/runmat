use runmat_builtins::{
    XTICKANGLE_DESCRIPTOR, XTICKANGLE_ERROR_TOO_MANY_OUTPUTS, XTICKANGLE_INTEGER_AXES_EXTENSION,
};
use runmat_macros::runtime_builtin;
use runmat_value::Value;

use super::axis_tick_angle::axis_tick_angle_builtin;
use super::axis_ticks::TickAxis;

#[runtime_builtin(
    name = "xtickangle",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::xtickangle"
)]
pub fn xtickangle_builtin_registered(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    xtickangle_with_runtime(runtime.as_ref(), args)
}

#[cfg(test)]
pub fn xtickangle_builtin(args: Vec<Value>) -> crate::BuiltinResult<Value> {
    xtickangle_with_runtime(
        None,
        crate::builtins::common::test_support::builtin_arguments(args),
    )
}

fn xtickangle_with_runtime(
    runtime: Option<&crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    crate::output_count::validate_fixed_outputs(
        &XTICKANGLE_DESCRIPTOR,
        &XTICKANGLE_ERROR_TOO_MANY_OUTPUTS,
        "xtickangle",
    )?;
    if args.len() == 2
        && args
            .first()
            .is_some_and(crate::builtins::common::validation::value_has_native_integer_class)
    {
        crate::compatibility::ensure_builtin_extension_enabled(
            &XTICKANGLE_INTEGER_AXES_EXTENSION,
            "xtickangle",
        )?;
    }
    axis_tick_angle_builtin(runtime, "xtickangle", TickAxis::X, args)
}

#[cfg(test)]
#[path = "xtickangle_tests.rs"]
mod tests;
