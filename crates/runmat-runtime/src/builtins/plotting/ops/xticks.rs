use runmat_builtins::{
    XTICKS_DESCRIPTOR, XTICKS_ERROR_TOO_MANY_OUTPUTS, XTICKS_INTEGER_AXES_EXTENSION,
};
use runmat_macros::runtime_builtin;
use runmat_value::Value;

use super::axis_ticks::{axis_ticks_builtin, TickAxis};

#[runtime_builtin(
    name = "xticks",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::xticks"
)]
pub fn xticks_builtin_registered(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    xticks_with_runtime(runtime.as_ref(), args)
}

#[cfg(test)]
pub fn xticks_builtin(args: Vec<Value>) -> crate::BuiltinResult<Value> {
    xticks_with_runtime(
        None,
        crate::builtins::common::test_support::builtin_arguments(args),
    )
}

fn xticks_with_runtime(
    runtime: Option<&crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    crate::output_count::validate_fixed_outputs(
        &XTICKS_DESCRIPTOR,
        &XTICKS_ERROR_TOO_MANY_OUTPUTS,
        "xticks",
    )?;
    if args.len() == 2
        && args
            .first()
            .is_some_and(crate::builtins::common::validation::value_has_native_integer_class)
    {
        crate::compatibility::ensure_builtin_extension_enabled(
            &XTICKS_INTEGER_AXES_EXTENSION,
            "xticks",
        )?;
    }
    axis_ticks_builtin(runtime, "xticks", TickAxis::X, args)
}

#[cfg(test)]
#[path = "xticks_tests.rs"]
mod tests;
