use runmat_builtins::{
    YTICKS_DESCRIPTOR, YTICKS_ERROR_TOO_MANY_OUTPUTS, YTICKS_INTEGER_AXES_EXTENSION,
};
use runmat_macros::runtime_builtin;
use runmat_value::Value;

use super::axis_ticks::{axis_ticks_builtin, TickAxis};

#[runtime_builtin(
    name = "yticks",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::yticks"
)]
pub fn yticks_builtin_registered(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    yticks_with_runtime(runtime.as_ref(), args)
}

#[cfg(test)]
pub fn yticks_builtin(args: Vec<Value>) -> crate::BuiltinResult<Value> {
    yticks_with_runtime(
        None,
        crate::builtins::common::test_support::builtin_arguments(args),
    )
}

fn yticks_with_runtime(
    runtime: Option<&crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    crate::output_count::validate_fixed_outputs(
        &YTICKS_DESCRIPTOR,
        &YTICKS_ERROR_TOO_MANY_OUTPUTS,
        "yticks",
    )?;
    if args.len() == 2
        && args
            .first()
            .is_some_and(crate::builtins::common::validation::value_has_native_integer_class)
    {
        crate::compatibility::ensure_builtin_extension_enabled(
            &YTICKS_INTEGER_AXES_EXTENSION,
            "yticks",
        )?;
    }
    axis_ticks_builtin(runtime, "yticks", TickAxis::Y, args)
}

#[cfg(test)]
#[path = "yticks_tests.rs"]
mod tests;
