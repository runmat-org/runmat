use runmat_builtins::{
    XTICKLABELS_DESCRIPTOR, XTICKLABELS_ERROR_TOO_MANY_OUTPUTS, XTICKLABELS_INTEGER_AXES_EXTENSION,
};
use runmat_macros::runtime_builtin;
use runmat_value::Value;

use super::axis_tick_labels::axis_tick_labels_builtin;
use super::axis_ticks::TickAxis;

#[runtime_builtin(
    name = "xticklabels",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::xticklabels"
)]
pub fn xticklabels_builtin_registered(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    xticklabels_with_runtime(runtime.as_ref(), args)
}

#[cfg(test)]
pub fn xticklabels_builtin(args: Vec<Value>) -> crate::BuiltinResult<Value> {
    xticklabels_with_runtime(
        None,
        crate::builtins::common::test_support::builtin_arguments(args),
    )
}

fn xticklabels_with_runtime(
    runtime: Option<&crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    crate::output_count::validate_fixed_outputs(
        &XTICKLABELS_DESCRIPTOR,
        &XTICKLABELS_ERROR_TOO_MANY_OUTPUTS,
        "xticklabels",
    )?;
    if args.len() == 2
        && args
            .first()
            .is_some_and(crate::builtins::common::validation::value_has_native_integer_class)
    {
        crate::compatibility::ensure_builtin_extension_enabled(
            &XTICKLABELS_INTEGER_AXES_EXTENSION,
            "xticklabels",
        )?;
    } else if args
        .iter()
        .any(crate::builtins::common::validation::value_has_native_integer_class)
    {
        return Err(super::plotting_error(
            "xticklabels",
            "xticklabels: tick labels must be text or categorical values",
        ));
    }
    axis_tick_labels_builtin(runtime, "xticklabels", TickAxis::X, args)
}

#[cfg(test)]
#[path = "xticklabels_tests.rs"]
mod tests;
