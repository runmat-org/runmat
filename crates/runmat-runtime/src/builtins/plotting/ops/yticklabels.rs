use runmat_builtins::{
    YTICKLABELS_DESCRIPTOR, YTICKLABELS_ERROR_TOO_MANY_OUTPUTS, YTICKLABELS_INTEGER_AXES_EXTENSION,
};
use runmat_macros::runtime_builtin;
use runmat_value::Value;

use super::axis_tick_labels::axis_tick_labels_builtin;
use super::axis_ticks::TickAxis;

#[runtime_builtin(
    name = "yticklabels",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::yticklabels"
)]
pub fn yticklabels_builtin_registered(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    yticklabels_with_runtime(runtime.as_ref(), args)
}

#[cfg(test)]
pub fn yticklabels_builtin(args: Vec<Value>) -> crate::BuiltinResult<Value> {
    yticklabels_with_runtime(
        None,
        crate::builtins::common::test_support::builtin_arguments(args),
    )
}

fn yticklabels_with_runtime(
    runtime: Option<&crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    crate::output_count::validate_fixed_outputs(
        &YTICKLABELS_DESCRIPTOR,
        &YTICKLABELS_ERROR_TOO_MANY_OUTPUTS,
        "yticklabels",
    )?;
    if args.len() == 2
        && args
            .first()
            .is_some_and(crate::builtins::common::validation::value_has_native_integer_class)
    {
        crate::compatibility::ensure_builtin_extension_enabled(
            &YTICKLABELS_INTEGER_AXES_EXTENSION,
            "yticklabels",
        )?;
    } else if args
        .iter()
        .any(crate::builtins::common::validation::value_has_native_integer_class)
    {
        return Err(super::plotting_error(
            "yticklabels",
            "yticklabels: tick labels must be text or categorical values",
        ));
    }
    axis_tick_labels_builtin(runtime, "yticklabels", TickAxis::Y, args)
}

#[cfg(test)]
#[path = "yticklabels_tests.rs"]
mod tests;
