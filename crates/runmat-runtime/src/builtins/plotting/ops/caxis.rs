use runmat_builtins::{CAXIS_DESCRIPTOR, CAXIS_ERROR_TOO_MANY_OUTPUTS};
use runmat_macros::runtime_builtin;
use runmat_value::Value;

use super::op_common::color_limits::apply_color_limits;

#[runtime_builtin(
    name = "caxis",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::caxis"
)]
pub fn caxis_builtin_registered(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    caxis_with_runtime(runtime.as_ref(), args)
}

#[cfg(test)]
pub fn caxis_builtin(args: Vec<Value>) -> crate::BuiltinResult<Value> {
    caxis_with_runtime(
        None,
        crate::builtins::common::test_support::builtin_arguments(args),
    )
}

fn caxis_with_runtime(
    runtime: Option<&crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    crate::output_count::validate_fixed_outputs(
        &CAXIS_DESCRIPTOR,
        &CAXIS_ERROR_TOO_MANY_OUTPUTS,
        "caxis",
    )?;
    apply_color_limits(runtime, "caxis", args)
}

#[cfg(test)]
#[path = "caxis_tests.rs"]
mod tests;
