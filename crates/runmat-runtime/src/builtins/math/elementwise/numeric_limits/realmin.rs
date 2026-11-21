use runmat_macros::runtime_builtin;
use runmat_value::Value;

use crate::BuiltinResult;

#[runtime_builtin(
    name = "realmin",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::math::elementwise::numeric_limits::realmin"
)]
pub(super) fn realmin_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    arguments: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    crate::output_count::validate_fixed_outputs(
        runmat_builtins::REALMIN_CATALOG_ENTRY.descriptor,
        &runmat_builtins::NUMERIC_LIMIT_ERROR_INVALID_SYNTAX,
        "realmin",
    )?;
    super::execute::run(
        arguments,
        super::operation::LimitOperation::REALMIN,
        runtime.as_ref(),
    )
}
