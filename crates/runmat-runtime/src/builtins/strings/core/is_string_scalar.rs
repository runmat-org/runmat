//! Scalar-string predicate; numeric and resident inputs are metadata-only false cases.

use runmat_builtins::{IS_STRING_SCALAR_DESCRIPTOR, IS_STRING_SCALAR_ERROR_TOO_MANY_OUTPUTS};
use runmat_macros::runtime_builtin;
use runmat_value::Value;

use crate::BuiltinResult;

#[runtime_builtin(
    name = "isStringScalar",
    binding_variant = "default",
    builtin_path = "crate::builtins::strings::core::is_string_scalar"
)]
pub(crate) fn is_string_scalar_builtin(value: Value) -> BuiltinResult<Value> {
    crate::output_count::validate_fixed_outputs(
        &IS_STRING_SCALAR_DESCRIPTOR,
        &IS_STRING_SCALAR_ERROR_TOO_MANY_OUTPUTS,
        "isStringScalar",
    )?;
    Ok(Value::Bool(match value {
        Value::String(_) => true,
        Value::StringArray(array) => array.data().len() == 1,
        _ => false,
    }))
}

#[cfg(test)]
mod tests;
