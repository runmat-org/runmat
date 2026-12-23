//! The documented `matlab.settings` scalar validators. Each one is an ordinary
//! zero-output validator over the shared class and shape predicates, so a
//! settings ValidationFcn and a direct call use the same checks.
use super::{BuiltinResult, Value};
use runmat_builtins::{
    BuiltinCatalogEntry, BuiltinErrorDescriptor, MUST_BE_INTEGER_SCALAR_SETTING_CATALOG_ENTRY,
    MUST_BE_INTEGER_SCALAR_SETTING_ERROR_OUTPUTS, MUST_BE_LOGICAL_SCALAR_SETTING_CATALOG_ENTRY,
    MUST_BE_LOGICAL_SCALAR_SETTING_ERROR_OUTPUTS, MUST_BE_NUMERIC_SCALAR_SETTING_CATALOG_ENTRY,
    MUST_BE_NUMERIC_SCALAR_SETTING_ERROR_OUTPUTS, MUST_BE_STRING_SCALAR_SETTING_CATALOG_ENTRY,
    MUST_BE_STRING_SCALAR_SETTING_ERROR_OUTPUTS,
};

/// One element, not empty, of any array kind.
fn is_scalar(value: &Value) -> bool {
    super::value_is_scalar_or_empty(value) && !super::value_is_empty(value)
}

fn is_string_scalar(value: &Value) -> bool {
    match value {
        Value::String(_) => true,
        Value::StringArray(strings) => strings.data().len() == 1,
        _ => false,
    }
}

fn is_logical_scalar(value: &Value) -> bool {
    super::value_has_logical_class(value) && is_scalar(value)
}

fn is_numeric_scalar(value: &Value) -> bool {
    super::value_is_numeric(value) && is_scalar(value)
}

async fn is_integer_scalar(value: &Value) -> BuiltinResult<bool> {
    if !is_numeric_scalar(value) || !super::value_is_real_async(value).await? {
        return Ok(false);
    }
    super::value_is_integer_async(value).await
}

fn admit(
    entry: &'static BuiltinCatalogEntry,
    outputs: &'static BuiltinErrorDescriptor,
    args: &crate::call::BuiltinArguments,
) -> BuiltinResult<()> {
    super::admission::inputs(entry, outputs, args.view())?;
    super::validate_resident_metadata(&args[0])
}

#[runmat_macros::runtime_builtin(
    name = "matlab.settings.mustBeStringScalar",
    binding_variant = "default",
    builtin_path = "crate::builtins::common::validation::settings_scalar"
)]
fn must_be_string_scalar(args: crate::call::BuiltinArguments) -> BuiltinResult<Value> {
    let entry = &MUST_BE_STRING_SCALAR_SETTING_CATALOG_ENTRY;
    admit(entry, &MUST_BE_STRING_SCALAR_SETTING_ERROR_OUTPUTS, &args)?;
    super::check_validator(entry.identity.name, is_string_scalar(&args[0]))
}

#[runmat_macros::runtime_builtin(
    name = "matlab.settings.mustBeLogicalScalar",
    binding_variant = "default",
    builtin_path = "crate::builtins::common::validation::settings_scalar"
)]
fn must_be_logical_scalar(args: crate::call::BuiltinArguments) -> BuiltinResult<Value> {
    let entry = &MUST_BE_LOGICAL_SCALAR_SETTING_CATALOG_ENTRY;
    admit(entry, &MUST_BE_LOGICAL_SCALAR_SETTING_ERROR_OUTPUTS, &args)?;
    super::check_validator(entry.identity.name, is_logical_scalar(&args[0]))
}

#[runmat_macros::runtime_builtin(
    name = "matlab.settings.mustBeNumericScalar",
    binding_variant = "default",
    builtin_path = "crate::builtins::common::validation::settings_scalar"
)]
fn must_be_numeric_scalar(args: crate::call::BuiltinArguments) -> BuiltinResult<Value> {
    let entry = &MUST_BE_NUMERIC_SCALAR_SETTING_CATALOG_ENTRY;
    admit(entry, &MUST_BE_NUMERIC_SCALAR_SETTING_ERROR_OUTPUTS, &args)?;
    super::check_validator(entry.identity.name, is_numeric_scalar(&args[0]))
}

#[runmat_macros::runtime_builtin(
    name = "matlab.settings.mustBeIntegerScalar",
    binding_variant = "default",
    builtin_path = "crate::builtins::common::validation::settings_scalar"
)]
async fn must_be_integer_scalar(args: crate::call::BuiltinArguments) -> BuiltinResult<Value> {
    let entry = &MUST_BE_INTEGER_SCALAR_SETTING_CATALOG_ENTRY;
    admit(entry, &MUST_BE_INTEGER_SCALAR_SETTING_ERROR_OUTPUTS, &args)?;
    let passed = is_integer_scalar(&args[0]).await?;
    super::check_validator(entry.identity.name, passed)
}

#[cfg(test)]
mod tests;
