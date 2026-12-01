//! `dims(X)` and `extractdata(X)` for dlarray values.
//! https://www.mathworks.com/help/releases/R2026a/deeplearning/ref/dlarray.dims.html
//! https://www.mathworks.com/help/releases/R2026a/deeplearning/ref/dlarray.extractdata.html

use super::*;

fn dlarray_object<'a>(
    value: &'a Value,
    function: &'static str,
) -> BuiltinResult<&'a runmat_value::ObjectInstance> {
    match value {
        Value::Object(object) if object.class_name().is(DLARRAY_CLASS) => Ok(object),
        _ => Err(deep_learning_error(
            function,
            format!("{function}: input must be a dlarray"),
        )),
    }
}

#[runtime_builtin(
    name = "dims",
    binding_variant = "default",
    builtin_path = "crate::builtins::deep_learning::autodiff::array_methods::inspect"
)]
pub(crate) fn dlarray_dims_builtin(input: Value) -> BuiltinResult<Value> {
    const FUNCTION: &str = "dims";
    crate::builtins::deep_learning::errors::admit_single_output(
        FUNCTION,
        &runmat_builtins::DLARRAY_METHOD_INVALID_INPUT,
    )?;
    let object = dlarray_object(&input, FUNCTION)?;
    let format = match object.properties().get("Format") {
        None => String::new(),
        Some(value) => {
            crate::builtins::deep_learning::scalar_text(value, FUNCTION).unwrap_or_default()
        }
    };
    if format.is_empty() {
        return runmat_value::CharArray::from_unicode_scalars(Vec::new(), 0, 0)
            .map(Value::CharArray)
            .map_err(|error| deep_learning_error(FUNCTION, error));
    }
    Ok(crate::builtins::deep_learning::layer_helpers::character_row(&format))
}

#[runtime_builtin(
    name = "extractdata",
    binding_variant = "default",
    builtin_path = "crate::builtins::deep_learning::autodiff::array_methods::inspect"
)]
pub(crate) fn dlarray_extractdata_builtin(input: Value) -> BuiltinResult<Value> {
    const FUNCTION: &str = "extractdata";
    crate::builtins::deep_learning::errors::admit_single_output(
        FUNCTION,
        &runmat_builtins::DLARRAY_METHOD_INVALID_INPUT,
    )?;
    let object = dlarray_object(&input, FUNCTION)?;
    object
        .properties()
        .get(runmat_builtins::DLARRAY_DATA_PROPERTY)
        .cloned()
        .ok_or_else(|| deep_learning_error(FUNCTION, "extractdata: dlarray has no data"))
}
