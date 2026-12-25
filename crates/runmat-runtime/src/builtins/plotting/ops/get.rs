use runmat_builtins::BuiltinErrorDescriptor;
use runmat_macros::runtime_builtin;
use runmat_value::Value;

use super::properties::{get_properties_async, property_name_text, resolve_plot_handle};
use crate::{build_runtime_error, RuntimeError};
#[cfg(test)]
use runmat_builtins::{GET_DESCRIPTOR, GET_INTEGER_CAPABILITIES};
use runmat_builtins::{
    GET_ERROR_INTERNAL, GET_ERROR_INVALID_ARGUMENT, GET_INTEGER_HANDLE_ALIAS_EXTENSION,
};

const BUILTIN_NAME: &str = "get";

fn get_error_with_detail(
    error: &'static BuiltinErrorDescriptor,
    detail: impl AsRef<str>,
) -> RuntimeError {
    let mut builder = build_runtime_error(format!("{}: {}", error.message, detail.as_ref()))
        .with_builtin(BUILTIN_NAME);
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

fn map_get_error(err: RuntimeError) -> RuntimeError {
    if err.identifier().is_some() {
        return err;
    }
    let span = err.span;
    let retry = err.gpu_gather_retry();
    let descriptor = if crate::builtins::plotting::error::plot_data_export_failure(&err) {
        &GET_ERROR_INTERNAL
    } else {
        &GET_ERROR_INVALID_ARGUMENT
    };
    let mut builder = build_runtime_error(format!("{}: {}", descriptor.message, err.message))
        .with_builtin(BUILTIN_NAME)
        .with_gpu_gather_retry(retry)
        .with_source(err);
    if let Some(identifier) = descriptor.identifier {
        builder = builder.with_identifier(identifier);
    }
    if let Some(span) = span {
        builder = builder.with_span(span);
    }
    builder.build()
}

#[runtime_builtin(
    name = "get",
    binding_variant = "default",
    builtin_path = "crate::builtins::plotting::get"
)]
pub async fn get_builtin_async(args: crate::call::BuiltinArguments) -> crate::BuiltinResult<Value> {
    if args.is_empty() || args.len() > 2 {
        return Err(get_error_with_detail(
            &GET_ERROR_INVALID_ARGUMENT,
            "expected a plotting handle and an optional property name",
        ));
    }
    if let Some(handles) = super::op_common::handles::numeric_handle_vector(&args[0]) {
        return get_each_handle(handles, args.get(1).cloned()).await;
    }
    let typed_integer_alias = is_typed_integer_handle_alias(&args[0]);
    if typed_integer_alias {
        crate::compatibility::ensure_builtin_extension_enabled(
            &GET_INTEGER_HANDLE_ALIAS_EXTENSION,
            BUILTIN_NAME,
        )?;
    }
    let handle_arg = if typed_integer_alias {
        Value::Num(
            super::op_common::handles::numeric_handle_scalar(&args[0]).ok_or_else(|| {
                get_error_with_detail(
                    &GET_ERROR_INVALID_ARGUMENT,
                    "typed-integer graphics alias must be exactly representable",
                )
            })?,
        )
    } else {
        args[0].clone()
    };
    let property = args
        .get(1)
        .map(|value| property_name_text(value, BUILTIN_NAME).map_err(map_get_error))
        .transpose()?;
    if let Some(value) =
        super::zoom::get_zoom_object_property(&handle_arg, property.as_deref(), BUILTIN_NAME)?
    {
        return Ok(value);
    }
    if let Some(value) =
        super::pan::get_pan_object_property(&handle_arg, property.as_deref(), BUILTIN_NAME)?
    {
        return Ok(value);
    }
    if let Some(value) = super::datacursormode::get_data_cursor_object_property(
        &handle_arg,
        property.as_deref(),
        BUILTIN_NAME,
    )? {
        return Ok(value);
    }
    if let Some(value) =
        super::properties::get_receiver_properties(&handle_arg, property.as_deref(), BUILTIN_NAME)
            .await
            .map_err(map_get_error)?
    {
        return Ok(value);
    }
    let handle = resolve_plot_handle(&handle_arg, BUILTIN_NAME).map_err(map_get_error)?;
    get_properties_async(handle, property.as_deref(), BUILTIN_NAME)
        .await
        .map_err(map_get_error)
}

/// `get(H, name)` on an array of handles returns an n-by-1 cell with one value per
/// handle; `get(H)` returns an n-by-1 struct array (a cell when the objects have
/// different property sets).
async fn get_each_handle(
    handles: Vec<f64>,
    property: Option<Value>,
) -> crate::BuiltinResult<Value> {
    let count = handles.len();
    let mut values = Vec::with_capacity(count);
    for handle in handles {
        let mut call = vec![Value::Num(handle)];
        call.extend(property.clone());
        let arguments = crate::call::BuiltinArguments::from_borrowed(&call, None)?;
        values.push(Box::pin(get_builtin_async(arguments)).await?);
    }
    if property.is_none() {
        let structs: Option<Vec<runmat_value::StructValue>> = values
            .iter()
            .map(|value| match value {
                Value::Struct(fields) => Some(fields.clone()),
                _ => None,
            })
            .collect();
        if let Some(structs) = structs {
            if let Ok(array) = runmat_value::StructArray::new(structs, vec![count, 1]) {
                return Ok(Value::StructArray(array));
            }
        }
    }
    runmat_value::CellArray::new(values, count, 1)
        .map(Value::Cell)
        .map_err(|error| get_error_with_detail(&GET_ERROR_INVALID_ARGUMENT, &error))
}

#[cfg(test)]
pub fn get_builtin(args: Vec<Value>) -> crate::BuiltinResult<Value> {
    futures::executor::block_on(get_builtin_async(
        crate::builtins::common::test_support::builtin_arguments(args),
    ))
}

fn is_typed_integer_handle_alias(value: &Value) -> bool {
    matches!(value, Value::Int(_))
        || matches!(value, Value::Tensor(tensor) if tensor.integer_storage().is_some())
}

#[cfg(test)]
#[path = "get_tests.rs"]
mod tests;
