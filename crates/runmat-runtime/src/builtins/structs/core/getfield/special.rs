use super::errors;
use crate::execution::RootedValue;
use crate::object::resolve::exception_property_value;
use crate::BuiltinResult;
use runmat_builtins::{GETFIELD_ERROR_INVALID_HANDLE, GETFIELD_ERROR_MISSING_FIELD};
use runmat_types::ExceptionProperty;
use runmat_value::{Listener, MException, Value};

pub(crate) fn listener_field(listener: &Listener, name: &str) -> BuiltinResult<Value> {
    match name {
        "Enabled" | "enabled" => Ok(Value::Bool(listener.enabled)),
        // MATLAB's default. RunMat does not model the Recursive setting, so
        // the property always reads false.
        "Recursive" | "recursive" => Ok(Value::Bool(false)),
        "Valid" | "valid" => Ok(Value::Bool(listener.valid)),
        "EventName" | "event_name" => Ok(Value::string(listener.event_name.clone())),
        "Callback" | "callback" => read_listener_value(listener, true),
        "Target" | "target" => read_listener_value(listener, false),
        // MATLAB's event.listener keeps its sources in a cell array.
        "Source" | "source" => {
            let target = read_listener_value(listener, false)?;
            runmat_value::CellArray::new(vec![target], 1, 1)
                .map(Value::Cell)
                .map_err(|error| {
                    errors::with_message(
                        format!("getfield: invalid listener source: {error}"),
                        &GETFIELD_ERROR_INVALID_HANDLE,
                    )
                })
        }
        "Id" | "id" => Ok(Value::Int(runmat_value::IntValue::U64(listener.id))),
        other => Err(errors::with_message(
            format!("getfield: unknown field '{}' on listener object", other),
            &GETFIELD_ERROR_MISSING_FIELD,
        )),
    }
}

fn read_listener_value(listener: &Listener, callback: bool) -> BuiltinResult<Value> {
    if !listener.valid {
        return Err(errors::with_message(
            "getfield: listener is invalid or deleted",
            &GETFIELD_ERROR_INVALID_HANDLE,
        ));
    }
    let source = if callback {
        &listener.callback
    } else {
        &listener.target
    };
    runmat_gc::gc_clone_value(source).map_err(|error| {
        errors::with_message(
            format!("getfield: invalid listener value: {error}"),
            &GETFIELD_ERROR_INVALID_HANDLE,
        )
    })
}

pub(super) fn exception_field(
    runtime: Option<&crate::context::RuntimeContext>,
    exception: &MException,
    name: &str,
) -> BuiltinResult<RootedValue> {
    let property = ExceptionProperty::from_name(name).ok_or_else(|| {
        errors::with_message(
            format!("Reference to non-existent field '{}'.", name),
            &GETFIELD_ERROR_MISSING_FIELD,
        )
    })?;
    exception_property_value(runtime, exception, property)
}
