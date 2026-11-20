use super::assignment::assign_into_value;
use super::errors;
use super::object::ensure_object_family_enabled;
use crate::builtins::structs::core::field_path::FieldStep;
use crate::execution::RootedValue;
use crate::object::handle_mutation::{HandleMutationError, SelectedHandleMutation};
use crate::BuiltinResult;
use runmat_builtins::{
    SETFIELD_ERROR_INVALID_HANDLE, SETFIELD_ERROR_NON_STRUCT_ASSIGNMENT,
    SETFIELD_ERROR_OBJECT_PROPERTY,
};
use runmat_value::{HandleRef, Value};

pub(super) async fn assign_into_handle(
    runtime: Option<&crate::context::RuntimeContext>,
    handle: HandleRef,
    steps: &[FieldStep],
    rhs: Value,
) -> BuiltinResult<RootedValue> {
    let _receiver_root =
        super::super::construction::input(runtime, &Value::HandleObject(handle.clone()))?;
    let _rhs_root = super::super::construction::input(runtime, &rhs)?;
    ensure_object_family_enabled()?;
    if steps.is_empty() {
        return Err(errors::with_message(
            "setfield: expected at least one field name when assigning into a handle",
            &SETFIELD_ERROR_NON_STRUCT_ASSIGNMENT,
        ));
    }
    let map_error = |error| match error {
        HandleMutationError::Invalid => invalid_handle(&handle, None),
        HandleMutationError::Gc(error) => invalid_handle(&handle, Some(error.to_string())),
        HandleMutationError::Changed => errors::with_message(
            "setfield: handle target changed during asynchronous assignment",
            &SETFIELD_ERROR_OBJECT_PROPERTY,
        ),
        HandleMutationError::Runtime(error) => error,
    };
    let selected = SelectedHandleMutation::capture(runtime, &handle).map_err(map_error)?;
    let updated = assign_into_value(
        runtime,
        Value::Object(selected.original().clone()),
        steps,
        rhs,
    )
    .await?;
    selected.publish(updated, |_| Ok(())).map_err(map_error)?;
    super::super::construction::root(runtime, Value::HandleObject(handle))
}

fn invalid_handle(handle: &HandleRef, detail: Option<String>) -> crate::RuntimeError {
    let message = detail.map_or_else(
        || format!("Invalid or deleted handle object '{}'.", handle.class_name),
        |detail| format!("setfield: invalid handle target: {detail}"),
    );
    errors::with_message(message, &SETFIELD_ERROR_INVALID_HANDLE)
}
