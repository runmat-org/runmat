//! Complete constructor field snapshots before publishing a value or handle.
use crate::context::RuntimeContext;
use crate::execution::RootedValue;
use crate::object::handle_mutation::{HandleMutationError, SelectedHandleMutation};
use crate::{build_runtime_error, RuntimeError};
use runmat_value::{ObjectInstance, StructValue, Value};

pub(super) fn normalize(
    runtime: Option<&RuntimeContext>,
    default: Value,
    result: Value,
    requested_outputs: usize,
) -> Result<RootedValue, RuntimeError> {
    if requested_outputs != 1 {
        return RootedValue::in_optional_context(result, runtime);
    }
    let value = match result {
        Value::Struct(fields) => match default {
            Value::Object(mut object) => {
                merge(runtime, &mut object, &fields)?;
                Value::Object(object)
            }
            Value::HandleObject(handle) => {
                let selected =
                    SelectedHandleMutation::capture(runtime, &handle).map_err(publication_error)?;
                let mut replacement = selected.original().clone();
                merge(runtime, &mut replacement, &fields)?;
                selected
                    .publish_object(replacement, |_| Ok(()))
                    .map_err(publication_error)?;
                Value::HandleObject(handle)
            }
            _ => Value::Struct(fields),
        },
        value @ (Value::Object(_) | Value::HandleObject(_)) => value,
        Value::ObjectArray(array)
            if matches!(&default, Value::Object(receiver)
            if receiver.class_name() == array.class_name()) =>
        {
            Value::ObjectArray(array)
        }
        _ => default,
    };
    RootedValue::in_optional_context(value, runtime)
}

fn merge(
    runtime: Option<&RuntimeContext>,
    object: &mut ObjectInstance,
    fields: &StructValue,
) -> Result<(), RuntimeError> {
    for (name, _) in fields.fields.iter() {
        crate::object::handle_validity::require_language_property(name)?;
    }
    crate::execution::object::replacement::replace_properties(
        runtime,
        object,
        fields.fields.iter(),
        |message, source| {
            crate::context::host_allocation::host_allocation_runtime_error(
                runtime,
                "RunMat:Constructor:Fields",
                message,
                source,
            )
        },
        |message| {
            build_runtime_error(message)
                .with_identifier("RunMat:Constructor:Fields")
                .build()
        },
    )
}

fn publication_error(error: HandleMutationError) -> RuntimeError {
    match error {
        HandleMutationError::Invalid => {
            build_runtime_error("constructor result handle target is invalid").build()
        }
        HandleMutationError::Changed => {
            build_runtime_error("constructor target changed before publication")
                .with_identifier("RunMat:ConstructorOwnerChanged")
                .build()
        }
        HandleMutationError::Gc(source) => build_runtime_error(format!(
            "constructor result handle target invalid: {source}"
        ))
        .with_source(source)
        .build(),
        HandleMutationError::Runtime(error) => error,
    }
}
