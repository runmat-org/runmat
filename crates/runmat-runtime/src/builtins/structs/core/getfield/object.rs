mod property;

fn can_read(
    frame: Option<&crate::object::protocol::ObjectAccessContext>,
    runtime: Option<&crate::context::RuntimeContext>,
    projection: Option<&crate::class_registry::SelectedReceiverView>,
    owner: &runmat_types::ClassIdentity,
    access: &runmat_types::MemberAccess,
) -> bool {
    let check = |caller: Option<&runmat_types::ClassIdentity>| match projection {
        Some(view) => view.receiver_member_accessible(owner, access, caller),
        None => crate::call::closures::method_access_permitted_for_class(owner, access, caller),
    };
    // An explicit caller frame also represents a free function when its
    // class is absent. Never inherit an outer method's access in that case.
    if let Some(frame) = frame {
        return check(frame.caller_class.as_ref());
    }
    match runtime {
        Some(runtime) => crate::dispatcher::with_selected_class_access(runtime, check),
        None => check(crate::dispatcher::class_access_context().as_deref()),
    }
}

use super::errors;
use crate::execution::{RootedValue, RootedValueLease};
use crate::BuiltinResult;
use runmat_builtins::{
    GETFIELD_ERROR_INVALID_HANDLE, GETFIELD_ERROR_MISSING_FIELD,
    GETFIELD_ERROR_NON_STRUCT_REFERENCE, GETFIELD_OBJECT_FAMILY_EXTENSION,
};
use runmat_value::{HandleRef, StructValue, Value};

#[async_recursion::async_recursion(?Send)]
pub(super) async fn get_field_value(
    runtime: Option<&crate::context::RuntimeContext>,
    value: Value,
    name: &str,
    enforce_public_builtin_extension: bool,
    frame: Option<&crate::object::protocol::ObjectAccessContext>,
) -> BuiltinResult<RootedValue> {
    let _input_root = RootedValueLease::for_values(std::iter::once(&value))
        .map_err(|error| error.into_runtime_error())?;
    if enforce_public_builtin_extension
        && matches!(
            &value,
            Value::Object(_) | Value::HandleObject(_) | Value::Listener(_) | Value::MException(_)
        )
    {
        crate::compatibility::ensure_builtin_extension_enabled(
            &GETFIELD_OBJECT_FAMILY_EXTENSION,
            errors::BUILTIN_NAME,
        )?;
    }
    match value {
        Value::Struct(st) => get_struct_field(&st, name),
        Value::Object(obj) => property::get_object_field(runtime, &obj, name, None, frame).await,
        Value::HandleObject(handle) => {
            get_handle_field(
                runtime,
                &handle,
                name,
                enforce_public_builtin_extension,
                frame,
            )
            .await
        }
        Value::Listener(listener) => {
            RootedValue::new(super::special::listener_field(&listener, name)?)
                .map_err(|error| error.into_runtime_error())
        }
        Value::MException(ex) => super::special::exception_field(runtime, &ex, name),
        Value::StructArray(array) => {
            if array.is_empty() {
                return Err(errors::with_message(
                    "Struct contents reference from an empty struct array.",
                    &GETFIELD_ERROR_NON_STRUCT_REFERENCE,
                ));
            }
            RootedValue::new(
                array
                    .get_linear(0)
                    .and_then(|element| element.fields.get(name))
                    .cloned()
                    .ok_or_else(|| errors::from_descriptor(&GETFIELD_ERROR_MISSING_FIELD))?,
            )
            .map_err(|error| error.into_runtime_error())
        }
        _ => Err(errors::from_descriptor(
            &GETFIELD_ERROR_NON_STRUCT_REFERENCE,
        )),
    }
}

fn get_struct_field(struct_value: &StructValue, name: &str) -> BuiltinResult<RootedValue> {
    RootedValue::new(struct_value.fields.get(name).cloned().ok_or_else(|| {
        errors::with_message(
            format!("Reference to non-existent field '{}'.", name),
            &GETFIELD_ERROR_MISSING_FIELD,
        )
    })?)
    .map_err(|error| error.into_runtime_error())
}

#[async_recursion::async_recursion(?Send)]
async fn get_handle_field(
    runtime: Option<&crate::context::RuntimeContext>,
    handle: &HandleRef,
    name: &str,
    enforce_public_builtin_extension: bool,
    frame: Option<&crate::object::protocol::ObjectAccessContext>,
) -> BuiltinResult<RootedValue> {
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(runtime) =
        runtime.filter(|_| handle.class_name == runmat_types::standard::MATLAB_PROJECT)
    {
        return RootedValue::in_context(
            runtime.read_matlab_project_inspection_member(handle, name)?,
            runtime,
        );
    }
    if !crate::is_handle_valid(handle) {
        return Err(errors::with_message(
            format!("Invalid or deleted handle object '{}'.", handle.class_name),
            &GETFIELD_ERROR_INVALID_HANDLE,
        ));
    }
    let target = runmat_gc::gc_clone_value(&handle.target).map_err(|error| {
        errors::with_message(
            format!("getfield: invalid handle target: {error}"),
            &GETFIELD_ERROR_INVALID_HANDLE,
        )
    })?;
    match target {
        // Metadata and stored fields belong to the target, but a dependent
        // getter must receive the original issued handle, not its value-object
        // backing. The caller's root lease retains that identity while awaited.
        Value::Object(obj) => {
            let events = crate::event_runtime::property_events(&obj, name)?;
            if !events.get_observable {
                return property::get_object_field(runtime, &obj, name, Some(handle), frame).await;
            }
            let accessible = if let Some(projection) =
                crate::class_registry::checked_receiver_projection(&obj)?
            {
                projection
                    .receiver_property(obj.class_name(), &name.into())
                    .is_some_and(|(p, owner)| {
                        !p.is_static
                            && can_read(frame, runtime, Some(&projection), &owner, &p.get_access)
                    })
            } else {
                crate::class_registry::lookup_property(obj.class_name(), &name.into()).is_some_and(
                    |(p, owner)| {
                        !p.is_static && can_read(frame, runtime, None, &owner, &p.get_access)
                    },
                )
            };
            if !accessible && !obj.has_dynamic_property(name) {
                return property::get_object_field(runtime, &obj, name, Some(handle), frame).await;
            }
            if obj.has_dynamic_property(name) {
                crate::builtins::introspection::dynamicprops::dynamic_property_read(&obj, name)?;
            }
            crate::event_runtime::property_notification(runtime, handle, name, "PreGet").await?;
            // A PreGet callback may replace the stored value or delete the handle.
            let current = runmat_gc::gc_clone_value(&handle.target).ok();
            let Some(Value::Object(current)) = current.filter(|_| crate::is_handle_valid(handle))
            else {
                return Err(errors::with_message(
                    "Invalid handle after PreGet",
                    &GETFIELD_ERROR_INVALID_HANDLE,
                ));
            };
            let result =
                property::get_object_field(runtime, &current, name, Some(handle), frame).await?;
            crate::event_runtime::property_notification(runtime, handle, name, "PostGet").await?;
            Ok(result)
        }
        target => {
            get_field_value(
                runtime,
                target,
                name,
                enforce_public_builtin_extension,
                frame,
            )
            .await
        }
    }
}
