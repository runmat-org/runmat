//! Default property stores after the caller has resolved subsasgn exactly once.
//! Metadata/access admission is shared; value objects return replacements while
//! handle objects publish to their authentic target or invoke an in-place setter.
use super::*;
use crate::object::handle_mutation::{HandleMutationError, SelectedHandleMutation};
use runmat_value::{HandleRef, ObjectInstance};

enum Store {
    Stored,
    Setter,
}

fn admit(
    context: Option<&crate::context::RuntimeContext>,
    obj: &ObjectInstance,
    handle: Option<&HandleRef>,
    field: &str,
    caller: MemberCaller<'_>,
) -> Result<Store, RuntimeError> {
    crate::object::handle_validity::require_language_property(field)?;
    if let Some(layout) = obj.bootstrapped_value_class() {
        let access = crate::class_registry::with_bootstrapped_value_property(
            context,
            layout,
            field,
            |property| property.map(|property| property.set_access.clone()),
        )?;
        return match access {
            Some(runmat_types::MemberAccess::Public) => Ok(Store::Stored),
            Some(_) => Err(mex(
                IDENT_PROPERTY_PRIVATE_ACCESS,
                &format!("Property '{field}' is private"),
            )),
            None => Err(format!(
                "Undefined property '{field}' for class {}",
                obj.class_name()
            )
            .into()),
        };
    }
    if obj.deferred_tall().is_some() {
        return Err(crate::object::protocol::deferred_tall_member_error());
    }
    let selected = crate::class_registry::checked_receiver_projection(obj)?;
    if selected.is_none()
        && crate::builtins::introspection::input_parser::is_read_only_property(obj, field)
    {
        return Err(mex(
            IDENT_PROPERTY_READ_ONLY,
            &format!("{field} is read-only"),
        ));
    }
    if selected.is_none()
        && handle.is_some()
        && crate::builtins::introspection::input_parser::is_setting(obj, field)
    {
        return Ok(Store::Stored);
    }
    // Solver options are value objects. Only slots supplied by the
    // constructor can be changed, and Solver identifies their fixed class.
    if selected.is_none()
        && crate::builtins::math::optim::optimoptions::is_solver_options_class(obj)
    {
        if field == "Solver" {
            return Err(mex(IDENT_PROPERTY_READ_ONLY, "Solver is read-only"));
        }
        return if obj.property(field).is_some() {
            Ok(Store::Stored)
        } else {
            Err(mex(
                "noSuchMethodOrField",
                &format!(
                    "Undefined property '{field}' for class {}",
                    obj.class_name()
                ),
            ))
        };
    }
    let property = match &selected {
        Some(projection) => projection.receiver_property(obj.class_name(), &field.into()),
        None => crate::class_registry::lookup_value_receiver_property(obj, &field.into()),
    };
    if let Some((property, owner)) = property {
        if property.is_static {
            return Err(mex(
                "RunMat:PropertyStaticAccess",
                &format!(
                    "Property '{field}' is static; use classref('{}').{field}",
                    obj.class_name()
                ),
            ));
        }
        if property.is_constant {
            return Err(mex(
                IDENT_PROPERTY_READ_ONLY,
                &format!("Property '{field}' is constant"),
            ));
        }
        if property.set_access == runmat_types::MemberAccess::Immutable {
            let access = caller.protocol_access();
            let in_constructor = match &access.selected_active_owner {
                Some(method) => {
                    method.declaring_class == owner
                        && method.role == runmat_types::ClassMethodRole::Constructor
                }
                None => access.active_method.as_ref().is_some_and(|method| {
                    method.declaring_class == owner
                        && Some(method.method.0.as_str()) == owner.display_name().rsplit('.').next()
                }),
            };
            let same_target = handle.is_none_or(|target| {
                matches!(context.and_then(|ctx| ctx.captured_constructor_receiver()),
                    Some(Value::HandleObject(receiver)) if receiver == target)
            });
            if !in_constructor || !same_target {
                return Err(mex(
                    IDENT_PROPERTY_READ_ONLY,
                    &format!("Property '{field}' can only be set by its constructor"),
                ));
            }
            return Ok(Store::Stored);
        }
        let permitted = match &selected {
            Some(projection) => projection.receiver_member_accessible(
                &owner,
                &property.set_access,
                caller.class().as_ref(),
            ),
            None => access_permitted(&owner, &property.set_access, caller),
        };
        if !permitted && matches!(property.set_access, runmat_types::MemberAccess::Classes(_)) {
            let class = caller.class();
            let scope = class
                .as_ref()
                .map_or("outside a class", |name| name.display_name());
            return Err(mex(
                IDENT_PROPERTY_PRIVATE_ACCESS,
                &format!("SetAccess for '{owner}.{field}' denies assignment from {scope}"),
            ));
        }
        if !permitted {
            return Err(mex(
                IDENT_PROPERTY_PRIVATE_ACCESS,
                &format!("Property '{field}' is private"),
            ));
        }
        let setter =
            runmat_types::MethodName::from(crate::object_property_setter_name(field).as_str());
        let has_setter = match &selected {
            Some(projection) => projection.receiver_declares_method(obj.class_name(), &setter),
            None => crate::class_registry::lookup_method(obj.class_name(), &setter).is_some(),
        };
        if has_setter {
            // The declaring setter writes its own backing slot directly. Other
            // methods, including setters of different properties, still dispatch.
            let access = caller.protocol_access();
            if !property.is_dependent
                && access.caller_class.as_ref() == Some(&owner)
                && access.caller_method.as_ref() == Some(&setter)
            {
                return Ok(Store::Stored);
            }
            return Ok(Store::Setter);
        }
        if property.is_dependent {
            return Err(mex(
                IDENT_PROPERTY_READ_ONLY,
                &format!("Dependent property '{field}' has no set method"),
            ));
        }
        return Ok(Store::Stored);
    }
    let caller_class = caller.class();
    let dynamic_access = match &selected {
        Some(projection) => obj.dynamic_property(field).map(|definition| {
            projection.receiver_member_accessible(
                definition.defining_class.as_identity(),
                &definition.set_access,
                caller_class.as_ref(),
            )
        }),
        None => dynamicprops::dynamic_property_assignment_access(obj, field, caller_class.as_ref()),
    };
    if let Some(permitted) = dynamic_access {
        if !permitted {
            return Err(mex(
                IDENT_PROPERTY_PRIVATE_ACCESS,
                &format!("Property '{field}' is private"),
            ));
        }
        return Ok(Store::Stored);
    }
    if selected.is_some() || crate::class_registry::get_class(obj.class_name()).is_some() {
        Err(format!(
            "Undefined property '{field}' for class {}",
            obj.class_name()
        )
        .into())
    } else {
        Err(format!("Unknown class {}", obj.class_name()).into())
    }
}

pub(super) async fn store_value(
    context: Option<&crate::context::RuntimeContext>,
    mut obj: ObjectInstance,
    field: runmat_value::Utf8Text,
    rhs: Value,
    caller: MemberCaller<'_>,
    on_write: &mut impl FnMut(&Value, &Value),
) -> Result<RootedValue, RuntimeError> {
    if let Value::HandleObject(updated) = &rhs {
        if let Some(view) = crate::class_registry::checked_receiver_projection(&obj)? {
            if let Some((property, owner)) =
                view.receiver_property(obj.class_name(), &field.as_str().into())
            {
                if property.is_static
                    && property.is_constant
                    && caller.writeback
                    && view.receiver_member_accessible(
                        &owner,
                        &property.get_access,
                        caller.class().as_ref(),
                    )
                    && matches!(obj.property(&field), Some(Value::HandleObject(original)) if original == updated)
                {
                    return RootedValue::in_optional_context(Value::Object(obj), context);
                }
            }
        }
    }
    match admit(context, &obj, None, &field, caller)? {
        Store::Setter => {
            let outputs = match context {
                Some(context) => {
                    crate::object::dispatch::call_object_property_setter_with_outputs_in_context(
                        context,
                        Value::Object(obj),
                        &field,
                        rhs,
                        1,
                    )
                    .await
                }
                None => {
                    call_object_property_setter_with_outputs(Value::Object(obj), &field, rhs, 1)
                        .await
                }
            }?;
            require_single_rooted_sequence(outputs)
        }
        Store::Stored => {
            let rhs = crate::builtins::deep_learning::layers::normalize_layer_property_write(
                context, &obj, &field, rhs,
            )
            .await?;
            if let Some(old) = obj.property(&field) {
                on_write(old, &rhs);
            }
            replace_stored_property(context, &mut obj, &field, rhs)?;
            RootedValue::in_optional_context(Value::Object(obj), context)
        }
    }
}

fn invalid_handle() -> RuntimeError {
    mex(
        "RunMat:setfield:InvalidHandle",
        "Invalid or deleted handle object.",
    )
}

fn publication_error(error: HandleMutationError) -> RuntimeError {
    match error {
        HandleMutationError::Invalid | HandleMutationError::Gc(_) => invalid_handle(),
        HandleMutationError::Changed => mex(
            "RunMat:PropertyChanged",
            "Property changed before assignment",
        ),
        HandleMutationError::Runtime(error) => error,
    }
}

pub(super) fn require_valid_handle(handle: &HandleRef) -> Result<(), RuntimeError> {
    if handle.valid {
        Ok(())
    } else {
        Err(invalid_handle())
    }
}

fn target_object<'a>(
    handle: &HandleRef,
    value: &'a Value,
) -> Result<&'a ObjectInstance, RuntimeError> {
    match value {
        Value::Object(obj)
            if handle.valid
                && obj.class_name() == &handle.class_name
                && crate::object_handle_flag_valid(obj) =>
        {
            Ok(obj)
        }
        _ => Err(invalid_handle()),
    }
}

pub(super) fn replace_stored_property(
    context: Option<&crate::context::RuntimeContext>,
    object: &mut ObjectInstance,
    field: &str,
    rhs: Value,
) -> Result<Option<Value>, RuntimeError> {
    let rhs = if crate::builtins::introspection::input_parser::is_setting(object, field) {
        crate::builtins::introspection::input_parser::setting_value(&rhs)?
    } else {
        rhs
    };
    crate::execution::object::replacement::replace_property(
        context,
        object,
        field,
        rhs,
        |message, source| {
            crate::context::host_allocation::host_allocation_runtime_error(
                context,
                "RunMat:PropertyAssignment",
                message,
                source,
            )
        },
        |message| mex("RunMat:PropertyAssignment", &message),
    )
}

pub(super) async fn store_handle(
    context: Option<&crate::context::RuntimeContext>,
    handle: HandleRef,
    field: runmat_value::Utf8Text,
    rhs: Value,
    caller: MemberCaller<'_>,
) -> Result<RootedValue, RuntimeError> {
    if handle
        .class_name
        .is(crate::builtins::introspection::dynamicprops::DYNAMIC_PROPERTY_CLASS)
    {
        let receiver =
            RootedValue::in_optional_context(Value::HandleObject(handle.clone()), context)?;
        // Metadata assignment also edits the owning object's dynamic-property
        // definition. Never hold a mutable GC borrow of the metadata handle
        // while that shared domain owner enters the target object.
        let mut metadata = runmat_gc::gc_with_value(&handle.target, |target| {
            target_object(&handle, target).cloned()
        })
        .map_err(|_| invalid_handle())??;
        if !crate::builtins::introspection::dynamicprops::metadata_assignment(
            context,
            &mut metadata,
            &field,
            rhs,
        )? {
            return Err(invalid_handle());
        }
        let replacement = Value::Object(metadata);
        let old = runmat_gc::gc_with_value_mut(&handle.target, |target| {
            target_object(&handle, target)?;
            runmat_gc::gc_record_handle_write(&handle.target, &replacement);
            Ok::<_, RuntimeError>(std::mem::replace(target, replacement))
        })
        .map_err(|_| invalid_handle())??;
        // Destruction can reenter GC and other owners.
        drop(old);
        return Ok(receiver);
    }
    let (action, events, unchanged) = runmat_gc::gc_with_value(&handle.target, |target| {
        let obj = target_object(&handle, target)?;
        let action = admit(context, obj, Some(&handle), &field, caller)?;
        let events = crate::event_runtime::property_events(obj, &field)?;
        let unchanged = events.abort_set
            && obj.property(&field).is_some_and(|old| {
                crate::builtins::logical::rel::isequal::values_equal(old, &rhs, false)
            });
        Ok::<_, RuntimeError>((action, events, unchanged))
    })
    .map_err(|_| invalid_handle())??;
    if unchanged {
        return RootedValue::in_optional_context(Value::HandleObject(handle), context);
    }
    if events.set_observable {
        // Listeners may mutate the target. Capture its publication state only
        // after PreSet has run, and retain the RHS through callback reentry.
        let _rhs = RootedValue::in_optional_context(rhs.clone(), context)?;
        crate::event_runtime::property_notification(context, &handle, &field, "PreSet").await?;
        require_valid_handle(&handle)?;
    }
    match action {
        Store::Setter => {
            // Existing rooted-sequence owner keeps receiver and RHS managed
            // references live through callback suspension and reentrant GC.
            let roots = crate::execution::RootedValueSequence::new(
                runmat_value::ValueSequence::comma_separated(vec![
                    Value::HandleObject(handle.clone()),
                    rhs.clone(),
                ])
                .map_err(crate::sequence::sequence_error_to_runtime)?,
            )
            .map_err(|error| {
                crate::build_runtime_error(format!(
                    "cannot root property setter arguments: {error}"
                ))
                .build()
            })?;
            // Handle setters have no replacement output. Reentrant changes are
            // already published by their own stores and must never be replaced
            // with a pre-call snapshot (which would also be NaN-unsafe).
            match context {
                Some(context) => {
                    crate::object::dispatch::call_object_property_setter_with_outputs_in_context(
                        context,
                        Value::HandleObject(handle.clone()),
                        &field,
                        rhs,
                        0,
                    )
                    .await?;
                }
                None => {
                    call_object_property_setter_with_outputs(
                        Value::HandleObject(handle.clone()),
                        &field,
                        rhs,
                        0,
                    )
                    .await?;
                }
            }
            runmat_gc::gc_with_value(&handle.target, |target| {
                target_object(&handle, target).map(|_| ())
            })
            .map_err(|_| invalid_handle())??;
            if events.set_observable {
                crate::event_runtime::property_notification(context, &handle, &field, "PostSet")
                    .await?;
            }
            let result = RootedValue::new(Value::HandleObject(handle))
                .map_err(|error| error.into_runtime_error())?;
            drop(roots);
            return Ok(result);
        }
        Store::Stored => {
            let selected =
                SelectedHandleMutation::capture(context, &handle).map_err(publication_error)?;
            if crate::builtins::table::builtins::tall::needs_prepared_store(
                selected.original(),
                &field,
            ) {
                let original = selected.original().clone();
                let (replacement, fence) =
                    crate::builtins::table::builtins::tall::prepare_metadata_store(
                        context, &original, &field, &rhs,
                    )
                    .await?;
                let replacement =
                    RootedValue::in_optional_context(Value::Object(replacement), context)?;
                fence.check()?;
                selected
                    .publish(replacement, |live| {
                        if !matches!(
                            admit(context, live, Some(&handle), &field, caller)?,
                            Store::Stored
                        ) {
                            return Err(mex(
                                "RunMat:PropertyChanged",
                                "Property changed before assignment",
                            ));
                        }
                        Ok(())
                    })
                    .map_err(publication_error)?;
                return RootedValue::in_optional_context(Value::HandleObject(handle), context);
            }
            let rhs = if selected
                .original()
                .is_class(runmat_types::standard::UNIT_TEST_RUNNER)
                && field.as_str() == "PrebuiltFixtures"
            {
                let _scope = context.map(crate::context::RuntimeContext::enter);
                crate::testing::prebuilt_fixture_members(&rhs)?;
                if matches!(&rhs, Value::Tensor(array) if array.is_empty()) {
                    crate::testing::empty_test_fixture_array(context)?.with_owned(|value| value)
                } else {
                    rhs
                }
            } else {
                rhs
            };
            let mut replacement = selected.original().clone();
            replace_stored_property(context, &mut replacement, &field, rhs)?;
            let rewind = crate::builtins::table::builtins::tall::scalar_store_rewinds(
                selected.original(),
                &replacement,
                &field,
            )?;
            selected
                .publish_object(replacement, |live| {
                    if !matches!(
                        admit(context, live, Some(&handle), &field, caller)?,
                        Store::Stored
                    ) {
                        return Err(mex(
                            "RunMat:PropertyChanged",
                            "Property changed before assignment",
                        ));
                    }
                    if rewind {
                        crate::builtins::table::builtins::tall::rewind_read_size_store(
                            context, live,
                        )?;
                    }
                    Ok(())
                })
                .map_err(publication_error)?;
        }
    }
    if events.set_observable {
        crate::event_runtime::property_notification(context, &handle, &field, "PostSet").await?;
    }
    RootedValue::in_optional_context(Value::HandleObject(handle), context)
}
