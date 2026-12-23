use super::*;

pub(super) async fn delete_handles(
    context: Option<&crate::context::RuntimeContext>,
    values: crate::call::FunctionArgumentView<'_>,
) -> BuiltinResult<Value> {
    #[cfg(feature = "plot-core")]
    let mut retirement =
        crate::builtins::plotting::state::callbacks::retire_revoked_values_on_exit(context);
    #[cfg(feature = "plot-core")]
    let mut on_mutation = || retirement.arm();
    #[cfg(not(feature = "plot-core"))]
    let mut on_mutation = || {};
    let mut mutated_last: Option<Value> = None;
    let mut total = 0usize;
    for value in values {
        total += process_handle_value(context, value, &mut mutated_last, &mut on_mutation).await?;
    }
    if total == 1 {
        Ok(mutated_last.unwrap_or(Value::Num(0.0)))
    } else {
        Ok(Value::Num(0.0))
    }
}

#[cfg(feature = "plot-core")]
fn try_delete_line(
    context: Option<&crate::context::RuntimeContext>,
    value: &Value,
) -> BuiltinResult<bool> {
    use crate::builtins::plotting::{
        properties::{map_figure_error, select_graphics_property},
        state::{delete_numeric_object_for_property, NumericDeleteTarget, PropertyMutationTarget},
    };
    if !matches!(value,Value::HandleObject(h) if h.class_name.is(runmat_types::standard::GRAPHICS_LINE))
    {
        return Ok(false);
    }
    let Some(selection) = select_graphics_property(value, "delete")? else {
        return Ok(false);
    };
    let runmat_value::GraphicsReceiverKind::PlotChild { id } = selection.receiver().kind() else {
        return Err(invalid_graphics_handle());
    };
    let target = PropertyMutationTarget::selected(selection).with_runtime(context);
    delete_numeric_object_for_property(&target, NumericDeleteTarget::Child(id))
        .map_err(|e| map_figure_error("delete", e))?;
    Ok(true)
}

async fn process_handle_value(
    context: Option<&crate::context::RuntimeContext>,
    value: &Value,
    mutated_last: &mut Option<Value>,
    on_mutation: &mut impl FnMut(),
) -> BuiltinResult<usize> {
    match value {
        Value::HandleObject(handle) => {
            #[cfg(feature = "plot-core")]
            {
                let deleted =
                    crate::builtins::plotting::state::app_table::try_delete(context, value).await?
                        || crate::builtins::plotting::state::app_axes::try_delete(context, value)
                            .await?
                        || crate::builtins::plotting::state::app_control::try_delete(
                            context, value,
                        )
                        .await?;
                #[cfg(any(test, feature = "app-ui"))]
                let deleted = deleted
                    || crate::builtins::plotting::state::app_menu::try_delete(context, value)
                        .await?;
                if deleted || try_delete_line(context, value)? {
                    let mut invalid = handle.clone();
                    invalid.valid = false;
                    *mutated_last = Some(Value::HandleObject(invalid));
                    return Ok(1);
                }
            }
            let mut method_dispatched = false;
            if let Some((delete_method, _owner)) = crate::class_registry::lookup_method(
                &handle.class_name,
                &runmat_types::MethodName::from("delete"),
            ) {
                // A user delete method may mutate graphics before returning
                // an error. Arm before dispatch, never for cell traversal.
                on_mutation();
                if let Some(result) =
                    crate::user_functions::try_call_semantic_function_by_name_in_context(
                        context,
                        &delete_method.function_name,
                        &[Value::HandleObject(handle.clone())],
                        0,
                    )
                    .await
                {
                    result?;
                    method_dispatched = true;
                } else if runmat_builtins::builtin_function_by_name(&delete_method.function_name)
                    .is_some()
                    && delete_method.function_name != "delete"
                {
                    let arguments = [Value::HandleObject(handle.clone())];
                    match context {
                        Some(runtime) => {
                            crate::call_builtin_async_with_outputs_in_context(
                                runtime,
                                &delete_method.function_name,
                                &arguments,
                                0,
                            )
                            .await?;
                        }
                        None => {
                            crate::call_builtin_async_with_outputs(
                                &delete_method.function_name,
                                &arguments,
                                0,
                            )
                            .await?;
                        }
                    }
                    method_dispatched = true;
                } else {
                    return Err(delete_error_with(
                        &DELETE_ERROR_INVALID_HANDLE,
                        format!(
                            "delete: unresolved handle delete method '{}'",
                            delete_method.function_name
                        ),
                    ));
                }
            }
            if method_dispatched && !crate::is_handle_valid(handle) {
                let mut invalid = handle.clone();
                invalid.valid = false;
                *mutated_last = Some(Value::HandleObject(invalid));
                return Ok(1);
            }
            on_mutation();
            if !crate::set_handle_valid(handle, false) {
                return Err(delete_error_with(
                    &DELETE_ERROR_INVALID_HANDLE,
                    format!(
                        "delete: failed to invalidate handle object '{}'",
                        handle.class_name
                    ),
                ));
            }
            let mut invalid = handle.clone();
            invalid.valid = false;
            *mutated_last = Some(Value::HandleObject(invalid));
            Ok(1)
        }
        Value::Listener(listener) => {
            on_mutation();
            crate::invalidate_listener_registration(listener.id);
            let mut invalid = listener.clone();
            invalid.valid = false;
            invalid.enabled = false;
            *mutated_last = Some(Value::Listener(invalid));
            Ok(1)
        }
        Value::Cell(_) | Value::ObjectArray(_) => {
            let elements = match value {
                Value::Cell(cell) => cell.data(),
                Value::ObjectArray(array) => array.data(),
                _ => unreachable!(),
            };
            let mut total = 0usize;
            for inner in elements {
                total += Box::pin(process_handle_value(
                    context,
                    inner,
                    mutated_last,
                    on_mutation,
                ))
                .await?;
            }
            Ok(total)
        }
        other => Err(delete_error_with(
            &DELETE_ERROR_INVALID_HANDLE,
            format!(
                "delete: unsupported handle input {__vt_other}",
                __vt_other = crate::value_text!(other)
            ),
        )),
    }
}

/// Numbers name graphics objects: `plot`, `line`, `axes` and `figure`
/// return numeric handles. Text and cell arguments name files.
#[cfg(feature = "plot-core")]
pub(super) fn is_numeric_handle_input(value: &Value) -> bool {
    matches!(value, Value::Num(_) | Value::Int(_) | Value::Tensor(_))
}

/// `delete(h)` for numeric graphics handles: each element must be a live
/// graphics object other than the root. Plot children, text, colorbars and
/// Axes leave their Figure; a title, label, legend or ruler leaves its Axes;
/// a Figure closes.
#[cfg(feature = "plot-core")]
pub(super) fn delete_numeric_handles(
    context: Option<&crate::context::RuntimeContext>,
    values: crate::call::FunctionArgumentView<'_>,
) -> BuiltinResult<()> {
    use crate::builtins::plotting::properties::{resolve_plot_handle, PlotHandle};
    use crate::builtins::plotting::state::{
        close_figure_with_builtin, delete_numeric_object_for_property, NumericDeleteTarget,
        PlotChildHandleState, PlotObjectKind, PropertyMutationTarget,
    };
    let mut handles = Vec::new();
    for value in values {
        match value {
            Value::Num(number) => handles.push(*number),
            Value::Tensor(tensor) => {
                handles.extend(crate::builtins::common::tensor::tensor_values_f64(tensor))
            }
            other => handles.push(
                crate::builtins::plotting::op_common::handles::numeric_handle_scalar(other)
                    .ok_or_else(|| invalid_graphics_handle())?,
            ),
        }
    }
    let property = PropertyMutationTarget::alias().with_runtime(context);
    for number in handles {
        let target = match resolve_plot_handle(&Value::Num(number), "delete") {
            Ok(PlotHandle::Figure(handle)) => {
                close_figure_with_builtin("delete", Some(handle))?;
                continue;
            }
            Ok(PlotHandle::Axes(handle, index)) => NumericDeleteTarget::Axes(handle, index),
            Ok(PlotHandle::Ruler(handle, index, kind))
            | Ok(PlotHandle::Text(handle, index, kind)) => {
                NumericDeleteTarget::Decoration(handle, index, kind)
            }
            Ok(PlotHandle::Legend(handle, index)) => {
                NumericDeleteTarget::Decoration(handle, index, PlotObjectKind::Legend)
            }
            Ok(PlotHandle::PlotChild(id, child)) => match *child {
                PlotChildHandleState::Decoration(decoration) => NumericDeleteTarget::Decoration(
                    decoration.figure,
                    decoration.axes,
                    decoration.kind,
                ),
                _ => NumericDeleteTarget::Child(id as u64),
            },
            Ok(PlotHandle::Root) => {
                return Err(delete_error_with(
                    &DELETE_ERROR_INVALID_HANDLE,
                    "delete: the graphics root (0) cannot be deleted",
                ))
            }
            Err(_) => return Err(invalid_graphics_handle()),
        };
        delete_numeric_object_for_property(&property, target).map_err(|error| {
            crate::builtins::plotting::properties::map_figure_error("delete", error)
        })?;
    }
    Ok(())
}

#[cfg(feature = "plot-core")]
fn invalid_graphics_handle() -> RuntimeError {
    delete_error_with(
        &DELETE_ERROR_INVALID_HANDLE,
        "delete: invalid or deleted graphics object",
    )
}

pub(super) fn is_handle_input(value: &Value) -> bool {
    match value {
        Value::HandleObject(_) | Value::Listener(_) => true,
        Value::ObjectArray(a) => {
            (!a.is_empty() || a.class_name().is(runmat_types::standard::GRAPHICS_LINE))
                && a.data().iter().all(is_handle_input)
        }
        Value::Cell(cell) => cell.data().iter().all(|ptr| is_handle_input(ptr)),
        _ => false,
    }
}

pub(super) fn contains_handle_input(value: &Value) -> bool {
    match value {
        Value::HandleObject(_) | Value::Listener(_) => true,
        Value::ObjectArray(a) => a.data().iter().any(contains_handle_input),
        Value::Cell(cell) => cell.data().iter().any(|ptr| contains_handle_input(ptr)),
        _ => false,
    }
}
