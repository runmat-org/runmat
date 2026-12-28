//! Timer-handle method dispatch in MATLAB linear order over scalar, cell, and
//! homogeneous object-array receivers.

use super::*;

pub(super) async fn start_timer_values(
    runtime: &RuntimeContext,
    value: &Value,
    override_delay: Option<std::time::Duration>,
) -> BuiltinResult<()> {
    match value {
        Value::HandleObject(handle) if is_timer_handle(handle) => {
            start_one_timer(runtime, handle.clone(), override_delay).await
        }
        Value::Cell(cell) => {
            for item in cell.iter_column_major() {
                Box::pin(start_timer_values(runtime, item, override_delay)).await?;
            }
            Ok(())
        }
        Value::ObjectArray(array) if array.class_name().is(TIMER_CLASS) => {
            for item in array.data() {
                Box::pin(start_timer_values(runtime, item, override_delay)).await?;
            }
            Ok(())
        }
        other => Err(timer_error(
            &TIMER_ERROR_INVALID_HANDLE,
            format!(
                "timer: expected timer handle, got {__vt_other}",
                __vt_other = crate::value_text!(other)
            ),
        )),
    }
}

pub(super) async fn stop_timer_values(
    runtime: &RuntimeContext,
    value: &Value,
    call_stop: bool,
) -> BuiltinResult<()> {
    match value {
        Value::HandleObject(handle) if is_timer_handle(handle) => {
            stop_one_timer(runtime, handle, call_stop).await
        }
        Value::Cell(cell) => {
            for item in cell.iter_column_major() {
                Box::pin(stop_timer_values(runtime, item, call_stop)).await?;
            }
            Ok(())
        }
        Value::ObjectArray(array) if array.class_name().is(TIMER_CLASS) => {
            for item in array.data() {
                Box::pin(stop_timer_values(runtime, item, call_stop)).await?;
            }
            Ok(())
        }
        other => Err(timer_error(
            &TIMER_ERROR_INVALID_HANDLE,
            format!(
                "timer: expected timer handle, got {__vt_other}",
                __vt_other = crate::value_text!(other)
            ),
        )),
    }
}

pub(super) async fn wait_timer_values(
    runtime: &RuntimeContext,
    value: &Value,
) -> BuiltinResult<()> {
    match value {
        Value::HandleObject(handle) if is_timer_handle(handle) => {
            wait_one_timer(runtime, handle).await
        }
        Value::Cell(cell) => {
            for item in cell.iter_column_major() {
                Box::pin(wait_timer_values(runtime, item)).await?;
            }
            Ok(())
        }
        Value::ObjectArray(array) if array.class_name().is(TIMER_CLASS) => {
            for item in array.data() {
                Box::pin(wait_timer_values(runtime, item)).await?;
            }
            Ok(())
        }
        other => Err(timer_error(
            &TIMER_ERROR_INVALID_HANDLE,
            format!(
                "timer: expected timer handle, got {__vt_other}",
                __vt_other = crate::value_text!(other)
            ),
        )),
    }
}

pub(super) async fn delete_timer_values(
    runtime: &RuntimeContext,
    value: &Value,
) -> BuiltinResult<()> {
    match value {
        Value::HandleObject(handle) if is_timer_handle(handle) => {
            stop_one_timer(runtime, handle, false).await?;
            // Deleted handles may remain in the workspace. They no longer
            // own callbacks, their captured values, or user data.
            let retired = crate::object::handle_validity::retire_with(runtime, handle, |object| {
                let empty = Value::string(String::new());
                let data = Value::Num(0.0);
                crate::execution::object::replacement::replace_properties(
                    Some(runtime),
                    object,
                    [
                        ("TimerFcn", &empty),
                        ("StartFcn", &empty),
                        ("StopFcn", &empty),
                        ("ErrorFcn", &empty),
                        ("UserData", &data),
                    ]
                    .into_iter(),
                    |message, source| {
                        crate::context::host_allocation::host_allocation_runtime_error(
                            Some(runtime),
                            "RunMat:timer:Allocation",
                            message,
                            source,
                        )
                    },
                    |message| timer_error(&TIMER_ERROR_INVALID_PROPERTY, message),
                )
            })?;
            if !retired {
                return Err(timer_error(
                    &TIMER_ERROR_INVALID_HANDLE,
                    "timer: handle changed during deletion",
                ));
            }
            let pending = runtime.timer_session().borrow_mut().delete(handle);
            if let Some(lease) = pending {
                lease.cancel();
            }
            Ok(())
        }
        Value::Cell(cell) => {
            for item in cell.iter_column_major() {
                Box::pin(delete_timer_values(runtime, item)).await?;
            }
            Ok(())
        }
        Value::ObjectArray(array) if array.class_name().is(TIMER_CLASS) => {
            for item in array.data() {
                Box::pin(delete_timer_values(runtime, item)).await?;
            }
            Ok(())
        }
        other => Err(timer_error(
            &TIMER_ERROR_INVALID_HANDLE,
            format!(
                "timer: expected timer handle, got {__vt_other}",
                __vt_other = crate::value_text!(other)
            ),
        )),
    }
}
