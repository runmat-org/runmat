use super::*;

/// `abs(d)` of a duration array is the duration of each element's magnitude,
/// in the input's display format.
pub(super) fn abs_duration(object: &runmat_value::ObjectInstance) -> BuiltinResult<Value> {
    let property = runmat_builtins::DURATION_DAYS_PROPERTY;
    let days = match object.property(property) {
        Some(Value::Num(days)) => Value::Num(days.abs()),
        Some(Value::Tensor(days)) if days.integer_storage().is_none() => {
            Value::Tensor(host::abs_tensor(days.clone())?)
        }
        _ => {
            return Err(OPERATION.error(
                &ABS_ERROR_INVALID_INPUT,
                "duration input requires real floating storage",
            ))
        }
    };
    let runtime = crate::context::legacy::active();
    let mut output = object.clone();
    crate::execution::object::replacement::replace_properties(
        runtime.as_ref(),
        &mut output,
        std::iter::once((property, &days)),
        |message, cause| {
            crate::context::host_allocation::host_allocation_runtime_error(
                runtime.as_ref(),
                "RunMat:abs:AllocationFailed",
                message,
                cause,
            )
        },
        |message| OPERATION.error(&ABS_ERROR_INTERNAL, message),
    )?;
    Ok(Value::Object(output))
}
