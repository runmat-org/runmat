//! Existing scalar-or-exact host calendar kernel, fenced by selected Runtime authority.
use super::super::capabilities::{BUILTIN_NAME, DATETIME_CLASS};
use super::super::*;
use runmat_builtins::DatetimeBinaryOperation;
use runmat_value::zoned_datetime::ZonedArray;
use std::cmp::Ordering;
#[cfg(test)]
#[path = "binary/tests.rs"]
mod tests;

pub(super) fn execute(
    runtime: Option<&crate::context::RuntimeContext>,
    args: crate::call::FunctionArgumentView<'_>,
    operation: DatetimeBinaryOperation,
) -> crate::BuiltinResult<Value> {
    let _scope = runtime.map(|runtime| runtime.enter());
    crate::output_count::validate_fixed_outputs(
        operation.catalog_entry().descriptor,
        operation.output_error(),
        operation.name(),
    )
    .map_err(|error| terminal(error, operation))?;
    if args.len() != 2 {
        return Err(terminal(
            crate::runtime_descriptor_error_with_detail(
                operation.name(),
                operation.argument_error(),
                "expected datetime receiver and RHS",
            ),
            operation,
        ));
    }
    let work = allocation::UnboundedCalendarWork::admit(runtime, operation.name())
        .map_err(|error| terminal(error, operation))?;
    let result = (|| {
        if args
            .iter()
            .any(|value| matches!(value, Value::GpuTensor(_)))
        {
            return Err(crate::runtime_descriptor_error_with_detail(
                operation.name(),
                &runmat_builtins::DATETIME_OPERATOR_ERROR_INVALID_INPUT,
                "resident operands are not admitted and are not gathered",
            ));
        }
        let lhs = &args[0];
        let rhs = &args[1];
        match operation {
            DatetimeBinaryOperation::Plus => plus(runtime, lhs, rhs),
            DatetimeBinaryOperation::Minus => minus(runtime, lhs, rhs),
            _ => compare(runtime, lhs, rhs, operation),
        }
    })();
    work.finish(result.map_err(|error| terminal(error, operation)))
        .map_err(|error| terminal(error, operation))
}
pub(super) fn terminal(
    mut error: crate::RuntimeError,
    operation: DatetimeBinaryOperation,
) -> crate::RuntimeError {
    error.gpu_gather_retry = crate::GpuGatherRetry::Never;
    error.context.builtin = Some(operation.name().into());
    if error.identifier.is_none() {
        error.identifier = runmat_builtins::DATETIME_OPERATOR_ERROR_INVALID_INPUT
            .identifier
            .map(Into::into);
    }
    error
}

fn datetime_binary_serials(
    runtime: Option<&crate::context::RuntimeContext>,
    lhs: &Value,
    rhs: &Value,
    context: &str,
) -> BuiltinResult<(Tensor, Tensor, Vec<usize>)> {
    let lhs_serials = serials_from_datetime_value(lhs)?;
    let rhs_serials = match rhs {
        Value::Object(obj) if obj.is_class(DATETIME_CLASS) => serial_tensor_for_object(obj)?,
        Value::CharArray(_) | Value::String(_) | Value::StringArray(_) => {
 let (serials, shape, _) = parse_text_input_with_runtime(rhs, None, runtime)?;
 Tensor::new(serials,shape).map_err(datetime_error)?
 }
 _ => return Err(datetime_error("datetime comparisons require another datetime or date text. Convert serial numbers with datetime(value, 'ConvertFrom', 'datenum').")),
    };
    let (left, right, shape) =
        tensor::binary_numeric_tensors(&lhs_serials, &rhs_serials, context, BUILTIN_NAME)?;
    let left_tensor = Tensor::new(left, shape.clone())
        .map_err(|err| datetime_error(format!("{context}: {err}")))?;
    let right_tensor = Tensor::new(right, shape.clone())
        .map_err(|err| datetime_error(format!("{context}: {err}")))?;
    Ok((left_tensor, right_tensor, shape))
}

fn compare(
    runtime: Option<&crate::context::RuntimeContext>,
    lhs: &Value,
    rhs: &Value,
    operation: DatetimeBinaryOperation,
) -> BuiltinResult<Value> {
    fn zoned(value: &Value) -> BuiltinResult<Option<ZonedArray<'_>>> {
        match value {
            Value::Object(object) => ZonedArray::from_object(object).map_err(datetime_error),
            _ => Ok(None),
        }
    }
    match (zoned(lhs)?, zoned(rhs)?) {
        (Some(lhs), Some(rhs)) => return compare_zoned(lhs, rhs, operation),
        (Some(_), None) | (None, Some(_)) => {
            return Err(datetime_error(
                "cannot compare zoned datetime with an unzoned operand",
            ));
        }
        (None, None) => {}
    }
    let (left, right, shape) = datetime_binary_serials(runtime, lhs, rhs, operation.method())?;
    let left_values = tensor::tensor_values_f64_cow(&left);
    let right_values = tensor::tensor_values_f64_cow(&right);
    let out = left_values
        .iter()
        .zip(right_values.iter())
        .map(|(&left, &right)| match operation {
            DatetimeBinaryOperation::Eq => super::calendar_component_equal(left, right),
            DatetimeBinaryOperation::Ne => !super::calendar_component_equal(left, right),
            DatetimeBinaryOperation::Lt => left < right,
            DatetimeBinaryOperation::Le => left <= right,
            DatetimeBinaryOperation::Gt => left > right,
            DatetimeBinaryOperation::Ge => left >= right,
            _ => unreachable!("only comparison operations enter comparison kernel"),
        })
        .collect();
    logical_or_scalar(out, shape)
}

fn compare_zoned(
    lhs: ZonedArray<'_>,
    rhs: ZonedArray<'_>,
    operation: DatetimeBinaryOperation,
) -> BuiltinResult<Value> {
    let (count, shape) = match (lhs.len(), rhs.len()) {
        (1, 1) => (1, &[1, 1][..]),
        (1, len) => (len, rhs.shape()),
        (len, 1) => (len, lhs.shape()),
        (left, right) if left == right && lhs.shape() == rhs.shape() => (left, lhs.shape()),
        _ => {
            return Err(datetime_error(
                "datetime operands must be scalar or have matching sizes",
            ))
        }
    };
    let mut output = Vec::with_capacity(count);
    for index in 0..count {
        let left = lhs
            .at(if lhs.len() == 1 { 0 } else { index })
            .map_err(datetime_error)?;
        let right = rhs
            .at(if rhs.len() == 1 { 0 } else { index })
            .map_err(datetime_error)?;
        let ordering = left.zip(right).map(|(left, right)| left.cmp(&right));
        let matches = match operation {
            DatetimeBinaryOperation::Eq => ordering == Some(Ordering::Equal),
            DatetimeBinaryOperation::Ne => ordering != Some(Ordering::Equal),
            DatetimeBinaryOperation::Lt => ordering == Some(Ordering::Less),
            DatetimeBinaryOperation::Le => {
                matches!(ordering, Some(Ordering::Less | Ordering::Equal))
            }
            DatetimeBinaryOperation::Gt => ordering == Some(Ordering::Greater),
            DatetimeBinaryOperation::Ge => {
                matches!(ordering, Some(Ordering::Greater | Ordering::Equal))
            }
            _ => unreachable!("only comparison operations enter comparison kernel"),
        };
        output.push(u8::from(matches));
    }
    if count == 1 {
        Ok(Value::Bool(output[0] != 0))
    } else {
        runmat_value::LogicalArray::new(output, shape.to_vec())
            .map(Value::LogicalArray)
            .map_err(datetime_error)
    }
}
fn plus(
    runtime: Option<&crate::context::RuntimeContext>,
    lhs: &Value,
    rhs: &Value,
) -> crate::BuiltinResult<Value> {
    let lhs_serials = serials_from_datetime_value(lhs)?;
    if is_calendar_duration_object(rhs) {
        let interval = Interval::read(rhs)?;
        let days = interval.serial_days()?;
        let months = interval.months;
        let (serials, shape) = apply_calendar_duration_to_serials(
            &lhs_serials,
            &months,
            &days,
            interval.method,
            1.0,
            "plus",
        )?;
        return datetime_object_from_serials(
            runtime,
            serials,
            shape,
            datetime_format_from_value(lhs)?,
        );
    }
    let rhs_numeric = if crate::builtins::duration::is_duration_object(rhs) {
        crate::builtins::duration::duration_tensor_from_duration_value(rhs)?
    } else {
        serial_tensor_from_value(rhs.clone(), "plus")?
    };
    let (left, right, shape) =
        tensor::binary_numeric_tensors(&lhs_serials, &rhs_numeric, "plus", BUILTIN_NAME)?;
    let serials = left
        .iter()
        .zip(right.iter())
        .map(|(a, b)| runmat_value::zoned_datetime::shift_civil_days(*a, *b))
        .collect::<Vec<_>>();
    datetime_object_from_serials(runtime, serials, shape, datetime_format_from_value(lhs)?)
}
fn minus(
    runtime: Option<&crate::context::RuntimeContext>,
    lhs: &Value,
    rhs: &Value,
) -> crate::BuiltinResult<Value> {
    let lhs_serials = serials_from_datetime_value(lhs)?;
    match rhs {
        _ if is_calendar_duration_object(rhs) => {
            let interval = Interval::read(rhs)?;
            let days = interval.serial_days()?;
            let months = interval.months;
            let (serials, shape) = apply_calendar_duration_to_serials(
                &lhs_serials,
                &months,
                &days,
                interval.method,
                -1.0,
                "minus",
            )?;
            datetime_object_from_serials(runtime, serials, shape, datetime_format_from_value(lhs)?)
        }
        _ if crate::builtins::duration::is_duration_object(rhs) => {
            let rhs_days = crate::builtins::duration::duration_tensor_from_duration_value(rhs)?;
            let (left, right, shape) =
                tensor::binary_numeric_tensors(&lhs_serials, &rhs_days, "minus", BUILTIN_NAME)?;
            let serials = left
                .iter()
                .zip(right.iter())
                .map(|(a, b)| runmat_value::zoned_datetime::shift_civil_days(*a, -*b))
                .collect::<Vec<_>>();
            datetime_object_from_serials(runtime, serials, shape, datetime_format_from_value(lhs)?)
        }
        Value::Object(obj) if obj.is_class(DATETIME_CLASS) => {
            let rhs_serials = serial_tensor_for_object(obj)?;
            let (left, right, shape) =
                tensor::binary_numeric_tensors(&lhs_serials, &rhs_serials, "minus", BUILTIN_NAME)?;
            let deltas = left
                .iter()
                .zip(right.iter())
                .map(|(a, b)| runmat_value::zoned_datetime::elapsed_civil_days(*a, *b))
                .collect::<Vec<_>>();
            // The elapsed time between two datetimes is a duration, displayed
            // as hh:mm:ss (datetime minus, "Arithmetic Operations" on the
            // datetime page).
            let days = Tensor::new(deltas, shape)
                .map_err(|err| datetime_error(format!("minus: {err}")))?;
            crate::builtins::duration::duration_object_from_days_tensor(
                runtime,
                days,
                crate::builtins::duration::DEFAULT_DURATION_FORMAT,
            )
        }
        _ => {
            let rhs_numeric = serial_tensor_from_value(rhs.clone(), "minus")?;
            let (left, right, shape) =
                tensor::binary_numeric_tensors(&lhs_serials, &rhs_numeric, "minus", BUILTIN_NAME)?;
            let serials = left
                .iter()
                .zip(right.iter())
                .map(|(a, b)| runmat_value::zoned_datetime::shift_civil_days(*a, -*b))
                .collect::<Vec<_>>();
            datetime_object_from_serials(runtime, serials, shape, datetime_format_from_value(lhs)?)
        }
    }
}
