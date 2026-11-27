//! Concatenation of datetime and calendarDuration arrays
//! (www.mathworks.com/help/matlab/ref/datetime.html and
//! www.mathworks.com/help/matlab/ref/calendarduration.html, "Combine" forms
//! `[t1; t2]` and `[d1, d2]`).
//!
//! Each class concatenates through its numeric backing: the serial dates of
//! a datetime array, and the month and day components of a calendarDuration
//! array. The backing goes through the ordinary numeric concatenation, so
//! dimension checks and empty operands behave as for numbers. A datetime
//! result keeps the first operand's Format. `[]` operands are skipped.

use super::*;
use crate::builtins::datetime::{
    calendar_duration_object_from_tensors, calendar_duration_tensors_from_value,
    datetime_format_from_value, datetime_object_from_serial_tensor, is_calendar_duration_object,
    is_datetime_object, is_zoned_datetime, serials_from_datetime_value,
};

fn is_empty_placeholder(value: &Value) -> bool {
    matches!(value, Value::Tensor(tensor) if tensor.is_empty())
}

pub(super) fn is_temporal_operand(value: &Value) -> bool {
    is_datetime_object(value) || is_calendar_duration_object(value)
}

pub(super) fn concatenate(
    dim_zero: usize,
    inputs: BuiltinArguments,
    like: &LikeSpec,
    context: Option<&crate::context::RuntimeContext>,
) -> BuiltinResult<Value> {
    let operands: Vec<&Value> = inputs
        .iter()
        .filter(|value| !is_empty_placeholder(value))
        .collect();
    if operands.iter().all(|value| is_datetime_object(value)) {
        let mut serials = Vec::with_capacity(operands.len());
        for value in &operands {
            if is_zoned_datetime(value)? {
                return Err(cat_err(
                    "cat: concatenating datetime arrays with a TimeZone is not supported",
                ));
            }
            serials.push(Value::Tensor(serials_from_datetime_value(value)?));
        }
        let format = datetime_format_from_value(operands[0])?;
        let serials = BuiltinArguments::from_borrowed(&serials, None)?;
        let Value::Tensor(joined) = cat_host_values(dim_zero, serials, like, context)? else {
            return Err(cat_err("cat: datetime serial dates did not concatenate"));
        };
        return datetime_object_from_serial_tensor(context, joined, format);
    }
    if operands
        .iter()
        .all(|value| is_calendar_duration_object(value))
    {
        let mut months = Vec::with_capacity(operands.len());
        let mut days = Vec::with_capacity(operands.len());
        for value in &operands {
            let (month, day) = calendar_duration_tensors_from_value(value)?;
            months.push(Value::Tensor(month));
            days.push(Value::Tensor(day));
        }
        let months = BuiltinArguments::from_borrowed(&months, None)?;
        let days = BuiltinArguments::from_borrowed(&days, None)?;
        let (Value::Tensor(months), Value::Tensor(days)) = (
            cat_host_values(dim_zero, months, like, context)?,
            cat_host_values(dim_zero, days, like, context)?,
        ) else {
            return Err(cat_err(
                "cat: calendarDuration components did not concatenate",
            ));
        };
        return calendar_duration_object_from_tensors(context, months, days);
    }
    Err(cat_err(
        "cat: datetime and calendarDuration arrays concatenate only with arrays of the same class",
    ))
}
