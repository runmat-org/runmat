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
//!
//! Zoned datetime arrays concatenate their instants: the result has the first
//! operand's TimeZone, and the other operands are converted to it, so each
//! element keeps its point in time. Zoned and unzoned arrays do not combine.

use super::*;
use crate::builtins::datetime::{
    datetime_format_from_value, datetime_object_from_serial_tensor,
    datetime_object_from_zoned_instants_shaped, is_calendar_duration_object, is_datetime_object,
    is_zoned_datetime, serials_from_datetime_value, Interval,
};
use runmat_value::zoned_datetime::{PosixInstant, ZonedArray};

fn is_empty_placeholder(value: &Value) -> bool {
    matches!(value, Value::Tensor(tensor) if tensor.is_empty())
}

pub(super) fn is_temporal_operand(value: &Value) -> bool {
    is_datetime_object(value)
        || is_calendar_duration_object(value)
        || crate::builtins::duration::is_duration_object(value)
}

pub(super) async fn concatenate(
    dim_zero: usize,
    inputs: BuiltinArguments,
    like: &LikeSpec,
    context: Option<&crate::context::RuntimeContext>,
) -> BuiltinResult<Value> {
    let operands: Vec<&Value> = inputs
        .iter()
        .filter(|value| !is_empty_placeholder(value))
        .collect();
    use crate::builtins::duration;
    if operands.is_empty() {
        return Err(cat_err("cat: expected a temporal operand"));
    }
    if operands
        .iter()
        .all(|value| duration::is_duration_object(value))
    {
        let format = duration::duration_format_from_value(operands[0])?;
        let days = operands
            .iter()
            .map(|v| duration::duration_tensor_from_duration_value(v).map(Value::Tensor))
            .collect::<BuiltinResult<Vec<_>>>()?;
        let args = BuiltinArguments::from_borrowed(&days, None)?;
        let joined = cat_host_values(dim_zero, args, like, context)?;
        return duration::duration_object_from_days_tensor(
            context,
            crate::builtins::common::tensor::value_into_tensor(joined).map_err(cat_err)?,
            format,
        );
    }
    if operands.iter().all(|value| is_datetime_object(value)) {
        let mut zoned = 0usize;
        for value in &operands {
            if is_zoned_datetime(value)? {
                zoned += 1;
            }
        }
        if zoned == operands.len() && zoned > 0 {
            return concatenate_zoned(dim_zero, &operands, like, context).await;
        }
        if zoned > 0 {
            return Err(cat_err(
                "cat: datetime arrays with a TimeZone and without one cannot be concatenated",
            ));
        }
        let mut serials = Vec::with_capacity(operands.len());
        for value in &operands {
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
        let intervals = operands
            .iter()
            .map(|v| Interval::read(v))
            .collect::<BuiltinResult<Vec<_>>>()?;
        let method = intervals.first().map(|i| i.method).unwrap_or_default();
        if intervals.iter().any(|i| i.method != method) {
            return Err(cat_err("cat: calendar arithmetic methods differ"));
        }
        let concatenate = |values: Vec<Value>| -> BuiltinResult<Tensor> {
            let args = BuiltinArguments::from_borrowed(&values, None)?;
            let Value::Tensor(result) = cat_host_values(dim_zero, args, like, context)? else {
                return Err(cat_err(
                    "cat: calendarDuration components did not concatenate",
                ));
            };
            Ok(result)
        };
        let seconds = if intervals.iter().any(|i| i.seconds.is_some()) {
            let mut values = Vec::with_capacity(intervals.len());
            for i in &intervals {
                values.push(Value::Tensor(match &i.seconds {
                    Some(t) => t.clone(),
                    None => Tensor::new(vec![0.; i.days.len()], i.days.shape().to_vec())
                        .map_err(|e| cat_err(format!("cat: {e}")))?,
                }));
            }
            Some(concatenate(values)?)
        } else {
            None
        };
        let months = concatenate(
            intervals
                .iter()
                .map(|i| Value::Tensor(i.months.clone()))
                .collect(),
        )?;
        let days = concatenate(
            intervals
                .into_iter()
                .map(|i| Value::Tensor(i.days))
                .collect(),
        )?;
        return Interval {
            months,
            days,
            seconds,
            method,
        }
        .publish(context);
    }
    Err(cat_err(
        "cat: datetime and calendarDuration arrays concatenate only with arrays of the same class",
    ))
}

/// Concatenate zoned datetime arrays. Element positions go through the
/// numeric concatenation (so dimension checks match numbers); the instants are
/// then gathered in that order and shown in the first operand's TimeZone.
async fn concatenate_zoned(
    dim_zero: usize,
    operands: &[&Value],
    like: &LikeSpec,
    context: Option<&crate::context::RuntimeContext>,
) -> BuiltinResult<Value> {
    let zone_error = |message: &str| cat_err(format!("cat: {message}"));
    let mut instants: Vec<Option<PosixInstant>> = Vec::new();
    let mut positions = Vec::with_capacity(operands.len());
    let mut zone: Option<String> = None;
    for value in operands {
        let Value::Object(object) = value else {
            return Err(cat_err("cat: expected a datetime array"));
        };
        let array = ZonedArray::from_object(object)
            .map_err(zone_error)?
            .ok_or_else(|| cat_err("cat: expected a datetime array with a TimeZone"))?;
        if zone.is_none() {
            zone = Some(array.zone().to_string());
        }
        let offset = instants.len();
        for index in 0..array.len() {
            instants.push(array.at(index).map_err(zone_error)?);
        }
        let local = (0..array.len())
            .map(|index| (offset + index) as f64)
            .collect();
        positions.push(Value::Tensor(
            Tensor::new(local, array.shape().to_vec())
                .map_err(|err| cat_err(format!("cat: {err}")))?,
        ));
    }
    let zone = zone.ok_or_else(|| cat_err("cat: expected a datetime array"))?;
    let format = datetime_format_from_value(operands[0])?;
    let positions = BuiltinArguments::from_borrowed(&positions, None)?;
    let joined = match cat_host_values(dim_zero, positions, like, context)? {
        Value::Tensor(joined) => joined,
        Value::Num(position) => {
            Tensor::new(vec![position], vec![1, 1]).map_err(|err| cat_err(format!("cat: {err}")))?
        }
        _ => return Err(cat_err("cat: datetime positions did not concatenate")),
    };
    let ordered = tensor::tensor_values_f64(&joined)
        .into_iter()
        .map(|position| instants[position as usize])
        .collect::<Vec<_>>();
    datetime_object_from_zoned_instants_shaped(context, &zone, joined.shape(), &format, &ordered)
        .await
}
