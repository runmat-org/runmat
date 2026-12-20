//! `plus` and `minus` on zoned datetime arrays (www.mathworks.com/help/matlab/ref/datetime.html,
//! "Arithmetic Operations"; .../matlab_prog/datetime-arithmetic.html).
//!
//! - A duration (or a number of days) adds exact elapsed time to each
//!   instant. Across a daylight-saving transition the clock time shifts, as
//!   `t + hours(24)` does in MATLAB.
//! - A calendarDuration moves the wall clock in the array's TimeZone, so
//!   `t + caldays(1)` keeps the clock time across a transition. A clock time
//!   that lands in a gap moves forward by the gap length; one in a fold takes
//!   the later instant.
//! - The difference of two zoned arrays is their elapsed time as a duration.
//! - Zoned and unzoned datetimes do not combine.
use super::super::*;
use crate::context::{RuntimeContext, ZonedCivilCalendar};
use runmat_builtins::DatetimeBinaryOperation;
use runmat_value::zoned_datetime::{PosixInstant, ZonedArray, NANOS_PER_SECOND};

const NANOS_PER_DAY: f64 = 86_400.0 * NANOS_PER_SECOND as f64;

/// `Some` when either operand is a zoned datetime; `None` leaves the call to
/// the civil-serial kernel.
pub(super) async fn try_execute(
    runtime: Option<&RuntimeContext>,
    args: crate::call::FunctionArgumentView<'_>,
    operation: DatetimeBinaryOperation,
) -> BuiltinResult<Option<Value>> {
    if args.len() != 2 {
        return Ok(None);
    }
    try_values(runtime, &args[0], &args[1], operation).await
}

/// The same routing for operands held as values (`duration + datetime`).
pub(crate) async fn try_values(
    runtime: Option<&RuntimeContext>,
    lhs: &Value,
    rhs: &Value,
    operation: DatetimeBinaryOperation,
) -> BuiltinResult<Option<Value>> {
    let (left, right) = (zoned(lhs)?, zoned(rhs)?);
    if left.is_none() && right.is_none() {
        return Ok(None);
    }
    let output = match (operation, left, right) {
        (DatetimeBinaryOperation::Minus, Some(left), Some(right)) => {
            elapsed(runtime, left, right)
        }
        (_, Some(_), None) | (_, None, Some(_)) if is_datetime_object(lhs) && is_datetime_object(rhs) => {
            Err(datetime_error(
                "datetime: cannot combine datetimes with and without a time zone; set the TimeZone of both",
            ))
        }
        (DatetimeBinaryOperation::Plus, Some(_), Some(_)) => Err(datetime_error(
            "datetime: cannot add two datetimes; add a duration or calendarDuration",
        )),
        (DatetimeBinaryOperation::Plus, Some(base), None) => {
            shift(runtime, lhs, base, rhs, 1.0).await
        }
        (DatetimeBinaryOperation::Plus, None, Some(base)) => {
            shift(runtime, rhs, base, lhs, 1.0).await
        }
        (DatetimeBinaryOperation::Minus, Some(base), None) => {
            shift(runtime, lhs, base, rhs, -1.0).await
        }
        (DatetimeBinaryOperation::Minus, None, Some(_)) => Err(datetime_error(
            "datetime: cannot subtract a datetime from a non-datetime value",
        )),
        _ => return Ok(None),
    };
    output.map(Some)
}

fn zoned(value: &Value) -> BuiltinResult<Option<ZonedArray<'_>>> {
    match value {
        Value::Object(object) => ZonedArray::from_object(object).map_err(datetime_error),
        _ => Ok(None),
    }
}

/// Scalar expansion or matching sizes, as the other datetime operators use.
fn broadcast<'a>(
    left: (usize, &'a [usize]),
    right: (usize, &'a [usize]),
) -> BuiltinResult<(usize, &'a [usize])> {
    match (left.0, right.0) {
        (1, _) => Ok((right.0, right.1)),
        (_, 1) => Ok(left),
        (a, b) if a == b && left.1 == right.1 => Ok(left),
        _ => Err(datetime_error(
            "datetime operands must be scalar or have matching sizes",
        )),
    }
}

fn pick(len: usize, index: usize) -> usize {
    if len == 1 {
        0
    } else {
        index
    }
}

fn total_nanos(instant: PosixInstant) -> i128 {
    let (seconds, nanos) = instant.parts();
    i128::from(seconds) * i128::from(NANOS_PER_SECOND) + i128::from(nanos)
}

fn from_total_nanos(total: i128) -> BuiltinResult<PosixInstant> {
    let scale = i128::from(NANOS_PER_SECOND);
    i64::try_from(total.div_euclid(scale))
        .ok()
        .and_then(|seconds| PosixInstant::new(seconds, total.rem_euclid(scale) as u32))
        .ok_or_else(|| datetime_error("datetime: result is outside the supported calendar range"))
}

fn elapsed(
    runtime: Option<&RuntimeContext>,
    left: ZonedArray<'_>,
    right: ZonedArray<'_>,
) -> BuiltinResult<Value> {
    let (count, shape) = broadcast((left.len(), left.shape()), (right.len(), right.shape()))?;
    let mut days = Vec::with_capacity(count);
    for index in 0..count {
        let a = left.at(pick(left.len(), index)).map_err(datetime_error)?;
        let b = right.at(pick(right.len(), index)).map_err(datetime_error)?;
        days.push(match a.zip(b) {
            Some((a, b)) => (total_nanos(a) - total_nanos(b)) as f64 / NANOS_PER_DAY,
            None => f64::NAN,
        });
    }
    let days =
        Tensor::new(days, shape.to_vec()).map_err(|err| datetime_error(format!("minus: {err}")))?;
    crate::builtins::duration::duration_object_from_days_tensor(
        runtime,
        days,
        crate::builtins::duration::DEFAULT_DURATION_FORMAT,
    )
}

async fn shift(
    runtime: Option<&RuntimeContext>,
    base_value: &Value,
    base: ZonedArray<'_>,
    step: &Value,
    sign: f64,
) -> BuiltinResult<Value> {
    let format = datetime_format_from_value(base_value)?;
    let (shape, instants) = if is_calendar_duration_object(step) {
        calendar_shift(base, step, sign)?
    } else {
        let days = if crate::builtins::duration::is_duration_object(step) {
            crate::builtins::duration::duration_tensor_from_duration_value(step)?
        } else {
            serial_tensor_from_value(step.clone(), if sign > 0.0 { "plus" } else { "minus" })?
        };
        let days_values = tensor::tensor_values_f64_cow(&days);
        let (count, shape) = broadcast(
            (base.len(), base.shape()),
            (days_values.len(), days.shape()),
        )?;
        let mut instants = Vec::with_capacity(count);
        for index in 0..count {
            let instant = base.at(pick(base.len(), index)).map_err(datetime_error)?;
            let delta = days_values[pick(days_values.len(), index)] * sign;
            instants.push(match instant {
                Some(_) if delta.is_nan() => None,
                Some(_) if !delta.is_finite() => {
                    return Err(datetime_error(
                        "datetime: result is outside the supported calendar range",
                    ))
                }
                Some(instant) => Some(from_total_nanos(
                    total_nanos(instant) + (delta * NANOS_PER_DAY).round() as i128,
                )?),
                None => None,
            });
        }
        (shape.to_vec(), instants)
    };
    datetime_object_from_zoned_instants_shaped(runtime, base.zone(), &shape, &format, &instants)
        .await
}

fn calendar_shift(
    base: ZonedArray<'_>,
    step: &Value,
    sign: f64,
) -> BuiltinResult<(Vec<usize>, Vec<Option<PosixInstant>>)> {
    let interval = Interval::read(step)?;
    let (months, days) = (&interval.months, &interval.days);
    let month_values = tensor::tensor_values_f64_cow(&months);
    let day_values = tensor::tensor_values_f64_cow(&days);
    if month_values.len() != day_values.len() {
        return Err(datetime_error(
            "calendarDuration: month and day components differ in size",
        ));
    }
    let (count, shape) = broadcast(
        (base.len(), base.shape()),
        (month_values.len(), months.shape()),
    )?;
    let calendar = ZonedCivilCalendar::capture(base.time_zone(), None)?;
    let mut instants = Vec::with_capacity(count);
    for index in 0..count {
        let Some(instant) = base.at(pick(base.len(), index)).map_err(datetime_error)? else {
            instants.push(None);
            continue;
        };
        let step_index = pick(month_values.len(), index);
        let signed_months = month_values[step_index] * sign;
        let signed_days = day_values[step_index] * sign;
        if signed_months.is_nan() || signed_days.is_nan() {
            instants.push(None);
            continue;
        }
        let rounded_months = signed_months.round();
        if !signed_months.is_finite() || (rounded_months - signed_months).abs() > 1e-9 {
            return Err(datetime_error(
                "datetime: calendar month components must be finite integers for datetime arithmetic",
            ));
        }
        instants.push(Some(calendar_tick(
            &calendar,
            instant,
            interval.method,
            rounded_months,
            signed_days,
            interval.elapsed(step_index) * sign,
        )?));
    }
    Ok((shape.to_vec(), instants))
}

fn calendar_tick(
    calendar: &ZonedCivilCalendar,
    instant: PosixInstant,
    method: Arithmetic,
    rounded_months: f64,
    signed_days: f64,
    seconds: f64,
) -> BuiltinResult<PosixInstant> {
    let out_of_range =
        || datetime_error("datetime: result is outside the supported calendar range");
    let local = calendar.at(instant).ok_or_else(out_of_range)?.naive_local();
    let local = method.shift(local, rounded_months as i64)?;
    let local = add_fractional_days(local, signed_days)?;
    let anchor = if rounded_months == 0. && signed_days == 0. {
        instant
    } else {
        calendar.resolve_local(local).ok_or_else(out_of_range)?
    };
    let nanos = seconds * 1e9;
    if !nanos.is_finite() {
        return Err(out_of_range());
    }
    from_total_nanos(
        total_nanos(anchor)
            .checked_add(nanos.round() as i128)
            .ok_or_else(out_of_range)?,
    )
}

// Anchor every tick at the starting clock. Advancing from the previous
// result would permanently lose the 31st after a short month.
impl Interval {
    pub(crate) async fn datetime_range(
        &self,
        runtime: Option<&RuntimeContext>,
        start: &Value,
        stop: &Value,
    ) -> BuiltinResult<Value> {
        if self.months.len() != 1 {
            return Err(datetime_error("colon: expected a scalar calendar step"));
        }
        let months = tensor::tensor_value_f64(&self.months, 0);
        let days = tensor::tensor_value_f64(&self.days, 0);
        let seconds = self.elapsed(0);
        if !months.is_finite() || months.fract() != 0. || !days.is_finite() || !seconds.is_finite()
        {
            return Err(datetime_error("colon: invalid calendar step"));
        }
        let format = datetime_format_from_value(start)?;
        if let (Some(a), Some(b)) = (zoned(start)?, zoned(stop)?) {
            let first = a
                .at(0)
                .map_err(datetime_error)?
                .ok_or_else(|| datetime_error("colon: NaT endpoint"))?;
            let last = b
                .at(0)
                .map_err(datetime_error)?
                .ok_or_else(|| datetime_error("colon: NaT endpoint"))?;
            let calendar = ZonedCivilCalendar::capture(a.time_zone(), None)?;
            let instants = calendar_ticks(runtime, Some(first), Some(last), |n| {
                calendar_tick(
                    &calendar,
                    first,
                    self.method,
                    months * n,
                    days * n,
                    seconds * n,
                )
                .map(Some)
            })?;
            return datetime_object_from_zoned_instants_shaped(
                runtime,
                a.zone(),
                &[1, instants.len()],
                &format,
                &instants,
            )
            .await;
        }
        let first = tensor::tensor_value_f64(&serials_from_datetime_value(start)?, 0);
        let last = tensor::tensor_value_f64(&serials_from_datetime_value(stop)?, 0);
        let origin = naive_from_datenum(first)?;
        let serials = calendar_ticks(runtime, first, last, |n| {
            let clock = self.method.shift(origin, (months * n) as i64)?;
            Ok(datenum_from_naive(add_fractional_days(
                clock,
                n * (days + seconds / 86400.),
            )?))
        })?;
        let count = serials.len();
        datetime_object_from_serial_tensor(
            runtime,
            Tensor::new(serials, vec![1, count]).map_err(datetime_error)?,
            format,
        )
    }
}

fn calendar_ticks<T: Copy + PartialOrd>(
    runtime: Option<&RuntimeContext>,
    first: T,
    last: T,
    mut tick: impl FnMut(f64) -> BuiltinResult<T>,
) -> BuiltinResult<Vec<T>> {
    let owner = crate::indexing::plan::admission::Owner::new(runtime)?;
    let mut values = Vec::new();
    let ascending = first <= last;
    let mut current = first;
    loop {
        if values.len() % 1024 == 0 {
            owner.check()?;
        }
        values
            .try_reserve(1)
            .map_err(|_| datetime_error("colon: calendar range is too large"))?;
        values.push(current);
        if current == last {
            break;
        }
        let next = tick(values.len() as f64)?;
        if next == current || (next > current) != ascending {
            if values.len() == 1 {
                values.clear();
                break;
            }
            return Err(datetime_error(
                "colon: calendar step changed direction or stopped advancing",
            ));
        }
        if (ascending && next > last) || (!ascending && next < last) {
            break;
        }
        current = next;
    }
    Ok(values)
}
