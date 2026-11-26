//! Scalar duration bin widths become explicit edges.
//!
//! www.mathworks.com/help/matlab/ref/grouptransform.html ("groupbins"): a
//! duration scalar is a bin width for datetime or duration grouping values.
//! The page does not fix where the first edge lies; RunMat starts at the
//! smallest grouping value and adds the width until an edge reaches the
//! largest one, so both outer values belong to a bin. The edges then go
//! through the explicit-edge owner. A vector of duration edges bins
//! duration grouping values directly.
//!
//! A calendarDuration width, and any width on a zoned datetime, builds its
//! edges with the datetime arithmetic owner (`lo + k*width`): calendar months
//! and days follow the calendar and the zone's daylight saving rules, and a
//! duration width on a zoned datetime is elapsed time. A calendarDuration
//! width on duration grouping values may hold days and time but no months.

use super::{explicit, invalid, BuiltinResult, RootedValue, RuntimeContext};
use crate::builtins::datetime::calendar_duration_tensors_from_value;
use crate::builtins::duration::{
    duration_object_from_days_tensor, duration_tensor_from_duration_value,
};
use runmat_types::standard;
use runmat_value::zoned_datetime::PosixInstant;
use runmat_value::{Tensor, Value};

const MAX_WIDTH_BINS: usize = 1_000_000;
/// Mean Gregorian month, used only to size the first edge estimate.
const DAYS_PER_MONTH: f64 = 365.2425 / 12.0;

fn class_is(value: &Value, class: runmat_types::StaticClassIdentity) -> bool {
    matches!(value, Value::Object(object) if object.is_class(class))
}

/// A duration or calendarDuration scheme (width or edges).
pub(super) fn is_temporal_scheme(scheme: &Value) -> bool {
    class_is(scheme, standard::DURATION) || class_is(scheme, standard::CALENDAR_DURATION)
}

pub(super) async fn project(
    runtime: Option<&RuntimeContext>,
    column: &Value,
    scheme: &Value,
    include_right: bool,
) -> BuiltinResult<RootedValue> {
    let source_duration = class_is(column, standard::DURATION);
    let source_datetime = class_is(column, standard::DATETIME);
    if class_is(scheme, standard::CALENDAR_DURATION) {
        let (months, days) = calendar_duration_tensors_from_value(scheme)?;
        let (Some(months), Some(days)) = (months.as_f64_slice(), days.as_f64_slice()) else {
            return Err(invalid("grouptransform: invalid calendarDuration storage"));
        };
        if months.len() != 1 || days.len() != 1 {
            return Err(invalid(
                "grouptransform: a calendarDuration bin width must be a scalar",
            ));
        }
        let (months, days) = (months[0], days[0]);
        if !(months.is_finite() && days.is_finite() && months >= 0.0 && days >= 0.0)
            || months + days <= 0.0
        {
            return Err(invalid(
                "grouptransform: the bin width must be positive and finite",
            ));
        }
        if source_datetime {
            let approximate = months * DAYS_PER_MONTH + days;
            return project_by_arithmetic(runtime, column, scheme, approximate, include_right)
                .await;
        }
        if source_duration && months == 0.0 {
            let width = duration_object_from_days_tensor(
                runtime,
                Tensor::new(vec![days], vec![1, 1]).map_err(invalid)?,
                "hh:mm:ss",
            )?;
            return Box::pin(project(runtime, column, &width, include_right)).await;
        }
        return Err(invalid(if source_duration {
            "grouptransform: a calendarDuration width with months needs datetime grouping values"
        } else {
            "grouptransform: a calendarDuration bin width needs datetime or duration grouping values"
        }));
    }
    let widths = duration_tensor_from_duration_value(scheme)?;
    let widths = widths
        .as_f64_slice()
        .ok_or_else(|| invalid("grouptransform: invalid duration bin storage"))?
        .to_vec();
    if widths.len() != 1 {
        if source_duration {
            return explicit::project_duration(runtime, column, scheme, include_right).await;
        }
        return Err(invalid(
            "grouptransform: a duration bin width must be a scalar; duration edges need duration grouping values",
        ));
    }
    let width = widths[0];
    if !(width.is_finite() && width > 0.0) {
        return Err(invalid(
            "grouptransform: the bin width must be positive and finite",
        ));
    }
    let keys = if source_duration {
        duration_tensor_from_duration_value(column)?
    } else if source_datetime {
        if crate::builtins::datetime::is_zoned_datetime(column)? {
            return project_by_arithmetic(runtime, column, scheme, width, include_right).await;
        }
        crate::builtins::datetime::serials_from_datetime_value(column)?
    } else {
        return Err(invalid(
            "grouptransform: a duration bin width needs datetime or duration grouping values",
        ));
    };
    let keys = keys
        .as_f64_slice()
        .ok_or_else(|| invalid("grouptransform: invalid temporal grouping storage"))?;
    let finite = keys.iter().copied().filter(|key| !key.is_nan());
    let (lo, hi) = finite.fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), key| {
        (lo.min(key), hi.max(key))
    });
    if lo > hi {
        return Err(invalid(
            "grouptransform: a bin width needs at least one nonmissing grouping value",
        ));
    }
    let steps = (((hi - lo) / width).ceil() as usize).max(1);
    if steps > MAX_WIDTH_BINS {
        return Err(invalid("grouptransform: temporal bin range is too large"));
    }
    let mut edges = (0..=steps)
        .map(|step| lo + width * step as f64)
        .collect::<Vec<_>>();
    // Rounding can leave the last edge a hair below the largest value.
    if let Some(last) = edges.last_mut() {
        *last = last.max(hi);
    }
    let edges = Tensor::new(edges, vec![1, steps + 1]).map_err(invalid)?;
    if source_duration {
        let edges = duration_object_from_days_tensor(runtime, edges, "hh:mm:ss")?;
        explicit::project_duration(runtime, column, &edges, include_right).await
    } else {
        let edges = crate::builtins::datetime::datetime_object_from_serial_tensor(
            runtime,
            edges,
            "dd-MMM-uuuu HH:mm:ss",
        )?;
        explicit::project(runtime, column, &edges, include_right).await
    }
}

async fn call(name: &str, args: &[Value]) -> BuiltinResult<Value> {
    Ok(crate::call_builtin_async(name, args).await?.value().clone())
}

/// Edges `lo + k*width` for k = 0, 1, ... until an edge reaches the largest
/// grouping value. `approximate_days` sizes the first batch of edges; the
/// batch doubles until it covers the range.
async fn project_by_arithmetic(
    runtime: Option<&RuntimeContext>,
    column: &Value,
    width: &Value,
    approximate_days: f64,
    include_right: bool,
) -> BuiltinResult<RootedValue> {
    let (lo, hi) = datetime_bounds(runtime, column).await?;
    let span = call("minus", &[hi.clone(), lo.clone()]).await?;
    let span = scalar(&call("days", &[span]).await?)?;
    let mut count = ((span / approximate_days).ceil().max(1.0) as usize).saturating_add(1);
    loop {
        if count > MAX_WIDTH_BINS {
            return Err(invalid("grouptransform: temporal bin range is too large"));
        }
        let edges = edges_up_to(&lo, width, count).await?;
        let reached = call("ge", &[edges, hi.clone()]).await?;
        if let Some(last) = first_true(&reached)? {
            // A single edge cannot form a bin; the width covers the range.
            let edges = edges_up_to(&lo, width, last.max(1)).await?;
            return explicit::project(runtime, column, &edges, include_right).await;
        }
        count = count.saturating_mul(2);
    }
}

async fn edges_up_to(lo: &Value, width: &Value, count: usize) -> BuiltinResult<Value> {
    let offsets = if class_is(width, standard::CALENDAR_DURATION) {
        // k * calmonths(m) + caldays(d), kept as calendar units so each edge
        // is computed from lo by calendar arithmetic.
        let (months, days) = calendar_duration_tensors_from_value(width)?;
        let scale = |unit: &Tensor| -> BuiltinResult<Tensor> {
            let unit = unit
                .as_f64_slice()
                .and_then(|data| data.first().copied())
                .ok_or_else(|| invalid("grouptransform: invalid calendarDuration storage"))?;
            Tensor::new(
                (0..=count).map(|step| unit * step as f64).collect(),
                vec![1, count + 1],
            )
            .map_err(invalid)
        };
        crate::builtins::datetime::calendar_duration_object_from_tensors(
            None,
            scale(&months)?,
            scale(&days)?,
        )?
    } else {
        // k * w for a scalar duration width, built as one duration array.
        let days = duration_tensor_from_duration_value(width)?
            .as_f64_slice()
            .and_then(|data| data.first().copied())
            .ok_or_else(|| invalid("grouptransform: invalid duration bin storage"))?;
        let offsets = Tensor::new(
            (0..=count).map(|step| step as f64 * days).collect(),
            vec![1, count + 1],
        )
        .map_err(invalid)?;
        duration_object_from_days_tensor(None, offsets, "hh:mm:ss")?
    };
    call("plus", &[lo.clone(), offsets]).await
}

/// The earliest and latest nonmissing grouping values as datetime scalars in
/// the column's zone (or unzoned).
async fn datetime_bounds(
    runtime: Option<&RuntimeContext>,
    column: &Value,
) -> BuiltinResult<(Value, Value)> {
    let none =
        || invalid("grouptransform: a bin width needs at least one nonmissing grouping value");
    if let Value::Object(object) = column {
        if let Some(zoned) =
            runmat_value::zoned_datetime::ZonedArray::from_object(object).map_err(invalid)?
        {
            let mut bounds: Option<(PosixInstant, PosixInstant)> = None;
            for index in 0..zoned.len() {
                if let Some(instant) = zoned.at(index).map_err(invalid)? {
                    bounds = Some(match bounds {
                        Some((lo, hi)) => (lo.min(instant), hi.max(instant)),
                        None => (instant, instant),
                    });
                }
            }
            let (lo, hi) = bounds.ok_or_else(none)?;
            let zone = zoned.time_zone().label().to_string();
            let at = |instant: PosixInstant| {
                let (seconds, nanos) = instant.parts();
                let zone = zone.clone();
                async move {
                    call(
                        "datetime",
                        &[
                            Value::Num(seconds as f64 + f64::from(nanos) / 1e9),
                            Value::from("ConvertFrom"),
                            Value::from("posixtime"),
                            Value::from("TimeZone"),
                            Value::from(zone.as_str()),
                        ],
                    )
                    .await
                }
            };
            return Ok((at(lo).await?, at(hi).await?));
        }
    }
    let serials = crate::builtins::datetime::serials_from_datetime_value(column)?;
    let serials = serials
        .as_f64_slice()
        .ok_or_else(|| invalid("grouptransform: invalid temporal grouping storage"))?;
    let (lo, hi) = serials
        .iter()
        .copied()
        .filter(|serial| !serial.is_nan())
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), serial| {
            (lo.min(serial), hi.max(serial))
        });
    if lo > hi {
        return Err(none());
    }
    let scalar_datetime = |serial: f64| -> BuiltinResult<Value> {
        crate::builtins::datetime::datetime_object_from_serial_tensor(
            runtime,
            Tensor::new(vec![serial], vec![1, 1]).map_err(invalid)?,
            "dd-MMM-uuuu HH:mm:ss",
        )
    };
    Ok((scalar_datetime(lo)?, scalar_datetime(hi)?))
}

fn scalar(value: &Value) -> BuiltinResult<f64> {
    match value {
        Value::Num(number) => Ok(*number),
        Value::Tensor(tensor) if tensor.len() == 1 => tensor
            .as_f64_slice()
            .map(|data| data[0])
            .ok_or_else(|| invalid("grouptransform: invalid temporal span")),
        _ => Err(invalid("grouptransform: invalid temporal span")),
    }
}

fn first_true(value: &Value) -> BuiltinResult<Option<usize>> {
    match value {
        Value::Bool(flag) => Ok(flag.then_some(0)),
        Value::LogicalArray(array) => Ok(array.data.iter().position(|&flag| flag != 0)),
        _ => Err(invalid("grouptransform: invalid edge comparison")),
    }
}
