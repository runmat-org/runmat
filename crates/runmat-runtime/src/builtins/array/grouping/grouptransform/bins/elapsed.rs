//! Fixed time units over the duration owner's day storage.

use super::{
    invalid,
    regular::{self, Observation},
    BuiltinResult, RootedValue, RuntimeContext,
};
use crate::builtins::duration::{duration_tensor_from_duration_value, FixedDurationUnit};
use runmat_value::Value;

pub(super) fn is_fixed_duration(value: &Value) -> bool {
    matches!(value, Value::Object(object)
        if object.is_class(runmat_types::standard::DURATION)
        && object.selected_class().is_none()
        && !object.has_native_payload())
}

pub(super) async fn project(
    runtime: Option<&RuntimeContext>,
    value: &Value,
    name: &str,
    include_right: bool,
) -> BuiltinResult<RootedValue> {
    let (unit, suffix) = match name {
        "second" => (FixedDurationUnit::Second, "sec"),
        "minute" => (FixedDurationUnit::Minute, "min"),
        "hour" => (FixedDurationUnit::Hour, "hr"),
        "day" => (FixedDurationUnit::Day, "days"),
        "year" => (FixedDurationUnit::Year, "yrs"),
        _ => {
            return Err(invalid(format!(
                "grouptransform: '{name}' requires datetime grouping values"
            )))
        }
    };
    let width = unit.days();
    regular::project(
        runtime,
        || duration_tensor_from_duration_value(value),
        include_right,
        |days| locate(days, width),
        |period, first, last| Ok(interval_label(period, first, last, include_right, suffix)),
    )
    .await
}

fn interval_label(period: i64, first: i64, last: i64, include_right: bool, suffix: &str) -> String {
    let opening = if !include_right || period == first {
        '['
    } else {
        '('
    };
    let closing = if include_right || period == last {
        ']'
    } else {
        ')'
    };
    format!(
        "{opening}{period} {suffix}, {} {suffix}{closing}",
        period + 1
    )
}

fn locate(days: f64, width: f64) -> BuiltinResult<Option<Observation>> {
    if days.is_nan() {
        return Ok(None);
    }
    let index = (days / width).floor();
    // Keep neighboring bin indices distinct when converting back to f64
    // to form edges. Values at larger indices have no such grid here.
    if !index.is_finite() || index.abs() >= (1_u64 << 52) as f64 {
        return Err(invalid(
            "grouptransform: duration is outside the supported bin range",
        ));
    }
    let mut period = index as i64;
    let mut opening = period as f64 * width;
    if days < opening {
        period -= 1;
        opening = period as f64 * width;
    } else {
        let next = (period + 1) as f64 * width;
        if days >= next {
            period += 1;
            opening = next;
        }
    }
    Ok(Some(Observation {
        period,
        opening_edge: days == opening,
    }))
}
