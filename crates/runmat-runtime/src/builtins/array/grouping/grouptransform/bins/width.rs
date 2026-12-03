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

mod arithmetic;
use arithmetic::project_by_arithmetic;
