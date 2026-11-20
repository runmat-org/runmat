//! Exact instant comparisons for datetime bins that start on a civil date.

use super::{
    invalid, invalid_component, regular, BuiltinResult, Observation, RootedValue, RuntimeContext,
    Unit,
};
use crate::builtins::table::categorical_bin_column_with_shape;
use crate::context::ZonedCivilCalendar;
use chrono::NaiveDateTime;
use runmat_value::zoned_datetime::{PosixInstant, ZonedArray};

pub(super) async fn project(
    runtime: Option<&RuntimeContext>,
    values: ZonedArray<'_>,
    unit: Unit,
    include_right: bool,
) -> BuiltinResult<RootedValue> {
    crate::context::host_allocation::require_unbounded_workspace(
        runtime,
        "grouptransform",
        "temporal bin planning needs an unrestricted workspace",
    )?;
    let calendar = ZonedCivilCalendar::capture(values.time_zone(), runtime)?;
    let boundary = |period| date_boundary(&calendar, unit, period);
    let observations = regular::observe_indices(runtime, values.len(), |index| {
        let Some(instant) = values.at(index).map_err(invalid)? else {
            return Ok(None);
        };
        let civil = calendar
            .at(instant)
            .ok_or_else(invalid_component)?
            .naive_local();
        locate(instant, local_period(unit, civil), boundary).map(Some)
    })
    .await?;
    let (assignments, categories) = regular::bins(
        &observations,
        include_right,
        |period, first, _last| unit.label(period, first, include_right),
        |period| preceding_period(period, boundary),
    )?;
    let output =
        categorical_bin_column_with_shape(values.shape().to_vec(), assignments, categories)?;
    RootedValue::in_optional_context(output, runtime)
}

fn local_period(unit: Unit, civil: NaiveDateTime) -> i64 {
    match unit {
        Unit::Clock(unit) => unit.period(civil),
        Unit::Months(unit) => unit.period(civil),
    }
}

fn date_boundary(calendar: &ZonedCivilCalendar, unit: Unit, period: i64) -> Option<PosixInstant> {
    let date = match unit {
        Unit::Clock(unit) => unit.start(period).ok()?.date(),
        Unit::Months(unit) => unit.date(period)?,
    };
    calendar.date_boundary(date)
}

fn locate(
    instant: PosixInstant,
    mut period: i64,
    boundary: impl Fn(i64) -> Option<PosixInstant>,
) -> BuiltinResult<Observation> {
    let mut opening = boundary(period).ok_or_else(invalid_component)?;
    while instant < opening {
        period -= 1;
        opening = boundary(period).ok_or_else(invalid_component)?;
    }
    // A clock can move back across a date boundary it already reached.
    // Keep that instant in the period that opened at the first crossing.
    while let Some(next) = boundary(period + 1).filter(|next| *next <= instant) {
        period += 1;
        opening = next;
    }
    Ok(Observation {
        period,
        opening_edge: instant == opening,
    })
}

fn preceding_period(
    period: i64,
    boundary: impl Fn(i64) -> Option<PosixInstant>,
) -> BuiltinResult<i64> {
    let opening = boundary(period).ok_or_else(invalid_component)?;
    let mut preceding = period - 1;
    // An entirely skipped local date can have an empty interval. Its two
    // equal edges cannot own an observation under either inclusion rule.
    while boundary(preceding) == Some(opening) {
        preceding -= 1;
    }
    Ok(preceding)
}
