//! Exact instant comparisons for calendar-aligned datetime bins.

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
    let zone = values.time_zone();
    let mut fixed_offset = zone.fixed_offset();
    let named_clock = !unit.uses_civil_dates() && fixed_offset.is_none();
    let calendar = ZonedCivilCalendar::capture(zone, runtime)?;
    let observations = regular::observe_indices(runtime, values.len(), |index| {
        let Some(instant) = values.at(index).map_err(invalid)? else {
            return Ok(None);
        };
        let local = calendar.at(instant).ok_or_else(invalid_component)?;
        if named_clock {
            let actual = local.offset().local_minus_utc();
            if fixed_offset.is_some_and(|offset| offset != actual) {
                return Err(clock_transition(unit));
            }
            fixed_offset = Some(actual);
        }
        let civil = local.naive_local();
        locate(instant, local_period(unit, civil), |period| {
            period_boundary(&calendar, fixed_offset, unit, period)
        })
        .map(Some)
    })
    .await?;
    if let (true, Unit::Clock(clock), Some(offset)) = (named_clock, unit, fixed_offset) {
        if let Some((first, last)) = regular::bounds(&observations) {
            let start = clock.start(first)?;
            let end = clock.start(last + 1)?;
            if !calendar.has_unambiguous_fixed_clock_span(start, end, offset) {
                return Err(clock_transition(unit));
            }
        }
    }
    let boundary = |period| period_boundary(&calendar, fixed_offset, unit, period);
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

fn clock_transition(unit: Unit) -> crate::RuntimeError {
    invalid(format!(
        "grouptransform: '{}' bins cross a time-zone transition or ambiguous boundary; use explicit datetime edges",
        unit.name()
    ))
}

fn local_period(unit: Unit, civil: NaiveDateTime) -> i64 {
    match unit {
        Unit::Clock(unit) => unit.period(civil),
        Unit::Months(unit) => unit.period(civil),
    }
}

fn period_boundary(
    calendar: &ZonedCivilCalendar,
    fixed_offset: Option<i32>,
    unit: Unit,
    period: i64,
) -> Option<PosixInstant> {
    let date = match unit {
        Unit::Clock(clock) => {
            let opening = clock.start(period).ok()?;
            if !unit.uses_civil_dates() {
                return fixed_clock_boundary(opening, fixed_offset?);
            }
            opening.date()
        }
        Unit::Months(unit) => unit.date(period)?,
    };
    calendar.date_boundary(date)
}

fn fixed_clock_boundary(opening: NaiveDateTime, offset: i32) -> Option<PosixInstant> {
    let seconds = opening
        .and_utc()
        .timestamp()
        .checked_sub(i64::from(offset))?;
    PosixInstant::new(seconds, 0)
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
