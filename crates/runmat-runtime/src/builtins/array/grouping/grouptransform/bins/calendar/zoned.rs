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
    let fixed_offset = zone.fixed_offset();
    let named_clock = !unit.uses_civil_dates() && fixed_offset.is_none();
    let calendar = ZonedCivilCalendar::capture(zone, runtime)?;
    if let (true, Unit::Clock(clock)) = (named_clock, unit) {
        return project_elapsed_clock(runtime, values, clock, &calendar, include_right).await;
    }
    let observations = regular::observe_indices(runtime, values.len(), |index| {
        let Some(instant) = values.at(index).map_err(invalid)? else {
            return Ok(None);
        };
        let local = calendar.at(instant).ok_or_else(invalid_component)?;
        let civil = local.naive_local();
        locate(instant, local_period(unit, civil), |period| {
            period_boundary(&calendar, fixed_offset, unit, period)
        })
        .map(Some)
    })
    .await?;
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

/// Second, minute and hour bins in a named zone are elapsed-time bins
/// (grouptransform.html "groupbins": "hour" is one hour; only "day" follows
/// daylight saving shifts). The first bin opens at the local clock boundary
/// before the earliest value, and each bin is one unit of elapsed time, so the
/// repeated hour of a fall-back transition forms two bins and a skipped
/// spring-forward hour forms none. Labels give the local opening time; two
/// bins with the same local opening also name their UTC offset.
async fn project_elapsed_clock(
    runtime: Option<&RuntimeContext>,
    values: ZonedArray<'_>,
    clock: super::clock::Unit,
    calendar: &ZonedCivilCalendar,
    include_right: bool,
) -> BuiltinResult<RootedValue> {
    let length = clock.seconds();
    let mut earliest: Option<PosixInstant> = None;
    for index in 0..values.len() {
        if let Some(instant) = values.at(index).map_err(invalid)? {
            if earliest.is_none_or(|current| instant < current) {
                earliest = Some(instant);
            }
        }
    }
    let offset = match earliest {
        Some(instant) => i64::from(
            calendar
                .at(instant)
                .ok_or_else(invalid_component)?
                .offset()
                .local_minus_utc(),
        ),
        None => 0,
    };
    let boundary = |period: i64| {
        period
            .checked_mul(length)
            .and_then(|seconds| seconds.checked_sub(offset))
            .and_then(|seconds| PosixInstant::new(seconds, 0))
    };
    let observations = regular::observe_indices(runtime, values.len(), |index| {
        let Some(instant) = values.at(index).map_err(invalid)? else {
            return Ok(None);
        };
        let (seconds, nanos) = instant.parts();
        let period = seconds
            .checked_add(offset)
            .ok_or_else(invalid_component)?
            .div_euclid(length);
        Ok(Some(Observation {
            period,
            opening_edge: nanos == 0 && boundary(period) == Some(instant),
        }))
    })
    .await?;
    let local = |period: i64| -> BuiltinResult<(String, i32)> {
        let opening = boundary(period).ok_or_else(invalid_component)?;
        let local = calendar.at(opening).ok_or_else(invalid_component)?;
        Ok((
            local.naive_local().format("%d-%b-%Y %H:%M:%S").to_string(),
            local.offset().local_minus_utc(),
        ))
    };
    let (assignments, categories) = regular::bins(
        &observations,
        include_right,
        |period, first, last| {
            let (label, utc_offset) = local(period)?;
            let repeated = [period - 1, period + 1]
                .into_iter()
                .filter(|&other| (first..=last).contains(&other))
                .map(|other| local(other).map(|(text, _)| text == label))
                .collect::<BuiltinResult<Vec<_>>>()?
                .contains(&true);
            if !repeated {
                return Ok(label);
            }
            let sign = if utc_offset < 0 { '-' } else { '+' };
            let minutes = utc_offset.unsigned_abs() / 60;
            Ok(format!(
                "{label} UTC{sign}{:02}:{:02}",
                minutes / 60,
                minutes % 60
            ))
        },
        |period| Ok(period - 1),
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
