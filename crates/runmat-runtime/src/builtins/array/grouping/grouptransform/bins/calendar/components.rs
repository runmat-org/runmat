//! Recurring calendar fields, independent of the civil year.

use super::{
    clock, datetime_object, invalid, invalid_component, naive_from_datenum, regular, source_serials,
};
use super::{BuiltinResult, RootedValue, RuntimeContext};
use crate::builtins::table::categorical_bin_column_with_shape;
use crate::context::ZonedCivilCalendar;
use chrono::{Datelike, NaiveDate, NaiveDateTime, Timelike};
use runmat_value::{zoned_datetime::ZonedArray, Value};
use std::ops::RangeInclusive;

pub(in super::super) enum Component {
    SecondOfMinute,
    MinuteOfHour,
    HourOfDay,
    DayOfWeek,
    DayOfMonth,
    DayOfYear,
    WeekOfMonth,
    WeekOfYear,
    MonthOfYear,
    QuarterOfYear,
}

impl Component {
    pub(in super::super) fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "secondofminute" => Self::SecondOfMinute,
            "minuteofhour" => Self::MinuteOfHour,
            "hourofday" => Self::HourOfDay,
            "dayofweek" => Self::DayOfWeek,
            "dayofmonth" => Self::DayOfMonth,
            "dayofyear" => Self::DayOfYear,
            "weekofmonth" => Self::WeekOfMonth,
            "weekofyear" => Self::WeekOfYear,
            "monthofyear" => Self::MonthOfYear,
            "quarterofyear" => Self::QuarterOfYear,
            _ => return None,
        })
    }

    pub(in super::super) async fn project(
        self,
        runtime: Option<&RuntimeContext>,
        value: &Value,
        name: &str,
    ) -> BuiltinResult<RootedValue> {
        let span = self.domain();
        if let Some(values) =
            ZonedArray::from_object(datetime_object(value, name)?).map_err(invalid)?
        {
            return self.project_zoned(runtime, values, span).await;
        }
        let (serials, assignments) = regular::observe(
            runtime,
            || source_serials(value, name),
            |serial| self.assignment(serial, &span),
        )
        .await?;
        regular::publish(
            runtime,
            serials,
            assignments,
            span.map(|value| value.to_string()).collect(),
        )
    }

    async fn project_zoned(
        &self,
        runtime: Option<&RuntimeContext>,
        values: ZonedArray<'_>,
        span: RangeInclusive<u32>,
    ) -> BuiltinResult<RootedValue> {
        crate::context::host_allocation::require_unbounded_workspace(
            runtime,
            "grouptransform",
            "temporal bin planning needs an unrestricted workspace",
        )?;
        let calendar = ZonedCivilCalendar::capture(values.time_zone(), runtime)?;
        let assignments = regular::observe_indices(runtime, values.len(), |index| {
            let Some(instant) = values.at(index).map_err(invalid)? else {
                return Ok(None);
            };
            let local = calendar
                .at(instant)
                .ok_or_else(invalid_component)?
                .naive_local();
            self.civil_assignment(local, None, &span).map(Some)
        })
        .await?;
        let output = categorical_bin_column_with_shape(
            values.shape().to_vec(),
            assignments,
            span.map(|value| value.to_string()).collect(),
        )?;
        RootedValue::in_optional_context(output, runtime)
    }

    fn domain(&self) -> RangeInclusive<u32> {
        match self {
            Self::SecondOfMinute | Self::MinuteOfHour => 0..=59,
            Self::HourOfDay => 0..=23,
            Self::DayOfWeek => 1..=7,
            Self::DayOfMonth => 1..=31,
            Self::DayOfYear => 1..=366,
            Self::WeekOfMonth => 1..=6,
            Self::WeekOfYear => 1..=54,
            Self::MonthOfYear => 1..=12,
            Self::QuarterOfYear => 1..=4,
        }
    }

    fn assignment(&self, serial: f64, span: &RangeInclusive<u32>) -> BuiltinResult<Option<usize>> {
        if serial.is_nan() {
            return Ok(None);
        }
        self.civil_assignment(naive_from_datenum(serial)?, Some(serial), span)
            .map(Some)
    }

    fn civil_assignment(
        &self,
        time: NaiveDateTime,
        serial: Option<f64>,
        span: &RangeInclusive<u32>,
    ) -> BuiltinResult<usize> {
        let date = time.date();
        let position = match self {
            Self::SecondOfMinute => {
                clock_component(serial, time, clock::Unit::Second, 60, time.second())?
            }
            Self::MinuteOfHour => {
                clock_component(serial, time, clock::Unit::Minute, 60, time.minute())?
            }
            Self::HourOfDay => clock_component(serial, time, clock::Unit::Hour, 24, time.hour())?,
            Self::DayOfWeek => date.weekday().num_days_from_sunday() + 1,
            Self::DayOfMonth => date.day(),
            Self::DayOfYear => date.ordinal(),
            Self::WeekOfMonth => week_from(date, date.with_day(1))?,
            Self::WeekOfYear => week_from(date, date.with_ordinal(1))?,
            Self::MonthOfYear => date.month(),
            Self::QuarterOfYear => date.month0() / 3 + 1,
        };
        if !span.contains(&position) {
            return Err(invalid_component());
        }
        Ok((position - span.start()) as usize)
    }
}

fn clock_component(
    serial: Option<f64>,
    time: NaiveDateTime,
    unit: clock::Unit,
    cycle: i64,
    zoned: u32,
) -> BuiltinResult<u32> {
    match serial {
        Some(serial) => Ok(unit.locate(serial, time)?.period.rem_euclid(cycle) as u32),
        None => Ok(zoned),
    }
}

fn week_from(date: NaiveDate, first: Option<NaiveDate>) -> BuiltinResult<u32> {
    let first = first.ok_or_else(invalid_component)?;
    let day0 = date.ordinal0() - first.ordinal0();
    Ok((day0 + first.weekday().num_days_from_sunday()) / 7 + 1)
}
