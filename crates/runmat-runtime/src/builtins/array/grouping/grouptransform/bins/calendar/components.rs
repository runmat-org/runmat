//! Recurring calendar fields, independent of the civil year.

use super::{clock, invalid_component, naive_from_datenum, regular, source_serials};
use super::{BuiltinResult, RootedValue, RuntimeContext};
use chrono::{Datelike, NaiveDate};
use runmat_value::Value;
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
        let time = naive_from_datenum(serial)?;
        let date = time.date();
        let position = match self {
            Self::SecondOfMinute => clock::Unit::Second
                .locate(serial, time)?
                .period
                .rem_euclid(60) as u32,
            Self::MinuteOfHour => clock::Unit::Minute
                .locate(serial, time)?
                .period
                .rem_euclid(60) as u32,
            Self::HourOfDay => clock::Unit::Hour
                .locate(serial, time)?
                .period
                .rem_euclid(24) as u32,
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
        Ok(Some((position - span.start()) as usize))
    }
}

fn week_from(date: NaiveDate, first: Option<NaiveDate>) -> BuiltinResult<u32> {
    let first = first.ok_or_else(invalid_component)?;
    let day0 = date.ordinal0() - first.ordinal0();
    Ok((day0 + first.weekday().num_days_from_sunday()) / 7 + 1)
}
