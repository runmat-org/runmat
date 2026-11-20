//! Ordinal calendar grouping over the canonical civil datetime storage.

use super::{
    invalid,
    regular::{self, Observation},
    BuiltinResult, RootedValue, RuntimeContext,
};
use crate::builtins::datetime::{naive_from_datenum, serials_from_datetime_value};
use chrono::{Datelike, NaiveDateTime};
use runmat_value::Value;

mod clock;
mod components;
mod name;
mod zoned;
pub(super) use components::Component;
pub(super) use name::Name;

#[derive(Clone, Copy)]
pub(super) enum Unit {
    Clock(clock::Unit),
    Months(MonthUnit),
}

impl Unit {
    pub(super) fn from_name(name: &str) -> Option<Self> {
        clock::Unit::from_name(name)
            .map(Self::Clock)
            .or_else(|| MonthUnit::from_name(name).map(Self::Months))
    }

    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Clock(unit) => unit.name(),
            Self::Months(unit) => unit.name(),
        }
    }

    fn locate(self, serial: f64) -> BuiltinResult<Option<Observation>> {
        if serial.is_nan() {
            return Ok(None);
        }
        let civil = naive_from_datenum(serial)?;
        match self {
            Self::Clock(unit) => unit.locate(serial, civil).map(Some),
            Self::Months(unit) => Ok(Some(unit.locate(serial, civil))),
        }
    }

    fn label(self, period: i64, first: i64, include_right: bool) -> BuiltinResult<String> {
        match self {
            Self::Clock(unit) => unit.label(period, first, include_right),
            Self::Months(unit) => unit.label(period, first, include_right),
        }
    }

    fn uses_civil_dates(self) -> bool {
        matches!(
            self,
            Self::Clock(clock::Unit::Day | clock::Unit::Week) | Self::Months(_)
        )
    }
}

#[derive(Clone, Copy)]
pub(super) enum MonthUnit {
    Year,
    Quarter,
    Month,
    Decade,
    Century,
}

impl MonthUnit {
    fn from_name(value: &str) -> Option<Self> {
        match value {
            "year" => Some(Self::Year),
            "quarter" => Some(Self::Quarter),
            "month" => Some(Self::Month),
            "decade" => Some(Self::Decade),
            "century" => Some(Self::Century),
            _ => None,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Year => "year",
            Self::Quarter => "quarter",
            Self::Month => "month",
            Self::Decade => "decade",
            Self::Century => "century",
        }
    }

    fn months(self) -> i64 {
        match self {
            Self::Year => 12,
            Self::Quarter => 3,
            Self::Month => 1,
            Self::Decade => 120,
            Self::Century => 1200,
        }
    }

    fn period(self, civil: NaiveDateTime) -> i64 {
        (i64::from(civil.year()) * 12 + i64::from(civil.month0())).div_euclid(self.months())
    }

    fn date(self, period: i64) -> Option<chrono::NaiveDate> {
        let start = period.checked_mul(self.months())?;
        chrono::NaiveDate::from_ymd_opt(
            start.div_euclid(12).try_into().ok()?,
            (start.rem_euclid(12) + 1) as u32,
            1,
        )
    }

    fn locate(self, serial: f64, civil: NaiveDateTime) -> Observation {
        let period = self.period(civil);
        Observation {
            period,
            // In civil serial dates, midnight is the integral day number.
            opening_edge: serial.fract() == 0.0 && self.date(period) == Some(civil.date()),
        }
    }

    fn label(self, period: i64, first: i64, include_right: bool) -> BuiltinResult<String> {
        let start = period * self.months();
        let year = year_label(start.div_euclid(12));
        let month = start.rem_euclid(12);
        match self {
            Self::Year => Ok(year),
            Self::Quarter => Ok(format!("Q{} {year}", month / 3 + 1)),
            Self::Month => {
                let month = u8::try_from(month + 1)
                    .ok()
                    .and_then(|index| chrono::Month::try_from(index).ok())
                    .ok_or_else(invalid_component)?;
                // Chrono's calendar month names are English ASCII. RunMat
                // uses the same abbreviations for ordinary datetime display.
                Ok(format!("{}-{year}", &month.name()[..3]))
            }
            Self::Decade | Self::Century => {
                let end = year_label((start + self.months()).div_euclid(12));
                let open = if include_right && period != first {
                    '('
                } else {
                    '['
                };
                let close = if include_right { ']' } else { ')' };
                Ok(format!("{open}{year}, {end}{close}"))
            }
        }
    }
}

pub(super) async fn project(
    runtime: Option<&RuntimeContext>,
    value: &Value,
    unit: Unit,
    include_right: bool,
) -> BuiltinResult<RootedValue> {
    let object = datetime_object(value, unit.name())?;
    if let Some(values) =
        runmat_value::zoned_datetime::ZonedArray::from_object(object).map_err(invalid)?
    {
        if !unit.uses_civil_dates() && values.time_zone().fixed_offset().is_none() {
            return Err(invalid(format!(
                "grouptransform: use explicit datetime edges for '{}' bins in a named time zone",
                unit.name()
            )));
        }
        return zoned::project(runtime, values, unit, include_right).await;
    }
    regular::project(
        runtime,
        || serials_from_datetime_value(value),
        include_right,
        |serial| unit.locate(serial),
        |period, first, _last| unit.label(period, first, include_right),
    )
    .await
}

pub(super) fn source_serials(value: &Value, bin_name: &str) -> BuiltinResult<runmat_value::Tensor> {
    datetime_object(value, bin_name)?;
    serials_from_datetime_value(value)
}

pub(super) fn datetime_object<'a>(
    value: &'a Value,
    bin_name: &str,
) -> BuiltinResult<&'a runmat_value::ObjectInstance> {
    match value {
        Value::Object(object)
            if object.is_class(runmat_types::standard::DATETIME)
                && object.selected_class().is_none()
                && !object.has_native_payload() =>
        {
            Ok(object)
        }
        _ => Err(invalid(format!(
            "grouptransform: '{bin_name}' requires built-in datetime grouping values"
        ))),
    }
}

fn year_label(year: i64) -> String {
    if year < 0 {
        format!("-{:04}", year.unsigned_abs())
    } else {
        format!("{year:04}")
    }
}

fn invalid_component() -> crate::RuntimeError {
    invalid("grouptransform: invalid civil calendar component")
}
