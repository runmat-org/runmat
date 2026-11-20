//! Ordinal calendar grouping over the canonical civil datetime storage.

use super::{invalid, BuiltinResult, RootedValue, RuntimeContext};
use crate::builtins::datetime::{naive_from_datenum, serials_from_datetime_value};
use crate::builtins::table::categorical_bin_column;
use chrono::Datelike;
use runmat_value::Value;

const MAX_CALENDAR_BINS: usize = 1_000_000;

#[derive(Clone, Copy)]
pub(super) enum Unit {
    Year,
    Quarter,
    Month,
}

impl Unit {
    pub(super) fn from_name(value: &str) -> Option<Self> {
        match value {
            "year" => Some(Self::Year),
            "quarter" => Some(Self::Quarter),
            "month" => Some(Self::Month),
            _ => None,
        }
    }

    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Year => "year",
            Self::Quarter => "quarter",
            Self::Month => "month",
        }
    }

    fn periods_per_year(self) -> i64 {
        match self {
            Self::Year => 1,
            Self::Quarter => 4,
            Self::Month => 12,
        }
    }

    fn locate(self, serial: f64) -> BuiltinResult<Option<Observation>> {
        if serial.is_nan() {
            return Ok(None);
        }
        let civil = naive_from_datenum(serial)?;
        let months_per_period = 12 / self.periods_per_year();
        let month = i64::from(civil.month0());
        Ok(Some(Observation {
            period: i64::from(civil.year()) * self.periods_per_year() + month / months_per_period,
            // In civil serial dates, midnight is the integral day number.
            opening_edge: civil.day() == 1
                && month % months_per_period == 0
                && serial.fract() == 0.0,
        }))
    }

    fn label(self, period: i64) -> BuiltinResult<String> {
        let divisor = self.periods_per_year();
        let year = year_label(period.div_euclid(divisor));
        let index = period.rem_euclid(divisor) + 1;
        match self {
            Self::Year => Ok(year),
            Self::Quarter => Ok(format!("Q{index} {year}")),
            Self::Month => {
                let month = u8::try_from(index)
                    .ok()
                    .and_then(|index| chrono::Month::try_from(index).ok())
                    .ok_or_else(invalid_component)?;
                // Chrono's calendar month names are English ASCII. RunMat
                // uses the same abbreviations for ordinary datetime display.
                Ok(format!("{}-{year}", &month.name()[..3]))
            }
        }
    }
}

#[derive(Clone, Copy)]
struct Observation {
    period: i64,
    opening_edge: bool,
}

pub(super) async fn project(
    runtime: Option<&RuntimeContext>,
    value: &Value,
    unit: Unit,
    include_right: bool,
) -> BuiltinResult<RootedValue> {
    if !matches!(value, Value::Object(object)
        if object.is_class(runmat_types::standard::DATETIME)
        && object.selected_class().is_none()
        && !object.has_native_payload())
    {
        return Err(invalid(format!(
            "grouptransform: '{}' requires built-in datetime grouping values",
            unit.name()
        )));
    }
    crate::context::host_allocation::require_unbounded_workspace(
        runtime,
        "grouptransform",
        "calendar bin planning needs an unrestricted workspace",
    )?;
    let serials = serials_from_datetime_value(value)?;
    let values = serials.as_f64_slice().ok_or_else(invalid_component)?;
    let mut observations = Vec::with_capacity(values.len());
    let mut cooperation = runtime.map(RuntimeContext::cpu_cooperation);
    for chunk in values.chunks(4096) {
        for &serial in chunk {
            observations.push(unit.locate(serial)?);
        }
        if let Some(service) = &mut cooperation {
            service
                .checkpoint(chunk.len() as u64)
                .await
                .map_err(|cause| cause.into_runtime_error_in_context(runtime))?;
        }
    }
    let (assignments, categories) = bins(unit, &observations, include_right)?;
    RootedValue::in_optional_context(
        categorical_bin_column(&Value::Tensor(serials), assignments, categories)?,
        runtime,
    )
}

fn bins(
    unit: Unit,
    observations: &[Option<Observation>],
    include_right: bool,
) -> BuiltinResult<(Vec<Option<usize>>, Vec<String>)> {
    let limits = observations.iter().flatten().fold(None, |limits, row| {
        Some(match limits {
            None => (row.period, row.period),
            Some((first, last)) => (i64::min(first, row.period), i64::max(last, row.period)),
        })
    });
    let (assignments, categories) = match limits {
        None => (vec![None; observations.len()], Vec::new()),
        Some((first, last)) => {
            usize::try_from(last - first + 1)
                .ok()
                .filter(|&count| count <= MAX_CALENDAR_BINS)
                .ok_or_else(|| invalid("grouptransform: calendar bin range is too large"))?;
            let assignments = observations
                .iter()
                .map(|row| {
                    row.map(|row| {
                        // The first interval includes its outer edge under either rule.
                        let previous = include_right && row.opening_edge && row.period > first;
                        (row.period - first - if previous { 1 } else { 0 }) as usize
                    })
                })
                .collect();
            let categories = (first..=last)
                .map(|period| unit.label(period))
                .collect::<BuiltinResult<Vec<_>>>()?;
            (assignments, categories)
        }
    };
    Ok((assignments, categories))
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
