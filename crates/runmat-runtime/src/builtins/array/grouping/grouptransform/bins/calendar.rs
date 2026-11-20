//! Ordinal calendar grouping through the existing civil datetime components.

use super::{builtin, invalid, BuiltinResult, RootedValue, RuntimeContext};
use crate::builtins::table::categorical_bin_column;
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

    fn period(self, year: f64, month: Option<f64>) -> BuiltinResult<Option<i64>> {
        let year = iso_year(year)?;
        let offset = match (self, month) {
            (Self::Year, None) => 0,
            (_, Some(month)) if month.is_nan() && year.is_none() => return Ok(None),
            (Self::Quarter | Self::Month, Some(month))
                if year.is_some() && (1.0..=12.0).contains(&month) && month.fract() == 0.0 =>
            {
                let month_index = month as i64 - 1;
                if matches!(self, Self::Quarter) {
                    month_index / 3
                } else {
                    month_index
                }
            }
            _ => return Err(invalid_component()),
        };
        Ok(year.map(|year| i64::from(year) * self.periods_per_year() + offset))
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
    if include_right {
        return Err(invalid(
            "grouptransform: calendar bins require IncludedEdge='left'",
        ));
    }
    let years = builtin(runtime, "year", vec![value.clone()]).await?;
    let months = if matches!(unit, Unit::Year) {
        None
    } else {
        Some(builtin(runtime, "month", vec![value.clone()]).await?)
    };
    crate::context::host_allocation::require_unbounded_workspace(
        runtime,
        "grouptransform",
        "calendar bin planning needs an unrestricted workspace",
    )?;
    let components = component_values(years.value())?;
    let months = months
        .as_ref()
        .map(|value| component_values(value.value()))
        .transpose()?;
    if months.is_some_and(|months| months.len() != components.len()) {
        return Err(invalid_component());
    }
    let periods = || {
        components
            .iter()
            .enumerate()
            .map(|(row, &year)| unit.period(year, months.map(|months| months[row])))
    };
    let mut limits = None;
    for period in periods() {
        if let Some(period) = period? {
            limits = Some(match limits {
                None => (period, period),
                Some((first, last)) => (i64::min(first, period), i64::max(last, period)),
            });
        }
    }
    let (assignments, categories) = match limits {
        None => (vec![None; components.len()], Vec::new()),
        Some((first, last)) => {
            let count = usize::try_from(last - first + 1)
                .ok()
                .filter(|&count| count <= MAX_CALENDAR_BINS)
                .ok_or_else(|| invalid("grouptransform: calendar bin range is too large"))?;
            let assignments = periods()
                .map(|period| {
                    let Some(period) = period? else {
                        return Ok(None);
                    };
                    usize::try_from(period - first)
                        .ok()
                        .filter(|&index| index < count)
                        .map(Some)
                        .ok_or_else(invalid_component)
                })
                .collect::<BuiltinResult<Vec<_>>>()?;
            let categories = (first..=last)
                .map(|period| unit.label(period))
                .collect::<BuiltinResult<Vec<_>>>()?;
            (assignments, categories)
        }
    };
    RootedValue::in_optional_context(
        categorical_bin_column(years.value(), assignments, categories)?,
        runtime,
    )
}

fn component_values(value: &Value) -> BuiltinResult<&[f64]> {
    match value {
        Value::Num(value) => Ok(std::slice::from_ref(value)),
        Value::Tensor(value) => value.as_f64_slice().ok_or_else(invalid_component),
        _ => Err(invalid_component()),
    }
}

fn iso_year(value: f64) -> BuiltinResult<Option<i32>> {
    if value.is_nan() {
        return Ok(None);
    }
    if !value.is_finite()
        || value.fract() != 0.0
        || value < f64::from(i32::MIN)
        || value > f64::from(i32::MAX)
    {
        return Err(invalid_component());
    }
    Ok(Some(value as i32))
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
