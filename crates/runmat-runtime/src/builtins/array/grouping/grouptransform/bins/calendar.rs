//! Calendar-year grouping through the existing civil datetime component.

use super::{builtin, invalid, BuiltinResult, RootedValue, RuntimeContext};
use crate::builtins::table::categorical_bin_column;
use runmat_value::Value;

const MAX_CALENDAR_BINS: usize = 1_000_000;

pub(super) async fn year(
    runtime: Option<&RuntimeContext>,
    value: &Value,
    include_right: bool,
) -> BuiltinResult<RootedValue> {
    if !matches!(value, Value::Object(object)
        if object.is_class(runmat_types::standard::DATETIME)
        && object.selected_class().is_none()
        && !object.has_native_payload())
    {
        return Err(invalid(
            "grouptransform: 'year' requires built-in datetime grouping values",
        ));
    }
    if include_right {
        return Err(invalid(
            "grouptransform: calendar-year bins require IncludedEdge='left'",
        ));
    }
    let years = builtin(runtime, "year", vec![value.clone()]).await?;
    crate::context::host_allocation::require_unbounded_workspace(
        runtime,
        "grouptransform",
        "calendar bin planning needs an unrestricted workspace",
    )?;
    let components = match years.value() {
        Value::Num(value) => std::slice::from_ref(value),
        Value::Tensor(values) => values.as_f64_slice().ok_or_else(invalid_component)?,
        _ => return Err(invalid_component()),
    };
    let mut limits = None;
    for &value in components {
        if let Some(year) = iso_year(value)? {
            limits = Some(match limits {
                None => (year, year),
                Some((first, last)) => (i32::min(first, year), i32::max(last, year)),
            });
        }
    }
    let (assignments, categories) = match limits {
        None => (vec![None; components.len()], Vec::new()),
        Some((first, last)) => {
            let count = usize::try_from(i64::from(last) - i64::from(first) + 1)
                .ok()
                .filter(|&count| count <= MAX_CALENDAR_BINS)
                .ok_or_else(|| invalid("grouptransform: calendar-year bin range is too large"))?;
            let assignments = components
                .iter()
                .map(|&value| {
                    let Some(year) = iso_year(value)? else {
                        return Ok(None);
                    };
                    usize::try_from(i64::from(year) - i64::from(first))
                        .ok()
                        .filter(|&index| index < count)
                        .map(Some)
                        .ok_or_else(invalid_component)
                })
                .collect::<BuiltinResult<Vec<_>>>()?;
            let categories = (first..=last).map(year_label).collect();
            (assignments, categories)
        }
    };
    RootedValue::in_optional_context(
        categorical_bin_column(years.value(), assignments, categories)?,
        runtime,
    )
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

fn year_label(year: i32) -> String {
    if year < 0 {
        format!("-{:04}", year.unsigned_abs())
    } else {
        format!("{year:04}")
    }
}

fn invalid_component() -> crate::RuntimeError {
    invalid("grouptransform: invalid ISO year component")
}
