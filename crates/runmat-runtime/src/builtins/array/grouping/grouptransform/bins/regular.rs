//! Project uniform or calendar-aligned intervals into ordinal keys.

use super::{invalid, BuiltinResult, RootedValue, RuntimeContext};
use crate::builtins::table::categorical_bin_column;
use runmat_value::{Tensor, Value};

const MAX_TEMPORAL_BINS: usize = 1_000_000;

#[derive(Clone, Copy)]
pub(super) struct Observation {
    pub(super) period: i64,
    pub(super) opening_edge: bool,
}

pub(super) async fn project(
    runtime: Option<&RuntimeContext>,
    source: impl FnOnce() -> BuiltinResult<Tensor>,
    include_right: bool,
    locate: impl Fn(f64) -> BuiltinResult<Option<Observation>>,
    label: impl Fn(i64, i64, i64) -> BuiltinResult<String>,
) -> BuiltinResult<RootedValue> {
    let (source, observations) = observe(runtime, source, locate).await?;
    let (assignments, categories) =
        bins(&observations, include_right, label, |period| Ok(period - 1))?;
    publish(runtime, source, assignments, categories)
}

pub(super) async fn observe<T>(
    runtime: Option<&RuntimeContext>,
    source: impl FnOnce() -> BuiltinResult<Tensor>,
    locate: impl Fn(f64) -> BuiltinResult<T>,
) -> BuiltinResult<(Tensor, Vec<T>)> {
    crate::context::host_allocation::require_unbounded_workspace(
        runtime,
        "grouptransform",
        "temporal bin planning needs an unrestricted workspace",
    )?;
    let source = source()?;
    let values = source
        .as_f64_slice()
        .ok_or_else(|| invalid("grouptransform: invalid temporal grouping storage"))?;
    let observations =
        observe_indices(runtime, values.len(), |index| locate(values[index])).await?;
    Ok((source, observations))
}

pub(super) async fn observe_indices<T>(
    runtime: Option<&RuntimeContext>,
    count: usize,
    mut locate: impl FnMut(usize) -> BuiltinResult<T>,
) -> BuiltinResult<Vec<T>> {
    let mut observations = Vec::with_capacity(count);
    let mut cooperation = runtime.map(RuntimeContext::cpu_cooperation);
    for first in (0..count).step_by(4096) {
        let end = first.saturating_add(4096).min(count);
        for index in first..end {
            observations.push(locate(index)?);
        }
        if let Some(service) = &mut cooperation {
            service
                .checkpoint((end - first) as u64)
                .await
                .map_err(|cause| cause.into_runtime_error_in_context(runtime))?;
        }
    }
    Ok(observations)
}

pub(super) fn bounds(observations: &[Option<Observation>]) -> Option<(i64, i64)> {
    observations.iter().flatten().fold(None, |limits, row| {
        Some(match limits {
            None => (row.period, row.period),
            Some((first, last)) => (i64::min(first, row.period), i64::max(last, row.period)),
        })
    })
}

pub(super) fn publish(
    runtime: Option<&RuntimeContext>,
    source: Tensor,
    assignments: Vec<Option<usize>>,
    categories: Vec<String>,
) -> BuiltinResult<RootedValue> {
    RootedValue::in_optional_context(
        categorical_bin_column(&Value::Tensor(source), assignments, categories)?,
        runtime,
    )
}

pub(super) fn bins(
    observations: &[Option<Observation>],
    include_right: bool,
    label: impl Fn(i64, i64, i64) -> BuiltinResult<String>,
    preceding: impl Fn(i64) -> BuiltinResult<i64>,
) -> BuiltinResult<(Vec<Option<usize>>, Vec<String>)> {
    let Some((first, last)) = bounds(observations) else {
        return Ok((vec![None; observations.len()], Vec::new()));
    };
    last.checked_sub(first)
        .and_then(|width| width.checked_add(1))
        .and_then(|count| usize::try_from(count).ok())
        .filter(|&count| count <= MAX_TEMPORAL_BINS)
        .ok_or_else(|| invalid("grouptransform: temporal bin range is too large"))?;

    let assignments = observations
        .iter()
        .map(|row| {
            row.map(|row| -> BuiltinResult<usize> {
                // The first interval includes its outer edge under either rule.
                let period = if include_right && row.opening_edge && row.period > first {
                    preceding(row.period)?.max(first)
                } else {
                    row.period
                };
                Ok((period - first) as usize)
            })
            .transpose()
        })
        .collect::<BuiltinResult<_>>()?;
    let categories = (first..=last)
        .map(|period| label(period, first, last))
        .collect::<BuiltinResult<Vec<_>>>()?;
    Ok((assignments, categories))
}
