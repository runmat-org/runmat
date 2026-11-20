//! Datetime interval edges retain their civil ordering and formatting.

use std::collections::HashSet;

use crate::builtins::array::binning::interval;
use crate::builtins::datetime::{datetime_string_array, naive_from_datenum};
use runmat_value::Value;

use super::{
    calendar::source_serials, invalid, regular, BuiltinResult, RootedValue, RuntimeContext,
};

pub(super) async fn project(
    runtime: Option<&RuntimeContext>,
    value: &Value,
    specification: &Value,
    include_right: bool,
) -> BuiltinResult<RootedValue> {
    crate::context::host_allocation::require_unbounded_workspace(
        runtime,
        "grouptransform",
        "datetime interval planning needs an unrestricted workspace",
    )?;
    let edge_tensor = source_serials(specification, "datetime edges")?;
    let edges = edge_tensor
        .as_f64_slice()
        .ok_or_else(|| invalid("grouptransform: invalid datetime edge storage"))?;
    if !(2..=1_000_001).contains(&edges.len())
        || crate::builtins::common::shape::effective_rank(edge_tensor.shape()) > 2
        || (edge_tensor.rows() > 1 && edge_tensor.cols() > 1)
    {
        return Err(invalid(
            "grouptransform: datetime edges must be a vector of 2 to 1000001 values",
        ));
    }
    if edges
        .windows(2)
        .any(|pair| pair[0].partial_cmp(&pair[1]) != Some(std::cmp::Ordering::Less))
    {
        return Err(invalid(
            "grouptransform: datetime edges must be strictly increasing and cannot contain NaT",
        ));
    }
    let (source, assignments) = regular::observe(
        runtime,
        || source_serials(value, "datetime edges"),
        |value| {
            Ok(
                interval::assign(value, edges, include_right, |a, b| a.partial_cmp(&b))
                    .map(|bin| bin - 1),
            )
        },
    )
    .await?;
    let names = edge_labels(specification, edges)?;
    let categories = names
        .windows(2)
        .enumerate()
        .map(|(index, pair)| {
            interval::label(&pair[0], &pair[1], index, names.len() - 1, include_right)
        })
        .collect();
    regular::publish(runtime, source, assignments, categories)
}

fn edge_labels(value: &Value, edges: &[f64]) -> BuiltinResult<Vec<String>> {
    let rendered = datetime_string_array(value)?
        .ok_or_else(|| invalid("grouptransform: invalid datetime edge labels"))?;
    let labels = rendered
        .data()
        .iter()
        .map(|label| {
            label
                .as_str()
                .map(str::to_owned)
                .ok_or_else(|| invalid("grouptransform: missing datetime edge label"))
        })
        .collect::<BuiltinResult<Vec<_>>>()?;
    if unique(&labels) {
        return Ok(labels);
    }
    // A date-only presentation can hide multiple distinct edges on one day.
    let labels = edges
        .iter()
        .map(|&edge| {
            if edge.is_infinite() {
                return Ok(if edge.is_sign_positive() {
                    "Inf"
                } else {
                    "-Inf"
                }
                .to_owned());
            }
            Ok(naive_from_datenum(edge)?
                .format("%Y-%m-%d %H:%M:%S%.f")
                .to_string())
        })
        .collect::<BuiltinResult<Vec<_>>>()?;
    if unique(&labels) {
        Ok(labels)
    } else {
        Err(invalid(
            "grouptransform: datetime edges exceed the supported civil time precision",
        ))
    }
}

fn unique(labels: &[String]) -> bool {
    let mut seen = HashSet::with_capacity(labels.len());
    labels.iter().all(|label| seen.insert(label))
}
