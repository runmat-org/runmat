//! Datetime interval edges retain civil or absolute ordering and formatting.

use std::collections::HashSet;

use crate::builtins::array::binning::interval;
use crate::builtins::datetime::{datetime_string_array_in, naive_from_datenum};
use runmat_value::zoned_datetime::ZonedArray;
use runmat_value::Value;

use super::{
    calendar::{datetime_object, source_serials},
    invalid, regular, BuiltinResult, RootedValue, RuntimeContext,
};

mod zoned;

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
    let source_instants =
        ZonedArray::from_object(datetime_object(value, "datetime edges")?).map_err(invalid)?;
    let edge_instants = ZonedArray::from_object(datetime_object(specification, "datetime edges")?)
        .map_err(invalid)?;
    match (source_instants, edge_instants) {
        (Some(source), Some(edges)) => {
            return zoned::project(runtime, source, edges, specification, include_right).await;
        }
        (None, None) => {}
        _ => return Err(invalid("grouptransform: grouping values and edges must both have a time zone or both be unzoned")),
    }
    let edge_tensor = source_serials(specification, "datetime edges")?;
    let edges = edge_tensor
        .as_f64_slice()
        .ok_or_else(|| invalid("grouptransform: invalid datetime edge storage"))?;
    validate_shape(edge_tensor.shape(), edges.len())?;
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
    let names = edge_labels(runtime, specification, edges)?;
    regular::publish(runtime, source, assignments, labels(&names, include_right))
}

fn validate_shape(shape: &[usize], len: usize) -> BuiltinResult<()> {
    if !(2..=1_000_001).contains(&len)
        || crate::builtins::common::shape::effective_rank(shape) > 2
        || (shape.first().copied().unwrap_or(1) > 1 && shape.get(1).copied().unwrap_or(1) > 1)
    {
        return Err(invalid(
            "grouptransform: datetime edges must be a vector of 2 to 1000001 values",
        ));
    }
    Ok(())
}

fn labels(names: &[String], include_right: bool) -> Vec<String> {
    names
        .windows(2)
        .enumerate()
        .map(|(index, pair)| {
            interval::label(&pair[0], &pair[1], index, names.len() - 1, include_right)
        })
        .collect()
}

fn rendered_edge_labels(
    runtime: Option<&RuntimeContext>,
    value: &Value,
) -> BuiltinResult<Vec<String>> {
    let rendered = datetime_string_array_in(value, runtime)?
        .ok_or_else(|| invalid("grouptransform: invalid datetime edge labels"))?;
    rendered
        .data()
        .iter()
        .map(|label| {
            label
                .as_str()
                .map(str::to_owned)
                .ok_or_else(|| invalid("grouptransform: missing datetime edge label"))
        })
        .collect()
}

fn edge_labels(
    runtime: Option<&RuntimeContext>,
    value: &Value,
    edges: &[f64],
) -> BuiltinResult<Vec<String>> {
    let labels = rendered_edge_labels(runtime, value)?;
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

/// Duration grouping values binned by a vector of duration edges
/// (www.mathworks.com/help/matlab/ref/grouptransform.html "groupbins").
pub(super) async fn project_duration(
    runtime: Option<&RuntimeContext>,
    value: &Value,
    specification: &Value,
    include_right: bool,
) -> BuiltinResult<RootedValue> {
    use crate::builtins::duration::duration_tensor_from_duration_value;
    let edge_tensor = duration_tensor_from_duration_value(specification)?;
    let edges = edge_tensor
        .as_f64_slice()
        .ok_or_else(|| invalid("grouptransform: invalid duration edge storage"))?;
    validate_shape(edge_tensor.shape(), edges.len())?;
    if edges
        .windows(2)
        .any(|pair| pair[0].partial_cmp(&pair[1]) != Some(std::cmp::Ordering::Less))
    {
        return Err(invalid(
            "grouptransform: duration edges must be strictly increasing and cannot contain NaN",
        ));
    }
    let (source, assignments) = regular::observe(
        runtime,
        || duration_tensor_from_duration_value(value),
        |value| {
            Ok(
                interval::assign(value, edges, include_right, |a, b| a.partial_cmp(&b))
                    .map(|bin| bin - 1),
            )
        },
    )
    .await?;
    let rendered = super::super::builtin(runtime, "string", vec![specification.clone()]).await?;
    let names = match rendered.value() {
        Value::StringArray(array) => array
            .data()
            .iter()
            .map(|label| {
                label
                    .as_str()
                    .map(str::to_owned)
                    .ok_or_else(|| invalid("grouptransform: missing duration edge label"))
            })
            .collect::<BuiltinResult<Vec<_>>>()?,
        Value::String(label) => vec![label
            .as_str()
            .map(str::to_owned)
            .ok_or_else(|| invalid("grouptransform: missing duration edge label"))?],
        _ => return Err(invalid("grouptransform: invalid duration edge labels")),
    };
    if !unique(&names) {
        return Err(invalid(
            "grouptransform: duration edges exceed the precision of their display format",
        ));
    }
    regular::publish(runtime, source, assignments, labels(&names, include_right))
}
