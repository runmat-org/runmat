//! Absolute edge comparisons must preserve the stored nanosecond component.

use super::{invalid, labels, regular, rendered_edge_labels, unique, validate_shape};
use super::{BuiltinResult, RootedValue, RuntimeContext};
use crate::builtins::{
    array::binning::interval, datetime::utc_instant_label, table::categorical_bin_column_with_shape,
};
use runmat_value::{zoned_datetime::ZonedArray, Value};

pub(super) async fn project(
    runtime: Option<&RuntimeContext>,
    source: ZonedArray<'_>,
    edges: ZonedArray<'_>,
    specification: &Value,
    include_right: bool,
) -> BuiltinResult<RootedValue> {
    validate_shape(edges.shape(), edges.len())?;
    let ordered = regular::observe_indices(runtime, edges.len(), |index| {
        edges
            .at(index)
            .map_err(invalid)?
            .ok_or_else(|| invalid("grouptransform: datetime edges cannot contain NaT"))
    })
    .await?;
    if ordered.windows(2).any(|pair| pair[0] >= pair[1]) {
        return Err(invalid(
            "grouptransform: datetime edges must be strictly increasing",
        ));
    }
    let assignments = regular::observe_indices(runtime, source.len(), |index| {
        Ok(source.at(index).map_err(invalid)?.and_then(|instant| {
            interval::assign(instant, &ordered, include_right, |left, right| {
                Some(left.cmp(&right))
            })
            .map(|bin| bin - 1)
        }))
    })
    .await?;
    let mut names = rendered_edge_labels(runtime, specification)?;
    // A repeated clock time or an abbreviated display format can give
    // different instants identical labels. UTC labels keep them distinct.
    if !unique(&names) {
        names = ordered.into_iter().map(utc_instant_label).collect();
    }
    let output = categorical_bin_column_with_shape(
        source.shape().to_vec(),
        assignments,
        labels(&names, include_right),
    )?;
    RootedValue::in_optional_context(output, runtime)
}
