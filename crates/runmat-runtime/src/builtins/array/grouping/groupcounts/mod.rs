//! Group counts for array and tabular grouping data.

mod bins;
mod empty_groups;
mod error;
mod execute;
mod extensions;
mod input;
mod options;
mod output;

#[cfg(test)]
mod tests;

use runmat_macros::runtime_builtin;
use runmat_value::Value;

use crate::BuiltinResult;

pub(super) fn apply_numeric_group_bins(
    columns: &mut [super::variables::GroupColumn],
    specification: &Value,
    include_right: bool,
) -> BuiltinResult<()> {
    let edge = if include_right {
        options::IncludedEdge::Right
    } else {
        options::IncludedEdge::Left
    };
    bins::apply(columns, std::slice::from_ref(specification), edge).map(|_| ())
}

pub(super) use bins::categorical_from_edges as numeric_group_edge_categories;

#[runtime_builtin(
    name = "groupcounts",
    binding_variant = "default",
    builtin_path = "crate::builtins::array::grouping::groupcounts"
)]
pub(crate) async fn groupcounts_builtin(
    first: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    execute::apply(first, rest).await
}
