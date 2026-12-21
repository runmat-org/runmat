use super::*;

mod analytics;
pub(in crate::builtins::table) use analytics::{
    cell_group_atom, group_atom_is_missing, group_atom_label, GroupAtom,
};
mod clip;
pub(super) mod custom;
mod indexing;
mod properties;
mod rows;
mod row_names;
pub(crate) use row_names::extend_default_row_names;
mod selectors;
mod structure;
mod observations;
pub(in crate::builtins::table) mod row_append;
mod geometry;
pub(crate) use geometry::validate_persisted_tabular_geometry;
pub(crate) use geometry::validate_tabular_geometry;
pub(super) use geometry::{empty_height, height as geometry_height, remove_obsolete_height};
pub(crate) use observations::table_replace_observations_owned;
pub(crate) use observations::table_select_observations_owned;

pub use analytics::sortrows_table;
pub(crate) use analytics::sortrows_table_view;
#[cfg(feature = "plot-core")]
pub(crate) use analytics::{aggregate_heatmap_table, HeatmapAggregation};
pub(crate) use structure::table_replace_variables_like_owned;
pub use structure::{
    is_table_value, is_tabular_object, table_from_columns, table_height,
    table_replace_variables_like, table_variable_names_from_object, table_variables, table_width,
};

#[cfg(test)]
pub(super) use analytics::cell_key_string;
pub(super) use analytics::{groupsummary_impl, grpstats_impl, pivot_impl};
pub(crate) use clip::clip_tabular;
pub(super) use indexing::*;
pub(crate) use properties::*;
pub(in crate::builtins::table) use rows::temporal_row_fields;
use rows::{assign_rows, concatenate_numeric_columns, selected_row_times};
pub(crate) use rows::{select_rows, select_rows_in_context, selected_row_names, value_row_count};
pub(super) use selectors::one_based_to_zero;
pub(crate) use selectors::parse_data_variable_selector;
pub(crate) use selectors::parse_variable_selector_for_object;
pub(in crate::builtins::table) use selectors::tolerance_days;
pub(in crate::builtins::table) use selectors::{
    borrowed_text_equals, managed_data_variable_mask, DataVariableMask,
};
pub(crate) use structure::table_from_columns_with_properties;
pub(crate) use structure::table_variables_ref;
pub(crate) use structure::{empty_table_with_rows, table_from_columns_like};
pub(super) use structure::{
    into_table_object, into_timetable_object, is_tabular_class,
    table_from_columns_with_class_and_height, table_from_retained_columns_with_class,
    table_from_retained_columns_with_class_and_height, table_object,
};
pub(crate) use structure::{join_columns, publish_variable_changes};
