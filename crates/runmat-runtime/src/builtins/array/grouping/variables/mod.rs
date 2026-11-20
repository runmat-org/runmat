//! Grouping-variable normalization shared by grouping operations.

mod categorical;
mod column;
mod labels;
mod numeric;
mod observations;
mod retained;
mod temporal;
mod text;

pub(crate) use column::{
    columns_for_observations, columns_from_arguments, columns_from_value, GroupColumn,
};
pub(crate) use labels::{label_columns, select_group_rows};
pub(crate) use observations::build_index;

mod error;
pub(crate) use error::{VariableError, VariableResult};
