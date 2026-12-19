use crate::*;

mod grpstats;
mod groupsummary;
mod pivot;
mod variables;
mod joins;
mod apply;
mod custom;
pub use apply::{TableMapOption, TableMapOptions};
pub(crate) use custom::infer_custom_properties;
mod reshape;
mod resample;
pub use resample::TimeGridOptions;
pub use reshape::ReshapeOptions;
mod transformation;
pub use joins::JoinOptions;
pub use variables::{VariableEdit, VariableLayout, VariableOption};

pub(super) const ENTRIES: &[&BuiltinCatalogEntry] = &[
    &grpstats::ENTRY,
    &groupsummary::ENTRY,
    &pivot::ENTRY,
    &variables::REMOVE,
    &variables::RENAME,
    &variables::MOVE,
    &variables::ADD,
    &joins::INNER,
    &joins::OUTER,
    &reshape::STACK,
    &reshape::UNSTACK,
    &reshape::MERGE,
    &reshape::SPLIT,
    &reshape::CONVERT,
    &reshape::ROWS,
    &apply::VARFUN,
    &apply::ROWFUN,
    &custom::REMOVE,
    &resample::RETIME,
    &resample::SYNCHRONIZE,
];

pub use groupsummary::{
    GroupComputation, NumericSummaryMethod, GROUPSUMMARY_DESCRIPTOR, GROUPSUMMARY_EXTENSIONS,
    GROUPSUMMARY_INTEGER_CAPABILITIES, GROUPSUMMARY_INTEGER_CONTROL_EXTENSION,
    GROUPSUMMARY_RESIDENT_INPUT_EXTENSION,
};
pub use grpstats::{
    GRPSTATS_DESCRIPTOR, GRPSTATS_EXTENSIONS, GRPSTATS_INTEGER_ALPHA_EXTENSION,
    GRPSTATS_INTEGER_CAPABILITIES, GRPSTATS_INTEGER_DATA_EXTENSION,
    GRPSTATS_INTEGER_SELECTOR_EXTENSION, GRPSTATS_RESIDENT_INPUT_EXTENSION,
};
pub use pivot::{PIVOT_DESCRIPTOR, PIVOT_INTEGER_CAPABILITIES};
