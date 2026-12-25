//! Array summaries, absolute deviation and standardized sample moments.
mod data_summary;
mod inference;
mod policy;
mod mad;
mod skewness;
mod kurtosis;

pub use data_summary::{SUMMARY_CATALOG_ENTRY, SUMMARY_DESCRIPTOR};
pub use kurtosis::*;
pub use mad::*;
pub use policy::{moment_flag_from_f64, MomentControl, MomentOptions};
pub use skewness::*;

pub(super) const ENTRIES: &[&crate::BuiltinCatalogEntry] = &[
    &SUMMARY_CATALOG_ENTRY,
    &MAD_CATALOG_ENTRY,
    &SKEWNESS_CATALOG_ENTRY,
    &KURTOSIS_CATALOG_ENTRY,
];
