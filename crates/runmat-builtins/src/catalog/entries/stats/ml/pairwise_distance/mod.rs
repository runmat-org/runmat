mod contract;
mod inference;
mod legacy_dist;
mod options;
mod pdist;
mod pdist2;

pub use contract::*;
pub use legacy_dist::*;
pub use options::{DistanceControlKind, DistanceMetricKind, DistanceSelectionKind};
pub use pdist::PDIST_CATALOG_ENTRY;
pub use pdist2::PDIST2_CATALOG_ENTRY;

pub(super) fn extend_entries(values: &mut Vec<&'static crate::BuiltinCatalogEntry>) {
    legacy_dist::extend_entries(values);
    values.extend(pdist::ENTRIES.iter().copied());
    values.extend(pdist2::ENTRIES.iter().copied());
}
