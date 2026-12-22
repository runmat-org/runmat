mod inference;
mod bandwidth;
mod ishermitian;
mod issymmetric;
mod isdiag;
mod istril;
mod istriu;
mod ordering;
mod symamd;
mod symbolic;
mod symrcm;

pub use bandwidth::*;
pub use isdiag::*;
pub use ishermitian::*;
pub use issymmetric::*;
pub use istril::*;
pub use istriu::*;
pub use ordering::*;
pub use symamd::*;
pub use symbolic::*;
pub use symrcm::*;

pub(super) fn extend_entries(entries: &mut Vec<&'static crate::BuiltinCatalogEntry>) {
    entries.extend([
        &BANDWIDTH_CATALOG_ENTRY,
        &ISHERMITIAN_CATALOG_ENTRY,
        &ISSYMMETRIC_CATALOG_ENTRY,
        &ISDIAG_CATALOG_ENTRY,
        &ISTRIL_CATALOG_ENTRY,
        &ISTRIU_CATALOG_ENTRY,
        &AMD_CATALOG_ENTRY,
        &COLAMD_CATALOG_ENTRY,
        &DISSECT_CATALOG_ENTRY,
        &SYMAMD_CATALOG_ENTRY,
        &ETREE_CATALOG_ENTRY,
        &SYMBFACT_CATALOG_ENTRY,
        &SYMRCM_CATALOG_ENTRY,
    ]);
}
