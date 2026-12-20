mod nthroot;
pub use nthroot::*;
mod realsqrt;
mod sqrt;

pub use realsqrt::*;
pub use sqrt::*;

pub(super) const ENTRIES: &[&crate::BuiltinCatalogEntry] = &[
    &NTHROOT_CATALOG_ENTRY,
    &SQRT_CATALOG_ENTRY,
    &REALSQRT_CATALOG_ENTRY,
];
