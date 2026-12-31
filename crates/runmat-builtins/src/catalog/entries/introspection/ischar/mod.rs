use crate::*;
mod contract;
mod documentation;
#[cfg(test)]
mod tests;
pub use contract::*;

pub(super) const ENTRIES: &[&BuiltinCatalogEntry] = &[
    &ISCHAR_CATALOG_ENTRY,
    &ISFLOAT_CATALOG_ENTRY,
    &ISINTEGER_CATALOG_ENTRY,
];
