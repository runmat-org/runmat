use crate::*;
mod contract;
mod documentation;
#[cfg(test)]
mod tests;
pub use contract::*;

pub(super) const ENTRIES: &[&BuiltinCatalogEntry] =
    &[&ISOBJECT_CATALOG_ENTRY, &ISENUM_CATALOG_ENTRY];
