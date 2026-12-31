use crate::*;
mod contract;
mod documentation;
#[cfg(test)]
mod tests;
pub use contract::*;

pub(super) const ENTRIES: &[&BuiltinCatalogEntry] = &[&ISSTRING_CATALOG_ENTRY];
