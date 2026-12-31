mod contract;
mod documentation;
mod entry;
mod sheetnames;
mod xlsfinfo;
pub use xlsfinfo::XLSFINFO_CATALOG_ENTRY;
pub use sheetnames::SHEETNAMES_CATALOG_ENTRY;
mod inference;
pub(super) const ENTRIES: &[&crate::BuiltinCatalogEntry] = &[
    &XLSREAD_CATALOG_ENTRY,
    &SHEETNAMES_CATALOG_ENTRY,
    &XLSFINFO_CATALOG_ENTRY,
];
#[cfg(test)]
mod tests;

pub use contract::*;
pub use entry::*;
