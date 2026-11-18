mod contract;
mod documentation;
mod entry;
mod inference;
mod perl;

pub use contract::{SYSTEM_DESCRIPTOR, SYSTEM_INTEGER_AUDIT};
pub use entry::SYSTEM_CATALOG_ENTRY;
pub use perl::{PERL_CATALOG_ENTRY, PERL_DESCRIPTOR};

pub(super) const ENTRIES: &[&crate::BuiltinCatalogEntry] =
    &[&SYSTEM_CATALOG_ENTRY, &PERL_CATALOG_ENTRY];
