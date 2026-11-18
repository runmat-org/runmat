mod contract;
mod control;
mod documentation;
mod entry;
mod inference;
mod writer;
#[cfg(test)]
mod tests;
pub use contract::*;
pub(super) use control::scalar_text_input;
pub use control::*;
pub use entry::*;
pub use writer::{ParquetWriteControl, PARQUETWRITE_CATALOG_ENTRY, PARQUETWRITE_IO_ERROR};
pub(super) const ENTRIES: &[&crate::BuiltinCatalogEntry] =
    &[&PARQUETREAD_CATALOG_ENTRY, &PARQUETWRITE_CATALOG_ENTRY];
