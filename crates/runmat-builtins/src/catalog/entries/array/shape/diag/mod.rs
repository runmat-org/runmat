mod descriptor;
mod documentation;
mod entry;
mod form;
mod inference;

pub use descriptor::*;
pub use entry::*;
pub use form::{diag_float_offset, DiagForm, DiagFormError, DiagOptions, DiagTemplate};
pub(super) const ENTRIES: &[&crate::BuiltinCatalogEntry] = &[&DIAG_CATALOG_ENTRY];
