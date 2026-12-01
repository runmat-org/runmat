//! Loss functions for deep-learning arrays.

mod crossentropy;
mod regression;

pub use crossentropy::*;
pub use regression::LOSS_INVALID_INPUT;

pub(super) const ENTRIES: &[&crate::BuiltinCatalogEntry] = &[
    &crossentropy::CROSSENTROPY_CATALOG_ENTRY,
    &regression::MSE_CATALOG_ENTRY,
    &regression::L1LOSS_CATALOG_ENTRY,
    &regression::L2LOSS_CATALOG_ENTRY,
    &regression::HUBER_CATALOG_ENTRY,
    &regression::CTC_CATALOG_ENTRY,
];
