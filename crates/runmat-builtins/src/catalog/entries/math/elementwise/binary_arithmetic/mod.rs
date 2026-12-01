mod contract;
mod documentation;
mod inference;
mod ldivide;
mod minus;
mod plus;
mod power;
mod rdivide;
mod routing;
mod times;
mod unary;

use crate::BuiltinCatalogEntry;

pub(in crate::catalog) use routing::{
    infer_binary_arithmetic, infer_binary_arithmetic_fusion_fact,
};

pub use ldivide::*;
pub use minus::*;
pub use plus::*;
pub use power::*;
pub use rdivide::*;
pub use times::*;
pub use unary::*;

pub(super) const ENTRIES: &[&BuiltinCatalogEntry] = &[
    ldivide::ldivide_entry(),
    minus::minus_entry(),
    power::power_entry(),
    plus::plus_entry(),
    rdivide::rdivide_entry(),
    times::times_entry(),
    &unary::UPLUS_CATALOG_ENTRY,
    &unary::UMINUS_CATALOG_ENTRY,
    &unary::DURATION_UPLUS_CATALOG_ENTRY,
    &unary::DURATION_UMINUS_CATALOG_ENTRY,
    &unary::CALENDAR_DURATION_UPLUS_CATALOG_ENTRY,
    &unary::CALENDAR_DURATION_UMINUS_CATALOG_ENTRY,
    &unary::TABLE_UPLUS_CATALOG_ENTRY,
    &unary::TABLE_UMINUS_CATALOG_ENTRY,
    &unary::TIMETABLE_UPLUS_CATALOG_ENTRY,
    &unary::TIMETABLE_UMINUS_CATALOG_ENTRY,
];
