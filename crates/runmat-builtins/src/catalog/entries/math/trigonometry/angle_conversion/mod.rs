mod radians;
mod deg2rad;
mod rad2deg;

pub use deg2rad::*;
pub use rad2deg::*;
pub use radians::AngleForm;

pub(super) const ENTRIES: &[&crate::BuiltinCatalogEntry] = &[
    &DEG2RAD_CATALOG_ENTRY,
    &RAD2DEG_CATALOG_ENTRY,
    &radians::COT,
    &radians::CSC,
    &radians::SEC,
    &radians::SECH,
    &radians::COTH,
    &radians::COTD,
    &radians::WRAP_PI,
    &radians::WRAP_TAU,
];
