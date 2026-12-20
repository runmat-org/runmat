mod function;
pub use function::FPLOT_CATALOG_ENTRY;
mod contract;
mod declarations;
mod documentation;
mod inference;
#[cfg(test)]
mod tests;

pub use self::contract::*;
pub use self::declarations::*;

pub(super) fn extend_entries(values: &mut Vec<&'static crate::BuiltinCatalogEntry>) {
    values.push(&FPLOT_CATALOG_ENTRY);
    values.extend(declarations::ENTRIES.iter().copied());
}
