mod contract;
mod facts;
mod file_datastore;
mod file_set;
mod image_datastore;
mod array_datastore;
mod parquet_datastore;
mod readall;
mod text_datastore;
pub use text_datastore::*;
mod rowfilter;
mod timerange;
mod withtol;
mod uitable;
mod vartype;
#[cfg(test)]
mod tests;

pub use array_datastore::*;
pub use file_datastore::*;
pub use file_set::*;
pub use image_datastore::{
    AUGMENTED_IMAGE_DATASTORE_CLASS, COMBINED_DATASTORE_CLASS, IMAGE_DATASTORE_CLASS,
    SEQUENTIAL_DATASTORE_CLASS, TRANSFORMED_DATASTORE_CLASS,
};
pub use parquet_datastore::*;
pub use readall::*;
pub use rowfilter::*;
pub use timerange::*;
pub use uitable::*;
pub use vartype::*;

pub(super) const ENTRIES: &[&crate::BuiltinCatalogEntry] = &[
    &TIMERANGE_ENTRY,
    &withtol::ENTRY,
    &VARTYPE_ENTRY,
    &ROWFILTER_ENTRY,
    &rowfilter::ROWFILTER_METHODS[0],
    &rowfilter::ROWFILTER_METHODS[1],
    &rowfilter::ROWFILTER_METHODS[2],
    &rowfilter::ROWFILTER_METHODS[3],
    &rowfilter::ROWFILTER_METHODS[4],
    &rowfilter::ROWFILTER_METHODS[5],
    &rowfilter::ROWFILTER_METHODS[6],
    &rowfilter::ROWFILTER_METHODS[7],
    &rowfilter::ROWFILTER_METHODS[8],
    &rowfilter::ROWFILTER_METHODS[9],
    &ARRAY_DATASTORE_ENTRY,
    &FILE_DATASTORE_ENTRY,
    &TEXT_DATASTORE_ENTRY,
    &DATASTORE_ENTRY,
    &FILE_SET_ENTRY,
    &PARQUET_DATASTORE_ENTRY,
    &PARQUET_DATASTORE_HASDATA_ENTRY,
    &PARQUET_DATASTORE_PREVIEW_ENTRY,
    &PARQUET_DATASTORE_READ_ENTRY,
    &PARQUET_DATASTORE_READALL_ENTRY,
    &PARQUET_DATASTORE_RESET_ENTRY,
    &READALL_ENTRY,
    &UITABLE_ENTRY,
];

pub(super) const DATASTORE_ENTRIES: &[&crate::BuiltinCatalogEntry] = image_datastore::ENTRIES;
