//! Selected session receiver and immutable source binding for datastore methods.
use super::*;
use crate::builtins::table::import::PreparedParquetInput;
use runmat_value::{
    ParquetDatastoreCursorError, ParquetDatastorePosition, ParquetDatastoreSource,
    ParquetDatastoreTransaction,
};

#[path = "methods.rs"]
pub(in crate::builtins::table::builtins::tall) mod methods;

pub(super) fn snapshot(source: &Value, caller: &'static str) -> BuiltinResult<ObjectInstance> {
    let Value::HandleObject(handle) = source else {
        return Err(invalid(caller));
    };
    if !handle.class_name.is(PARQUET_DATASTORE_CLASS) || !crate::is_handle_valid(handle) {
        return Err(invalid(caller));
    }
    runmat_gc::gc_with_value(&handle.target, |value| match value {
        Value::Object(descriptor)
            if descriptor.is_class(PARQUET_DATASTORE_CLASS)
                && descriptor.parquet_datastore_cursor().is_some() =>
        {
            Some(descriptor.clone())
        }
        _ => None,
    })
    .ok()
    .flatten()
    .ok_or_else(|| invalid(caller))
}

pub(super) fn begin<'a>(
    runtime: &RuntimeContext,
    allocation: &CapturedHostAllocation,
    descriptor: &'a ObjectInstance,
    caller: &'static str,
) -> BuiltinResult<(
    ParquetDatastoreTransaction<'a>,
    std::sync::Arc<ParquetDatastoreSource>,
)> {
    allocation
        .check(runtime)
        .map_err(|source| allocation_error(runtime, caller, source))?;
    if allocation.is_managed() {
        return Err(error(
            caller,
            "RunMat:parquetDatastore:ManagedUnsupported",
            "the selected Arrow workspace requires unrestricted host allocation",
        ));
    }
    let transaction = descriptor
        .parquet_datastore_cursor()
        .ok_or_else(|| invalid(caller))?
        .begin(&runtime.session_lease())
        .map_err(|cause| owner_error(caller, cause))?;
    let input = SelectedPinnedInputView::capture().map_err(|source| filesystem(caller, source))?;
    let generation = input
        .input_generation()
        .map_err(|source| filesystem(caller, source))?;
    let authored_locations = super::super::input::authored_locations(descriptor)?;
    let source = if let Some(source) = transaction.source() {
        if !source.generation.ptr_eq(&generation) || authored_locations != source.authored_locations
        {
            return Err(owner_error(
                caller,
                ParquetDatastoreCursorError::ChangedSource,
            ));
        }
        source.clone()
    } else {
        let paths = super::super::input::resolve_parquet_locations(&input, &authored_locations)?;
        std::sync::Arc::new(ParquetDatastoreSource {
            generation,
            authored_locations,
            paths,
        })
    };
    Ok((transaction, source))
}

pub(super) fn before_publication(
    authority: &BatchAuthority<'_>,
    receiver: &Value,
    descriptor: &ObjectInstance,
    caller: &'static str,
) -> BuiltinResult<()> {
    authority.check()?;
    if !snapshot(receiver, caller)?.shares_generation_with(descriptor) {
        return Err(owner_error(
            caller,
            ParquetDatastoreCursorError::ChangedSource,
        ));
    }
    Ok(())
}

pub(super) fn owner_error(
    caller: &'static str,
    cause: ParquetDatastoreCursorError,
) -> crate::RuntimeError {
    use ParquetDatastoreCursorError::*;
    let (identifier, message) = match cause {
        ForeignSession => (
            "RunMat:parquetDatastore:ForeignSession",
            "the cursor belongs to a different or retired session",
        ),
        InFlight => (
            "RunMat:parquetDatastore:Busy",
            "another operation is using this datastore cursor",
        ),
        Retired => (
            "RunMat:parquetDatastore:Retired",
            "the datastore cursor is no longer available",
        ),
        ChangedSource => (
            "RunMat:tall:StaleInput",
            "the datastore no longer has its original immutable inputs or properties",
        ),
        InvalidAdvance => (
            "RunMat:parquetDatastore:InvalidAdvance",
            "the reader did not advance its exact datastore position",
        ),
    };
    error(caller, identifier, message)
}

pub(super) async fn first_unit<'input>(
    authority: &'input BatchAuthority<'_>,
    paths: &[PathBuf],
    options: locations::Options,
    position: ParquetDatastorePosition,
    unit: ReadUnit,
    caller: &'static str,
) -> BuiltinResult<Option<(PreparedParquetInput<'input>, ParquetDatastorePosition)>> {
    let mut locations = locations::Cursor::new(paths, options);
    let mut file_index = 0usize;
    while let Some(path) = authority
        .guard(locations.next(&authority.input, authority.runtime))
        .await?
    {
        if file_index >= position.file {
            let file = authority
                .guard(async {
                    authority
                        .input
                        .file(&path)
                        .await
                        .map_err(|source| filesystem(caller, source))
                })
                .await?;
            let (group, row) = if file_index == position.file {
                (position.row_group, position.row)
            } else {
                (0, 0)
            };
            let check = || authority.check();
            let prepared = authority
                .guard(PreparedParquetInput::open(
                    authority.runtime,
                    authority.allocation,
                    file,
                    &check,
                ))
                .await?;
            if let Some(row_group) = prepared.first_available_unit(group, row, unit, &check)? {
                authority.check()?;
                return Ok(Some((
                    prepared,
                    ParquetDatastorePosition {
                        file: file_index,
                        row_group,
                        row: if row_group == group { row } else { 0 },
                    },
                )));
            }
        }
        file_index = file_index
            .checked_add(1)
            .ok_or_else(|| owner_error(caller, ParquetDatastoreCursorError::InvalidAdvance))?;
    }
    Ok(None)
}
