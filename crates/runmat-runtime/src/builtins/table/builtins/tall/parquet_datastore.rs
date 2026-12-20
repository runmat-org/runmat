//! Evaluate built-in Parquet datastore plans through the shared Arrow importer.
use super::input::{FileInput, InputOwner};
use super::{
    allocation_error, error,
    input::{filesystem, locations, BatchAuthority},
    suffix::Suffix,
};
use crate::builtins::table::{
    builtins::constructors::array_datastore_positive_double_integer,
    import::{DatastoreProjectionOptions, PinnedParquetBatches, ReadSelection, ReadUnit},
    prelude::PARQUET_DATASTORE_CLASS,
};
use crate::context::{host_allocation::CapturedHostAllocation, RuntimeContext};
use crate::execution::RootedValue;
use crate::BuiltinResult;
use runmat_types::EffectKind;
use runmat_value::{DeferredTallPlan, ObjectInstance, Value};
use std::{path::PathBuf, sync::Weak};

pub(super) mod cursor;
mod files_store;
mod parallel_read;
pub(super) use files_store::read_property as read_inventory_property;
pub(crate) use files_store::{needs_prepared_store, prepare_metadata_store};

pub(in crate::builtins::table::builtins) async fn variable_names(
    runtime: &RuntimeContext,
    receiver: &Value,
) -> BuiltinResult<Vec<String>> {
    projected_variable_names(runtime, receiver, false, "rowfilter", |_, _, names| {
        Ok(names)
    })
    .await
}

async fn projected_variable_names<T>(
    runtime: &RuntimeContext,
    receiver: &Value,
    selected_only: bool,
    caller: &'static str,
    prepare_output: impl FnOnce(
        &ObjectInstance,
        &CapturedHostAllocation,
        Vec<String>,
    ) -> BuiltinResult<T>,
) -> BuiltinResult<T> {
    runtime
        .service_ports()
        .require_selected_local_effect(EffectKind::FilesystemRead)?;
    let allocation = CapturedHostAllocation::capture(runtime)
        .map_err(|cause| allocation_error(runtime, caller, cause))?;
    let receiver = RootedValue::in_captured_context(receiver.clone(), runtime, &allocation)?;
    runtime
        .scope(async {
            let descriptor = cursor::snapshot(receiver.value(), caller)?;
            let controls = DatastoreProjectionOptions::from_descriptor(&descriptor)?;
            let (transaction, source) = cursor::begin(runtime, &allocation, &descriptor, caller)?;
            let authority =
                BatchAuthority::<FileInput>::capture(runtime, &allocation, &source.generation)?;
            let mut paths = locations::Cursor::new(
                &source.paths,
                locations::Options::parquet(&descriptor, caller)?,
            );
            let file = authority
                .guard(paths.next_file(&authority.input, runtime, caller))
                .await?
                .ok_or_else(|| invalid(caller))?;
            let names = authority
                .guard(PinnedParquetBatches::variable_names(
                    runtime,
                    &allocation,
                    &file,
                    &controls,
                    selected_only,
                    &|| authority.check(),
                ))
                .await?;
            let output = prepare_output(&descriptor, &allocation, names)?;
            cursor::before_publication(&authority, receiver.value(), &descriptor, caller)?;
            drop(file);
            drop(paths);
            drop(authority);
            transaction
                .observe(source)
                .map_err(|cause| cursor::owner_error(caller, cause))?;
            Ok(output)
        })
        .await
}

pub(super) async fn read_variable_property(
    runtime: Option<&RuntimeContext>,
    handle: &runmat_value::HandleRef,
    field: &'static str,
) -> BuiltinResult<RootedValue> {
    const CALLER: &str = "parquetDatastore";
    let runtime = runtime.ok_or_else(|| {
        error(
            CALLER,
            "RunMat:parquetDatastore:InventoryContextRequired",
            "Parquet variable names require the original selected native workspace",
        )
    })?;
    let receiver = Value::HandleObject(handle.clone());
    let selected_only = field == "SelectedVariableNames";
    projected_variable_names(
        runtime,
        &receiver,
        selected_only,
        CALLER,
        |descriptor, allocation, names| {
            let cell = !selected_only
                || !matches!(
                    descriptor.property(field),
                    Some(Value::String(_) | Value::StringArray(_))
                );
            let value = files_store::names_array(&names, cell, false)?;
            RootedValue::in_captured_context(value, runtime, allocation)
        },
    )
    .await
}

pub(super) fn capture(
    runtime: &RuntimeContext,
    allocation: &CapturedHostAllocation,
    receiver: &Value,
) -> BuiltinResult<DeferredTallPlan> {
    let _scope = runtime.enter();
    let descriptor = cursor::snapshot(receiver, "tall")?;
    let _batch_size = descriptor_batch_rows(runtime, &descriptor, "tall")?;
    let controls = DatastoreProjectionOptions::from_descriptor(&descriptor)?;
    let (transaction, source) = cursor::begin(runtime, allocation, &descriptor, "tall")?;
    let authority = BatchAuthority::<FileInput>::capture(runtime, allocation, &source.generation)?;
    let retained = Value::Object(descriptor.clone());
    runmat_value::validate_no_transient_sequence(&retained).map_err(|source| {
        crate::runtime_error::semantic_error_with_source(
            "RunMat:tall:InvalidSource",
            "tall: cannot retain a transient parquet source",
            source,
        )
    })?;
    let plan = DeferredTallPlan::parquet_datastore(
        runtime.session_lease(),
        retained,
        source.generation.clone(),
        source.paths.clone(),
        controls.output_class(),
    );
    cursor::before_publication(&authority, receiver, &descriptor, "tall")?;
    drop(authority);
    transaction
        .observe(source)
        .map_err(|cause| cursor::owner_error("tall", cause))?;
    Ok(plan)
}

pub(super) async fn evaluate(
    runtime: &RuntimeContext,
    allocation: &CapturedHostAllocation,
    descriptor: &Value,
    generation: &Weak<()>,
    paths: &[PathBuf],
    suffix_rows: Option<usize>,
) -> BuiltinResult<RootedValue> {
    let Value::Object(descriptor) = descriptor else {
        return Err(invalid("gather"));
    };
    scan(
        runtime,
        allocation,
        descriptor,
        generation,
        paths,
        ScanSelection::Suffix(suffix_rows),
        "gather",
    )
    .await
}

enum ScanSelection {
    Suffix(Option<usize>),
    Prefix(usize),
}

async fn scan(
    runtime: &RuntimeContext,
    allocation: &CapturedHostAllocation,
    descriptor: &ObjectInstance,
    generation: &Weak<()>,
    paths: &[PathBuf],
    selection: ScanSelection,
    caller: &'static str,
) -> BuiltinResult<RootedValue> {
    runtime
        .service_ports()
        .require_selected_local_effect(EffectKind::FilesystemRead)?;
    let batch_size = descriptor_batch_rows(runtime, descriptor, caller)?;
    let controls = DatastoreProjectionOptions::from_descriptor(descriptor)?;
    let authority = BatchAuthority::<FileInput>::capture(runtime, allocation, generation)?;
    let check = || authority.check();
    let (mut prefix, suffix_rows) = match selection {
        ScanSelection::Suffix(rows) => (None, rows),
        ScanSelection::Prefix(rows) => (Some(rows), None),
    };
    let mut suffix = Suffix::new(suffix_rows);
    let mut binding = None;
    let mut locations =
        locations::Cursor::new(paths, locations::Options::parquet(descriptor, caller)?);
    'files: while let Some(file) = authority
        .guard(locations.next_file(&authority.input, runtime, caller))
        .await?
    {
        let mut reader = authority
            .guard(PinnedParquetBatches::open(
                runtime,
                allocation,
                file,
                &controls,
                &mut binding,
                prefix
                    .map(|rows| batch_size.map_or(rows, |size| size.min(rows)))
                    .or(batch_size),
                ReadSelection::All,
                &check,
            ))
            .await?;
        while let Some(batch) = authority
            .guard(reader.next_with_limit(runtime, allocation, prefix, &check))
            .await?
        {
            if let Some(remaining) = prefix.as_mut() {
                let Value::Object(table) = batch.value() else {
                    return Err(invalid(caller));
                };
                *remaining = remaining
                    .checked_sub(crate::builtins::table::table_height(table)?)
                    .ok_or_else(|| invalid(caller))?;
            }
            authority
                .guard(suffix.append(runtime, allocation, batch))
                .await?;
            if prefix == Some(0) {
                break 'files;
            }
        }
    }
    authority.guard(suffix.finish(runtime, allocation)).await
}

pub(super) async fn read_all(
    runtime: &RuntimeContext,
    allocation: &CapturedHostAllocation,
    source: &RootedValue,
    parallel: bool,
) -> BuiltinResult<RootedValue> {
    runtime
        .service_ports()
        .require_selected_local_effect(EffectKind::FilesystemRead)?;
    let descriptor = cursor::snapshot(source.value(), "readall")?;
    descriptor_batch_rows(runtime, &descriptor, "readall")?;
    let (transaction, captured) = cursor::begin(runtime, allocation, &descriptor, "readall")?;
    let authority =
        BatchAuthority::<FileInput>::capture(runtime, allocation, &captured.generation)?;
    let table = if parallel {
        parallel_read::scan(
            runtime,
            allocation,
            &descriptor,
            &captured.paths,
            &authority,
        )
        .await?
    } else {
        scan(
            runtime,
            allocation,
            &descriptor,
            &captured.generation,
            &captured.paths,
            ScanSelection::Suffix(None),
            "readall",
        )
        .await?
    };
    cursor::before_publication(&authority, source.value(), &descriptor, "readall")?;
    drop(authority);
    transaction
        .observe(captured)
        .map_err(|cause| cursor::owner_error("readall", cause))?;
    Ok(table)
}

fn descriptor_batch_rows(
    runtime: &RuntimeContext,
    descriptor: &ObjectInstance,
    caller: &'static str,
) -> BuiltinResult<Option<usize>> {
    let issuance = crate::class_registry::issue_builtin_class_in_context(
        runtime,
        &PARQUET_DATASTORE_CLASS.owned(),
    )
    .ok_or_else(|| invalid(caller))?;
    if !descriptor.is_class(PARQUET_DATASTORE_CLASS)
        || descriptor.selected_class().is_some()
        || descriptor.parquet_datastore_cursor().is_none()
        || descriptor.dynamic_property_count() != 0
        || descriptor.property("Files").is_none()
        || !issuance.is_current_in_context(runtime)
    {
        return Err(invalid(caller));
    }
    let block_size = descriptor
        .property("BlockSize")
        .ok_or_else(|| invalid(caller))?;
    array_datastore_positive_double_integer(block_size, "BlockSize")?;
    // Tall gathers all observations, so the physical column projection may
    // split a datastore read even further. An authored large ReadSize never
    // requires an equally large Arrow record batch.
    Ok(match read_size(descriptor, caller)? {
        ReadSize::Rows(rows) if rows < 1024 => Some(rows),
        _ => None,
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ReadSize {
    RowGroup,
    File,
    Rows(usize),
}

impl ReadSize {
    fn unit(self) -> ReadUnit {
        match self {
            Self::File => ReadUnit::File,
            Self::RowGroup => ReadUnit::RowGroup,
            Self::Rows(_) => ReadUnit::Rows,
        }
    }
}

fn read_size(descriptor: &ObjectInstance, caller: &'static str) -> BuiltinResult<ReadSize> {
    let value = descriptor
        .property("ReadSize")
        .ok_or_else(|| invalid(caller))?;
    match value {
        Value::String(_) | Value::CharArray(_) | Value::StringArray(_) => {
            let name = crate::builtins::table::parsing::scalar_text(value, "ReadSize")?;
            if name.eq_ignore_ascii_case("rowgroup") {
                Ok(ReadSize::RowGroup)
            } else if name.eq_ignore_ascii_case("file") {
                Ok(ReadSize::File)
            } else {
                Err(error(
                    caller,
                    "RunMat:parquetDatastore:InvalidReadSize",
                    "ReadSize must be rowgroup, file, or a positive double integer",
                ))
            }
        }
        _ => array_datastore_positive_double_integer(value, "ReadSize").map(ReadSize::Rows),
    }
}

/// Validate the exact replacement before its receiver is locked for publication.
pub(crate) fn scalar_store_rewinds(
    previous: &ObjectInstance,
    replacement: &ObjectInstance,
    field: &str,
) -> BuiltinResult<bool> {
    if !previous.is_class(PARQUET_DATASTORE_CLASS) || previous.parquet_datastore_cursor().is_none()
    {
        return Ok(false);
    }
    if field == "PartitionMethod" {
        let value = replacement
            .property(field)
            .ok_or_else(|| invalid("parquetDatastore"))?;
        crate::builtins::table::import::partition_method(value)?;
        return Ok(false);
    }
    if field != "ReadSize" {
        return Ok(false);
    }
    let previous = read_size(previous, "parquetDatastore")?;
    let replacement = read_size(replacement, "parquetDatastore")?;
    Ok(matches!(previous, ReadSize::Rows(_)) != matches!(replacement, ReadSize::Rows(_)))
}

/// Commit immediately before the owning handle's infallible descriptor swap.
/// No filesystem access is involved; the same immutable source remains bound.
pub(crate) fn rewind_read_size_store(
    runtime: Option<&RuntimeContext>,
    object: &ObjectInstance,
) -> BuiltinResult<()> {
    const CALLER: &str = "parquetDatastore";
    use runmat_value::ParquetDatastoreCursorError;
    let cursor = object
        .parquet_datastore_cursor()
        .ok_or_else(|| invalid(CALLER))?;
    if !cursor.has_session_owner() {
        // Such a descriptor is constructible as metadata but cannot have
        // executed or stored a position.
        return Ok(());
    }
    let session = runtime
        .map(RuntimeContext::session_lease)
        .ok_or_else(|| cursor::owner_error(CALLER, ParquetDatastoreCursorError::ForeignSession))?;
    let transaction = cursor
        .begin(&session)
        .map_err(|cause| cursor::owner_error(CALLER, cause))?;
    if let Some(source) = transaction.source().cloned() {
        transaction
            .reset(source)
            .map_err(|cause| cursor::owner_error(CALLER, cause))?;
    }
    Ok(())
}

fn invalid(caller: &'static str) -> crate::RuntimeError {
    error(
        caller,
        "RunMat:tall:UnsupportedParquetDatastore",
        "expected an authenticated parquetDatastore over explicit immutable input files",
    )
}

#[cfg(test)]
mod tests;
