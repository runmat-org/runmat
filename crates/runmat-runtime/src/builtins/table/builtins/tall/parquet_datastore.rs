//! Evaluate built-in Parquet datastore plans through the shared Arrow importer.
use super::{
    allocation_error, error,
    input::{filesystem, locations, BatchAuthority},
    suffix::Suffix,
};
use crate::builtins::table::{
    builtins::constructors::array_datastore_positive_double_integer,
    import::{DatastoreProjectionOptions, PinnedParquetBatches},
    prelude::PARQUET_DATASTORE_CLASS,
};
use crate::context::{host_allocation::CapturedHostAllocation, RuntimeContext};
use crate::execution::RootedValue;
use crate::BuiltinResult;
use runmat_filesystem::SelectedPinnedInputView;
use runmat_types::EffectKind;
use runmat_value::{DeferredTallPlan, ObjectInstance, Value};
use std::{path::PathBuf, sync::Weak};

pub(super) mod cursor;

pub(in crate::builtins::table::builtins) async fn variable_names(
    runtime: &RuntimeContext,
    receiver: &Value,
) -> BuiltinResult<Vec<String>> {
    const CALLER: &str = "rowfilter";
    runtime
        .service_ports()
        .require_selected_local_effect(EffectKind::FilesystemRead)?;
    let allocation = CapturedHostAllocation::capture(runtime)
        .map_err(|cause| allocation_error(runtime, CALLER, cause))?;
    let receiver = RootedValue::in_captured_context(receiver.clone(), runtime, &allocation)?;
    runtime
        .scope(async {
            let descriptor = cursor::snapshot(receiver.value(), CALLER)?;
            let controls = DatastoreProjectionOptions::from_descriptor(&descriptor)?;
            let (transaction, source) = cursor::begin(runtime, &allocation, &descriptor, CALLER)?;
            let authority = BatchAuthority::selected(runtime, &allocation, &source.generation)?;
            let mut paths = locations::Cursor::new(
                &source.paths,
                locations::Options::parquet(&descriptor, CALLER)?,
            );
            let path = authority
                .guard(paths.next(&authority.input, runtime))
                .await?
                .ok_or_else(|| invalid(CALLER))?;
            let file = authority
                .guard(async {
                    authority
                        .input
                        .file(&path)
                        .await
                        .map_err(|cause| filesystem(CALLER, cause))
                })
                .await?;
            let names = authority
                .guard(PinnedParquetBatches::variable_names(
                    runtime,
                    &allocation,
                    &file,
                    &controls,
                    &|| authority.check(),
                ))
                .await?;
            cursor::before_publication(&authority, receiver.value(), &descriptor, CALLER)?;
            drop(file);
            drop(paths);
            drop(authority);
            transaction
                .observe(source)
                .map_err(|cause| cursor::owner_error(CALLER, cause))?;
            Ok(names)
        })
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
    let authority = BatchAuthority::selected(runtime, allocation, &source.generation)?;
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
    runtime
        .service_ports()
        .require_selected_local_effect(EffectKind::FilesystemRead)?;
    let Value::Object(descriptor) = descriptor else {
        return Err(invalid("gather"));
    };
    let batch_size = descriptor_batch_rows(runtime, descriptor, "gather")?;
    let controls = DatastoreProjectionOptions::from_descriptor(descriptor)?;
    let authority = BatchAuthority::selected(runtime, allocation, generation)?;
    let check = || authority.check();
    let mut suffix = Suffix::new(suffix_rows);
    let mut binding = None;
    let mut locations =
        locations::Cursor::new(paths, locations::Options::parquet(descriptor, "gather")?);
    while let Some(path) = authority
        .guard(locations.next(&authority.input, runtime))
        .await?
    {
        let file = authority
            .guard(async {
                authority
                    .input
                    .file(&path)
                    .await
                    .map_err(|source| filesystem("gather", source))
            })
            .await?;
        let mut reader = authority
            .guard(PinnedParquetBatches::open(
                runtime,
                allocation,
                file,
                &controls,
                &mut binding,
                batch_size,
                None,
                &check,
            ))
            .await?;
        while let Some(batch) = authority
            .guard(reader.next(runtime, allocation, &check))
            .await?
        {
            authority
                .guard(suffix.append(runtime, allocation, batch))
                .await?;
        }
    }
    authority.guard(suffix.finish(runtime, allocation)).await
}

pub(super) async fn read_all(
    runtime: &RuntimeContext,
    allocation: &CapturedHostAllocation,
    source: &RootedValue,
) -> BuiltinResult<RootedValue> {
    runtime
        .service_ports()
        .require_selected_local_effect(EffectKind::FilesystemRead)?;
    let descriptor = cursor::snapshot(source.value(), "readall")?;
    descriptor_batch_rows(runtime, &descriptor, "readall")?;
    let (transaction, captured) = cursor::begin(runtime, allocation, &descriptor, "readall")?;
    let authority = BatchAuthority::selected(runtime, allocation, &captured.generation)?;
    let retained = Value::Object(descriptor.clone());
    let table = evaluate(
        runtime,
        allocation,
        &retained,
        &captured.generation,
        &captured.paths,
        None,
    )
    .await?;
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

fn invalid(caller: &'static str) -> crate::RuntimeError {
    error(
        caller,
        "RunMat:tall:UnsupportedParquetDatastore",
        "expected an authenticated parquetDatastore over explicit immutable input files",
    )
}

#[cfg(test)]
mod tests;
