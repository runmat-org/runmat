//! Evaluate built-in Parquet datastore plans through the shared Arrow importer.
use super::{
    allocation_error, error,
    input::{filesystem, locations, resolve_locations, BatchAuthority},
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

pub(super) fn capture(
    runtime: &RuntimeContext,
    allocation: &CapturedHostAllocation,
    descriptor: ObjectInstance,
) -> BuiltinResult<DeferredTallPlan> {
    let _scope = runtime.enter();
    let input = SelectedPinnedInputView::capture().map_err(|source| filesystem("tall", source))?;
    let _batch_size = descriptor_batch_rows(runtime, &descriptor, "tall")?;
    let controls = DatastoreProjectionOptions::from_descriptor(&descriptor)?;
    let generation = input
        .input_generation()
        .map_err(|source| filesystem("tall", source))?;
    let paths = resolve_locations(&input, &descriptor)?;
    let descriptor = Value::Object(descriptor);
    runmat_value::validate_no_transient_sequence(&descriptor).map_err(|source| {
        crate::runtime_error::semantic_error_with_source(
            "RunMat:tall:InvalidSource",
            "tall: cannot retain a transient parquet source",
            source,
        )
    })?;
    allocation
        .check(runtime)
        .map_err(|source| allocation_error(runtime, "tall", source))?;
    Ok(DeferredTallPlan::parquet_datastore(
        runtime.session_lease(),
        descriptor,
        generation,
        paths,
        controls.output_class(),
    ))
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
    let mut locations = locations::Cursor::new(paths, locations::Options::parquet());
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
    let Value::Object(descriptor) = source.value() else {
        return Err(invalid("readall"));
    };
    descriptor_batch_rows(runtime, descriptor, "readall")?;
    DatastoreProjectionOptions::from_descriptor(descriptor)?;
    let input =
        SelectedPinnedInputView::capture().map_err(|source| filesystem("readall", source))?;
    let generation = input
        .input_generation()
        .map_err(|source| filesystem("readall", source))?;
    let paths = resolve_locations(&input, descriptor)?;
    evaluate(
        runtime,
        allocation,
        source.value(),
        &generation,
        &paths,
        None,
    )
    .await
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
        || descriptor.has_native_payload()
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
    let read_size = descriptor
        .property("ReadSize")
        .ok_or_else(|| invalid(caller))?;
    if matches!(read_size, Value::String(mode) if mode.as_str().is_some_and(|text|
        text.eq_ignore_ascii_case("rowgroup") || text.eq_ignore_ascii_case("file")))
    {
        return Ok(None);
    }
    // Tall gathers all observations, so the physical column projection may
    // split a datastore read even further. An authored large ReadSize never
    // requires an equally large Arrow record batch.
    let read_size = array_datastore_positive_double_integer(read_size, "ReadSize")?;
    Ok((read_size < 1024).then_some(read_size))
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
