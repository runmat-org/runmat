//! Operations over the original committed position of a selected receiver.
use super::*;

#[path = "numeric.rs"]
mod numeric;

pub(in crate::builtins::table::builtins::tall) async fn preview(
    runtime: Option<RuntimeContext>,
    requested: Option<usize>,
    receiver: Value,
) -> BuiltinResult<RootedValue> {
    const CALLER: &str = "preview";
    let (runtime, allocation) = admit_method(runtime.as_ref(), requested, 1, CALLER)?;
    let receiver = RootedValue::in_captured_context(receiver, runtime, &allocation)?;
    runtime
        .scope(async {
            let descriptor = snapshot(receiver.value(), CALLER)?;
            let controls = DatastoreProjectionOptions::from_descriptor(&descriptor)?;
            if controls.output_class() != runmat_types::standard::TABLE {
                return Err(error(
                    CALLER,
                    "RunMat:parquetDatastore:TimetablePreviewUnavailable",
                    "the selected timetable preview row policy is not supported",
                ));
            }
            let (transaction, source) = begin(runtime, &allocation, &descriptor, CALLER)?;
            let authority = BatchAuthority::selected(runtime, &allocation, &source.generation)?;
            let output = scan(
                runtime,
                &allocation,
                &descriptor,
                &source.generation,
                &source.paths,
                ScanSelection::Prefix(8),
                CALLER,
            )
            .await?;
            before_publication(&authority, receiver.value(), &descriptor, CALLER)?;
            drop(authority);
            transaction
                .observe(source)
                .map_err(|cause| owner_error(CALLER, cause))?;
            Ok(output)
        })
        .await
}

pub(in crate::builtins::table::builtins::tall) async fn has_data(
    runtime: Option<RuntimeContext>,
    requested: Option<usize>,
    receiver: Value,
) -> BuiltinResult<Value> {
    const CALLER: &str = "hasdata";
    let (runtime, allocation) = admit_method(runtime.as_ref(), requested, 1, CALLER)?;
    runtime
        .service_ports()
        .require_selected_local_effect(EffectKind::FilesystemRead)?;
    let receiver = RootedValue::in_captured_context(receiver, runtime, &allocation)?;
    runtime
        .scope(async {
            let descriptor = snapshot(receiver.value(), CALLER)?;
            let (transaction, source) = begin(runtime, &allocation, &descriptor, CALLER)?;
            descriptor_batch_rows(runtime, &descriptor, CALLER)?;
            let controls = DatastoreProjectionOptions::from_descriptor(&descriptor)?;
            let mode = read_size(&descriptor, CALLER)?;
            numeric::admit_mode(mode, &controls, CALLER)?;
            let authority = BatchAuthority::selected(runtime, &allocation, &source.generation)?;
            // A physical unit can still be read even when its accepted result
            // is empty. Availability never consumes or materializes it.
            let available = first_unit(
                &authority,
                &source.paths,
                locations::Options::parquet(&descriptor, CALLER)?,
                transaction.position(),
                mode.unit(),
                CALLER,
            )
            .await?
            .is_some();
            before_publication(&authority, receiver.value(), &descriptor, CALLER)?;
            drop(authority);
            transaction
                .observe(source)
                .map_err(|cause| owner_error(CALLER, cause))?;
            Ok(Value::Bool(available))
        })
        .await
}

pub(in crate::builtins::table::builtins::tall) async fn reset(
    runtime: Option<RuntimeContext>,
    requested: Option<usize>,
    receiver: Value,
) -> BuiltinResult<Value> {
    const CALLER: &str = "reset";
    let (runtime, allocation) = admit_method(runtime.as_ref(), requested, 0, CALLER)?;
    let receiver = RootedValue::in_captured_context(receiver, runtime, &allocation)?;
    runtime
        .scope(async {
            let descriptor = snapshot(receiver.value(), CALLER)?;
            let (transaction, source) = begin(runtime, &allocation, &descriptor, CALLER)?;
            let authority = BatchAuthority::selected(runtime, &allocation, &source.generation)?;
            before_publication(&authority, receiver.value(), &descriptor, CALLER)?;
            drop(authority);
            transaction
                .reset(source)
                .map_err(|cause| owner_error(CALLER, cause))?;
            Ok(Value::output_list(Vec::new()))
        })
        .await
}

fn admit_method<'a>(
    runtime: Option<&'a RuntimeContext>,
    requested: Option<usize>,
    available: usize,
    caller: &'static str,
) -> BuiltinResult<(&'a RuntimeContext, CapturedHostAllocation)> {
    if requested.unwrap_or(available) > available {
        return Err(error(
            caller,
            "RunMat:parquetDatastore:TooManyOutputs",
            "too many output arguments",
        ));
    }
    let runtime = runtime.ok_or_else(|| invalid(caller))?;
    let source = CapturedHostAllocation::capture(runtime)
        .map_err(|source| allocation_error(runtime, caller, source))?;
    Ok((runtime, source))
}

pub(in crate::builtins::table::builtins::tall) async fn read(
    runtime: Option<RuntimeContext>,
    requested: Option<usize>,
    receiver: Value,
) -> BuiltinResult<RootedValue> {
    if requested == Some(2) {
        return Err(error(
            "read",
            "RunMat:parquetDatastore:ReadInfoUnavailable",
            "Parquet read info is not available",
        ));
    }
    let (runtime, allocation) = admit_method(runtime.as_ref(), requested, 1, "read")?;
    let receiver = RootedValue::in_captured_context(receiver, runtime, &allocation)?;
    read_selected(runtime, &allocation, &receiver, || {}).await
}

#[cfg(test)]
pub(in crate::builtins::table::builtins::tall) async fn read_group(
    runtime: &RuntimeContext,
    receiver: &RootedValue,
    before_commit: impl FnOnce(),
) -> BuiltinResult<RootedValue> {
    let (_, allocation) = admit_method(Some(runtime), Some(1), 1, "read")?;
    read_selected(runtime, &allocation, receiver, before_commit).await
}

async fn read_selected(
    runtime: &RuntimeContext,
    allocation: &CapturedHostAllocation,
    receiver: &RootedValue,
    before_commit: impl FnOnce(),
) -> BuiltinResult<RootedValue> {
    const CALLER: &str = "read";
    runtime
        .service_ports()
        .require_selected_local_effect(EffectKind::FilesystemRead)?;
    runtime
        .scope(async {
            let descriptor = snapshot(receiver.value(), CALLER)?;
            descriptor_batch_rows(runtime, &descriptor, CALLER)?;
            let mode = read_size(&descriptor, CALLER)?;
            let descriptor_controls = DatastoreProjectionOptions::from_descriptor(&descriptor)?;
            numeric::admit_mode(mode, &descriptor_controls, CALLER)?;
            let (transaction, source) = begin(runtime, allocation, &descriptor, CALLER)?;
            let authority = BatchAuthority::selected(runtime, allocation, &source.generation)?;
            let original = transaction.position();
            let (output, position) = if let ReadSize::Rows(rows) = mode {
                numeric::read(
                    &authority,
                    &source.paths,
                    &descriptor,
                    &descriptor_controls,
                    original,
                    rows,
                )
                .await?
            } else {
                read_unit(
                    &authority,
                    &source.paths,
                    &descriptor,
                    &descriptor_controls,
                    original,
                    mode,
                )
                .await?
            };
            before_commit();
            before_publication(&authority, receiver.value(), &descriptor, CALLER)?;
            drop(authority);
            transaction
                .advance(source, position)
                .map_err(|cause| owner_error(CALLER, cause))?;
            Ok(output)
        })
        .await
}

async fn read_unit(
    authority: &BatchAuthority<'_>,
    paths: &[PathBuf],
    descriptor: &ObjectInstance,
    controls: &DatastoreProjectionOptions,
    original: ParquetDatastorePosition,
    mode: ReadSize,
) -> BuiltinResult<(RootedValue, ParquetDatastorePosition)> {
    const CALLER: &str = "read";
    let runtime = authority.runtime;
    let allocation = authority.allocation;
    let (path, mut position) = first_unit(
        authority,
        paths,
        locations::Options::parquet(descriptor, CALLER)?,
        original,
        mode.unit(),
        CALLER,
    )
    .await?
    .ok_or_else(|| {
        error(
            CALLER,
            "RunMat:parquetDatastore:NoData",
            "the datastore is exhausted",
        )
    })?;
    if position.row != 0 {
        return Err(owner_error(
            CALLER,
            ParquetDatastoreCursorError::InvalidAdvance,
        ));
    }
    if mode == ReadSize::File && position.file == original.file && original.row_group != 0 {
        return Err(error(
            CALLER,
            "RunMat:parquetDatastore:ReadSizeTransition",
            "reset the datastore before switching a partially read file to file mode",
        ));
    }
    let file = authority
        .guard(async {
            authority
                .input
                .file(&path)
                .await
                .map_err(|source| filesystem(CALLER, source))
        })
        .await?;
    let check = || authority.check();
    // The first pinned schema owns every read, even when this unit
    // starts in another file or the first file contains zero rows.
    let mut binding = if position.file == 0 {
        None
    } else {
        let mut inventory =
            locations::Cursor::new(paths, locations::Options::parquet(descriptor, CALLER)?);
        let first = authority
            .guard(inventory.next(&authority.input, runtime))
            .await?
            .ok_or_else(|| invalid(CALLER))?;
        let first = authority
            .guard(async {
                authority
                    .input
                    .file(&first)
                    .await
                    .map_err(|cause| filesystem(CALLER, cause))
            })
            .await?;
        Some(
            authority
                .guard(PinnedParquetBatches::prepare_binding(
                    runtime, allocation, &first, controls, &check,
                ))
                .await?,
        )
    };
    let mut reader = authority
        .guard(PinnedParquetBatches::open(
            runtime,
            allocation,
            file,
            controls,
            &mut binding,
            None,
            if mode == ReadSize::RowGroup {
                ReadSelection::Group(position.row_group)
            } else {
                ReadSelection::All
            },
            &check,
        ))
        .await?;
    let mut output = Suffix::new(None);
    while let Some(batch) = authority
        .guard(reader.next(runtime, allocation, &check))
        .await?
    {
        authority
            .guard(output.append(runtime, allocation, batch))
            .await?;
    }
    let output = authority.guard(output.finish(runtime, allocation)).await?;
    drop(reader);
    let overflow = || owner_error(CALLER, ParquetDatastoreCursorError::InvalidAdvance);
    if mode == ReadSize::RowGroup {
        position.row_group = position.row_group.checked_add(1).ok_or_else(overflow)?;
    } else {
        position.file = position.file.checked_add(1).ok_or_else(overflow)?;
        position.row_group = 0;
    }
    Ok((output, position))
}
