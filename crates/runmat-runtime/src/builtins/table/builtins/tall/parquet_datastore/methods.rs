//! Operations over the original committed position of a selected receiver.
use super::*;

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
            if descriptor.property("RowFilter").is_some() {
                return Err(error(
                    CALLER,
                    "RunMat:parquetDatastore:FilteredCursorUnavailable",
                    "filtered availability requires the selected read batching contract",
                ));
            }
            let (transaction, source) = begin(runtime, &allocation, &descriptor, CALLER)?;
            let authority = BatchAuthority::selected(runtime, &allocation, &source.generation)?;
            let available = first_group(&authority, &source.paths, transaction.position())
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

/// Exercise one explicitly selected row-group read through the ordinary
/// importer and the exact cursor publication. Public read modes and info
/// remain gated until their pinned ABI/cross-file behavior is witnessed.
#[cfg(test)]
pub(in crate::builtins::table::builtins::tall) async fn read_group(
    runtime: &RuntimeContext,
    receiver: &RootedValue,
    before_commit: impl FnOnce(),
) -> BuiltinResult<RootedValue> {
    const CALLER: &str = "read";
    let (_, allocation) = admit_method(Some(runtime), Some(1), 1, CALLER)?;
    runtime
        .service_ports()
        .require_selected_local_effect(EffectKind::FilesystemRead)?;
    runtime
        .scope(async {
            let descriptor = snapshot(receiver.value(), CALLER)?;
            let (transaction, source) = begin(runtime, &allocation, &descriptor, CALLER)?;
            let authority = BatchAuthority::selected(runtime, &allocation, &source.generation)?;
            let (path, mut position) =
                first_group(&authority, &source.paths, transaction.position())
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
            let file = authority
                .guard(async {
                    authority
                        .input
                        .file(&path)
                        .await
                        .map_err(|source| filesystem(CALLER, source))
                })
                .await?;
            let descriptor_controls = DatastoreProjectionOptions::from_descriptor(&descriptor)?;
            let check = || authority.check();
            let mut binding = None;
            let mut reader = authority
                .guard(PinnedParquetBatches::open(
                    runtime,
                    &allocation,
                    file,
                    &descriptor_controls,
                    &mut binding,
                    None,
                    Some(position.row_group),
                    &check,
                ))
                .await?;
            let mut output = Suffix::new(None);
            while let Some(batch) = authority
                .guard(reader.next(runtime, &allocation, &check))
                .await?
            {
                authority
                    .guard(output.append(runtime, &allocation, batch))
                    .await?;
            }
            let output = authority.guard(output.finish(runtime, &allocation)).await?;
            drop(reader);
            position.row_group = position
                .row_group
                .checked_add(1)
                .ok_or_else(|| owner_error(CALLER, ParquetDatastoreCursorError::InvalidAdvance))?;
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
