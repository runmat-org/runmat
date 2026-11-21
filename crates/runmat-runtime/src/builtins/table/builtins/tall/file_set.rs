//! Ordinary scalar FileSet cursor. Public projection is held until the
//! pinned reference decides the FileInfo property and aggregate layouts.
use super::{
    allocation_error, error,
    input::{filesystem, resolve_authored_locations, BatchAuthority},
};
use crate::{
    context::{host_allocation::CapturedHostAllocation, RuntimeContext},
    execution::RootedValue,
    BuiltinResult,
};
use runmat_filesystem::SelectedPinnedInputView;
use runmat_types::{EffectKind, StaticClassIdentity};
use runmat_value::{
    DatastoreCursorError, FileSetCursor, FileSetSource, HandleRef, ObjectInstance, ScalarFileInfo,
    Value,
};
use std::sync::Arc;

const FILE_SET: StaticClassIdentity = StaticClassIdentity::new("matlab.io.datastore.FileSet");

/// Bind an ordered explicit file list. Each selected path supplies metadata
/// once, without opening data. Folder options and partitioned files are not
/// interpreted as scalar ordinary files.
pub(super) async fn open(
    runtime: &RuntimeContext,
    authored: &[String],
) -> BuiltinResult<RootedValue> {
    const CALLER: &str = "matlab.io.datastore.FileSet";
    let allocation = capture(runtime, CALLER)?;
    runtime
        .scope(async {
            let input =
                SelectedPinnedInputView::capture().map_err(|err| filesystem(CALLER, err))?;
            let generation = input
                .input_generation()
                .map_err(|err| filesystem(CALLER, err))?;
            let authority = BatchAuthority::selected(runtime, &allocation, &generation)?;
            if authored.is_empty() {
                return Err(invalid(CALLER));
            }
            let paths = resolve_authored_locations(&input, authored)?;
            let mut files = Vec::with_capacity(paths.len());
            for path in paths {
                let file = authority
                    .guard(async {
                        authority
                            .input
                            .file(&path)
                            .await
                            .map_err(|err| filesystem(CALLER, err))
                    })
                    .await?;
                let (filename, file_size) =
                    file.metadata().map_err(|err| filesystem(CALLER, err))?;
                files.push(ScalarFileInfo {
                    filename: filename.to_owned(),
                    file_size,
                });
            }
            authority.check()?;
            let descriptor =
                ObjectInstance::new(FILE_SET.owned()).with_file_set_cursor(FileSetCursor::bound(
                    runtime.session_lease(),
                    Arc::new(FileSetSource {
                        generation: generation.clone(),
                        files,
                    }),
                ));
            let target =
                runmat_gc::gc_allocate_rooted(Value::Object(descriptor)).map_err(|source| {
                    crate::runtime_error::semantic_error_with_source(
                        "RunMat:FileSet:Allocation",
                        "FileSet: could not allocate the datastore receiver",
                        source,
                    )
                })?;
            let result = RootedValue::in_captured_context(
                Value::HandleObject(HandleRef {
                    class_name: FILE_SET.owned().into(),
                    target: target.handle(),
                    valid: true,
                }),
                runtime,
                &allocation,
            )?;
            authority.check()?;
            Ok(result)
        })
        .await
}

pub(super) struct Progress {
    pub(super) total: usize,
    pub(super) read: usize,
}

impl Progress {
    pub(super) fn fraction(&self) -> f64 {
        self.read as f64 / self.total as f64
    }

    pub(super) fn has_next(&self) -> bool {
        self.read < self.total
    }
}

pub(super) fn progress(runtime: &RuntimeContext, receiver: &Value) -> BuiltinResult<Progress> {
    operate(runtime, receiver, "progress", |source, position| {
        Ok((
            Progress {
                total: source.files.len(),
                read: position,
            },
            Update::Keep,
        ))
    })
}

pub(super) fn next_file(
    runtime: &RuntimeContext,
    receiver: &Value,
) -> BuiltinResult<ScalarFileInfo> {
    operate(runtime, receiver, "nextfile", |source, position| {
        let file = source.files.get(position).ok_or_else(|| {
            error(
                "nextfile",
                "RunMat:FileSet:EndOfInput",
                "the original immutable file list is exhausted",
            )
        })?;
        Ok((file.clone(), Update::Advance(position + 1)))
    })
}

pub(super) fn reset(runtime: &RuntimeContext, receiver: &Value) -> BuiltinResult<()> {
    operate(runtime, receiver, "reset", |_, _| Ok(((), Update::Reset)))
}

enum Update {
    Keep,
    Advance(usize),
    Reset,
}

fn operate<T>(
    runtime: &RuntimeContext,
    receiver: &Value,
    caller: &'static str,
    operation: impl FnOnce(&FileSetSource, usize) -> BuiltinResult<(T, Update)>,
) -> BuiltinResult<T> {
    let allocation = capture(runtime, caller)?;
    let receiver = RootedValue::in_captured_context(receiver.clone(), runtime, &allocation)?;
    let _scope = runtime.enter();
    let descriptor = snapshot(receiver.value(), caller)?;
    let transaction = descriptor
        .file_set_cursor()
        .ok_or_else(|| invalid(caller))?
        .begin(&runtime.session_lease())
        .map_err(|cause| owner_error(caller, cause))?;
    let source = transaction.source().ok_or_else(|| invalid(caller))?.clone();
    let authority = BatchAuthority::selected(runtime, &allocation, &source.generation)?;
    let (result, update) = operation(&source, transaction.position())?;
    authority.check()?;
    if !snapshot(receiver.value(), caller)?.shares_generation_with(&descriptor) {
        return Err(owner_error(caller, DatastoreCursorError::ChangedSource));
    }
    drop(authority);
    match update {
        Update::Keep => drop(transaction),
        Update::Advance(position) => transaction
            .advance(source, position)
            .map_err(|cause| owner_error(caller, cause))?,
        Update::Reset => transaction
            .reset(source)
            .map_err(|cause| owner_error(caller, cause))?,
    }
    Ok(result)
}

fn capture(
    runtime: &RuntimeContext,
    caller: &'static str,
) -> BuiltinResult<CapturedHostAllocation> {
    runtime
        .service_ports()
        .require_selected_local_effect(EffectKind::FilesystemRead)?;
    let allocation = CapturedHostAllocation::capture(runtime)
        .map_err(|cause| allocation_error(runtime, caller, cause))?;
    allocation
        .check(runtime)
        .map_err(|cause| allocation_error(runtime, caller, cause))?;
    if allocation.is_managed() {
        return Err(error(
            caller,
            "RunMat:FileSet:ManagedUnsupported",
            "the FileSet manifest requires unrestricted host allocation",
        ));
    }
    Ok(allocation)
}

fn snapshot(receiver: &Value, caller: &'static str) -> BuiltinResult<ObjectInstance> {
    let Value::HandleObject(handle) = receiver else {
        return Err(invalid(caller));
    };
    if !handle.class_name.is(FILE_SET) || !crate::is_handle_valid(handle) {
        return Err(invalid(caller));
    }
    runmat_gc::gc_with_value(&handle.target, |value| match value {
        Value::Object(descriptor)
            if descriptor.is_class(FILE_SET) && descriptor.file_set_cursor().is_some() =>
        {
            Some(descriptor.clone())
        }
        _ => None,
    })
    .ok()
    .flatten()
    .ok_or_else(|| invalid(caller))
}

fn invalid(caller: &'static str) -> crate::RuntimeError {
    error(
        caller,
        "RunMat:FileSet:InvalidReceiver",
        "expected a selected FileSet handle and its original immutable file list",
    )
}

fn owner_error(caller: &'static str, cause: DatastoreCursorError) -> crate::RuntimeError {
    use DatastoreCursorError::{ChangedSource, ForeignSession, InFlight, InvalidAdvance, Retired};
    let (id, message) = match cause {
        ForeignSession => (
            "RunMat:FileSet:ForeignSession",
            "the FileSet belongs to a different or retired session",
        ),
        InFlight => ("RunMat:FileSet:Busy", "the FileSet cursor is in use"),
        Retired => ("RunMat:FileSet:Retired", "the FileSet cursor has retired"),
        ChangedSource => (
            "RunMat:tall:StaleInput",
            "the original immutable FileSet changed",
        ),
        InvalidAdvance => (
            "RunMat:FileSet:InvalidAdvance",
            "the next file did not advance the original FileSet cursor",
        ),
    };
    error(caller, id, message)
}
