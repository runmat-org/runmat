//! Prepare one pinned inventory replacement for the existing handle owner.
use super::*;
use crate::context::host_allocation::host_allocation_runtime_error;
use runmat_value::{
    CellArray, CharArray, ParquetDatastoreCursor, ParquetDatastoreSource,
    ParquetDatastoreTransaction, StringArray,
};
use std::{collections::HashSet, path::Path, sync::Arc};

const CALLER: &str = "parquetDatastore";

pub(crate) fn replaces_files(object: &ObjectInstance, field: &str) -> bool {
    field == "Files"
        && object.is_class(PARQUET_DATASTORE_CLASS)
        && object.parquet_datastore_cursor().is_some()
}

pub(crate) struct FilesStoreFence<'a> {
    runtime: &'a RuntimeContext,
    allocation: CapturedHostAllocation,
    generation: Weak<()>,
    _original: ParquetDatastoreTransaction<'a>,
}

impl FilesStoreFence<'_> {
    pub(crate) fn check(&self) -> BuiltinResult<()> {
        let _scope = self.runtime.enter();
        BatchAuthority::selected(self.runtime, &self.allocation, &self.generation)?.check()
    }
}

pub(crate) async fn prepare_files_store<'a>(
    runtime: Option<&'a RuntimeContext>,
    original: &'a ObjectInstance,
    value: &Value,
) -> BuiltinResult<(ObjectInstance, FilesStoreFence<'a>)> {
    let runtime = runtime.ok_or_else(|| {
        error(
            CALLER,
            "RunMat:parquetDatastore:SelectedFilesStore",
            "assigning Files requires the original selected native workspace",
        )
    })?;
    runtime
        .service_ports()
        .require_selected_local_effect(EffectKind::FilesystemRead)?;
    let allocation = CapturedHostAllocation::capture(runtime)
        .map_err(|cause| allocation_error(runtime, CALLER, cause))?;
    let (replacement, original, generation) = runtime
        .scope(async {
            descriptor_batch_rows(runtime, original, CALLER)?;
            let (transaction, source) = cursor::begin(runtime, &allocation, original, CALLER)?;
            let authority = BatchAuthority::selected(runtime, &allocation, &source.generation)?;
            let replacement =
                prepare(&authority, original, value, source.generation.clone()).await?;
            authority.check()?;
            Ok::<_, crate::RuntimeError>((replacement, transaction, source.generation.clone()))
        })
        .await?;
    Ok((
        replacement,
        FilesStoreFence {
            runtime,
            allocation,
            generation,
            _original: original,
        },
    ))
}

async fn prepare(
    authority: &BatchAuthority<'_>,
    original: &ObjectInstance,
    value: &Value,
    generation: Weak<()>,
) -> BuiltinResult<ObjectInstance> {
    let cell = match value {
        Value::Cell(cell)
            if cell
                .data()
                .iter()
                .all(|item| matches!(item, Value::CharArray(chars) if chars.rows == 1)) =>
        {
            true
        }
        Value::String(_) | Value::StringArray(_) => false,
        _ => return Err(invalid_files()),
    };
    let names = crate::builtins::table::parsing::string_list(value)?;
    if names.is_empty() {
        return Err(invalid_files());
    }
    let runtime = authority.runtime;
    let allocation = authority.allocation;
    let controls = DatastoreProjectionOptions::from_descriptor(original)?;
    let check = || authority.check();
    let mut binding = None;
    let mut paths = Vec::with_capacity(names.len());
    let mut files = Vec::with_capacity(names.len());
    let mut seen_folders = HashSet::new();
    let mut folders = Vec::new();
    for name in names {
        authority.check()?;
        let requested = Path::new(&name);
        if name.trim().is_empty()
            || name.contains('*')
            || name.contains("://")
            || authority
                .input
                .resolve_path(requested)
                .map_err(|cause| filesystem(CALLER, cause))?
                .as_path()
                != requested
        {
            return Err(invalid_files());
        }
        let file = authority
            .guard(async {
                authority
                    .input
                    .file(requested)
                    .await
                    .map_err(|cause| filesystem(CALLER, cause))
            })
            .await?;
        let (path, _) = file.metadata().map_err(|cause| filesystem(CALLER, cause))?;
        let folder = path
            .parent()
            .and_then(Path::to_str)
            .ok_or_else(invalid_files)?;
        if seen_folders.insert(folder.to_owned()) {
            folders.push(folder.to_owned());
        }
        files.push(path.to_str().ok_or_else(invalid_files)?.to_owned());
        paths.push(path.to_owned());
        // Validate actual Parquet metadata and that every selected file can
        // fulfill the retained projection before publishing anything.
        authority
            .guard(PinnedParquetBatches::open(
                runtime,
                allocation,
                file,
                &controls,
                &mut binding,
                None,
                ReadSelection::All,
                &check,
            ))
            .await?;
    }
    let projected = if cell {
        char_column(&files)?
    } else {
        Value::StringArray(
            StringArray::new(files.clone(), vec![files.len(), 1]).map_err(|_| invalid_files())?,
        )
    };
    let folders = char_column(&folders)?;
    let mut replacement = original.clone();
    let updates = [("Files", &projected), ("Folders", &folders)];
    crate::execution::object::replacement::replace_properties_captured(
        runtime,
        allocation,
        &mut replacement,
        updates.into_iter(),
        |message, cause| {
            host_allocation_runtime_error(
                Some(runtime),
                "RunMat:parquetDatastore:Files",
                message,
                cause,
            )
        },
        |message| {
            crate::build_runtime_error(message)
                .with_builtin(CALLER)
                .with_identifier("RunMat:parquetDatastore:Files")
                .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
                .build()
        },
    )?;
    let cursor = ParquetDatastoreCursor::bound(
        runtime.session_lease(),
        Arc::new(ParquetDatastoreSource {
            generation,
            authored_locations: files,
            paths,
        }),
    );
    Ok(replacement.with_parquet_datastore_cursor(cursor))
}

fn char_column(names: &[String]) -> BuiltinResult<Value> {
    let values = names
        .iter()
        .map(|name| Value::CharArray(CharArray::new_row(name)))
        .collect();
    CellArray::new(values, names.len(), 1)
        .map(Value::Cell)
        .map_err(|_| invalid_files())
}

fn invalid_files() -> crate::RuntimeError {
    error(
        CALLER,
        "RunMat:parquetDatastore:Files",
        "Files must be a nonempty string array or cell array of character vectors with full paths to pinned Parquet files",
    )
}
