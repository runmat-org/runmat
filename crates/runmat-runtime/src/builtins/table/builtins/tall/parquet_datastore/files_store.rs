//! Prepare one pinned inventory replacement for the existing handle owner.
use super::*;
use crate::context::host_allocation::host_allocation_runtime_error;
use runmat_value::{
    CellArray, CharArray, ParquetDatastoreCursor, ParquetDatastoreSource,
    ParquetDatastoreTransaction, StringArray,
};
use std::{collections::HashSet, path::Path, sync::Arc};

const CALLER: &str = "parquetDatastore";

pub(crate) fn needs_prepared_store(object: &ObjectInstance, field: &str) -> bool {
    matches!(
        field,
        "Files" | "VariableNames" | "SelectedVariableNames" | "VariableNamingRule"
    ) && object.is_class(PARQUET_DATASTORE_CLASS)
        && object.parquet_datastore_cursor().is_some()
}

pub(in crate::builtins::table::builtins::tall) async fn read_property(
    runtime: Option<&RuntimeContext>,
    handle: &runmat_value::HandleRef,
    field: &'static str,
) -> BuiltinResult<RootedValue> {
    let runtime = runtime.ok_or_else(|| {
        error(
            CALLER,
            "RunMat:parquetDatastore:InventoryContextRequired",
            "Files and Folders require the original selected native workspace",
        )
    })?;
    runtime
        .service_ports()
        .require_selected_local_effect(EffectKind::FilesystemRead)?;
    let allocation = CapturedHostAllocation::capture(runtime)
        .map_err(|cause| allocation_error(runtime, CALLER, cause))?;
    let receiver = RootedValue::in_captured_context(
        Value::HandleObject(handle.clone()),
        runtime,
        &allocation,
    )?;
    runtime
        .scope(async {
            let descriptor = cursor::snapshot(receiver.value(), CALLER)?;
            FileInput::capture().map_err(|cause| {
                crate::build_runtime_error("Files and Folders require a selected datastore input")
                    .with_builtin(CALLER)
                    .with_identifier("RunMat:parquetDatastore:InventoryUnavailable")
                    .with_source(cause)
                    .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
                    .build()
            })?;
            let (transaction, source) = cursor::begin(runtime, &allocation, &descriptor, CALLER)?;
            let authority =
                BatchAuthority::<FileInput>::capture(runtime, &allocation, &source.generation)?;
            let mut cursor = locations::Cursor::new(
                &source.paths,
                locations::Options::parquet(&descriptor, CALLER)?,
            );
            let mut inventory = InventoryReadback::default();
            while let Some(file) = authority
                .guard(cursor.next_file(&authority.input, runtime, CALLER))
                .await?
            {
                let (path, _) = file.metadata().map_err(|cause| filesystem(CALLER, cause))?;
                inventory.push(path)?;
            }
            let property = if field == "Files" {
                let cell = matches!(
                    descriptor.property("Files"),
                    Some(Value::CharArray(_) | Value::Cell(_))
                );
                inventory.files(cell)?
            } else {
                inventory.folders()?
            };
            let property = RootedValue::in_captured_context(property, runtime, &allocation)?;
            cursor::before_publication(&authority, receiver.value(), &descriptor, CALLER)?;
            drop(cursor);
            drop(authority);
            transaction
                .observe(source)
                .map_err(|cause| cursor::owner_error(CALLER, cause))?;
            Ok(property)
        })
        .await
}

pub(crate) struct MetadataStoreFence<'a> {
    runtime: &'a RuntimeContext,
    allocation: CapturedHostAllocation,
    generation: Weak<()>,
    _original: ParquetDatastoreTransaction<'a>,
}

impl MetadataStoreFence<'_> {
    pub(crate) fn check(&self) -> BuiltinResult<()> {
        let _scope = self.runtime.enter();
        BatchAuthority::<FileInput>::capture(self.runtime, &self.allocation, &self.generation)?
            .check()
    }
}

pub(crate) async fn prepare_metadata_store<'a>(
    runtime: Option<&'a RuntimeContext>,
    original: &'a ObjectInstance,
    field: &str,
    value: &Value,
) -> BuiltinResult<(ObjectInstance, MetadataStoreFence<'a>)> {
    let runtime = runtime.ok_or_else(|| {
        error(
            CALLER,
            "RunMat:parquetDatastore:MetadataContextRequired",
            "assigning Parquet file or variable metadata requires the original selected native workspace",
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
            let authority =
                BatchAuthority::<FileInput>::capture(runtime, &allocation, &source.generation)?;
            let replacement = if field == "Files" {
                prepare_inventory(&authority, original, value, source.generation.clone()).await?
            } else {
                let mut replacement =
                    prepare_variable_metadata(&authority, original, field, value, &source.paths)
                        .await?;
                if transaction.source().is_none() {
                    let session = runtime.session_lease();
                    let owner = ParquetDatastoreCursor::new(Some(session.clone()));
                    owner
                        .begin(&session)
                        .and_then(|prepared| prepared.observe(source.clone()))
                        .map_err(|cause| cursor::owner_error(CALLER, cause))?;
                    replacement = replacement.with_parquet_datastore_cursor(owner);
                }
                replacement
            };
            authority.check()?;
            Ok::<_, crate::RuntimeError>((replacement, transaction, source.generation.clone()))
        })
        .await?;
    Ok((
        replacement,
        MetadataStoreFence {
            runtime,
            allocation,
            generation,
            _original: original,
        },
    ))
}

async fn prepare_inventory(
    authority: &BatchAuthority<'_, FileInput>,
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
    let mut inventory = InventoryReadback::default();
    for name in names {
        authority.check()?;
        let requested = Path::new(&name);
        if name.trim().is_empty()
            || name.contains('*')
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
        inventory.push(path)?;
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
    let projected = inventory.files(cell)?;
    let folders = inventory.folders()?;
    let updates = [("Files", &projected), ("Folders", &folders)];
    let replacement = replace_metadata(authority, original, updates.into_iter())?;
    let cursor = ParquetDatastoreCursor::bound(
        runtime.session_lease(),
        Arc::new(ParquetDatastoreSource {
            generation,
            authored_locations: inventory.files,
            paths,
            file_set: None,
        }),
    );
    Ok(replacement.with_parquet_datastore_cursor(cursor))
}

async fn prepare_variable_metadata(
    authority: &BatchAuthority<'_, FileInput>,
    original: &ObjectInstance,
    field: &str,
    value: &Value,
    paths: &[PathBuf],
) -> BuiltinResult<ObjectInstance> {
    use runmat_builtins::{ParquetDatastoreControl, ParquetVariableNamingRule};
    let control = ParquetDatastoreControl::parse(field).ok_or_else(|| invalid(CALLER))?;
    let original_controls = DatastoreProjectionOptions::from_descriptor(original)?;
    let mut controls = original_controls.clone();
    controls.set(control, value)?;
    let runtime = authority.runtime;
    let allocation = authority.allocation;
    let check = || authority.check();
    let mut locations =
        locations::Cursor::new(paths, locations::Options::parquet(original, CALLER)?);
    let file = authority
        .guard(locations.next_file(&authority.input, runtime, CALLER))
        .await?
        .ok_or_else(|| invalid(CALLER))?;
    let preserve_names = if control == ParquetDatastoreControl::VariableNamingRule
        && original_controls.naming_rule() == ParquetVariableNamingRule::Modify
        && controls.naming_rule() == ParquetVariableNamingRule::Preserve
    {
        let names = authority
            .guard(PinnedParquetBatches::variable_names(
                runtime,
                allocation,
                &file,
                &original_controls,
                false,
                &check,
            ))
            .await?;
        Some(names_array(&names, true, false)?)
    } else {
        None
    };
    let replacement = replace_metadata(
        authority,
        original,
        std::iter::once((field, value)).chain(
            preserve_names
                .as_ref()
                .map(|value| ("VariableNames", value)),
        ),
    )?;
    let controls = DatastoreProjectionOptions::from_descriptor(&replacement)?;
    authority
        .guard(PinnedParquetBatches::prepare_binding(
            runtime, allocation, &file, &controls, &check,
        ))
        .await?;
    Ok(replacement)
}

fn replace_metadata<'a>(
    authority: &BatchAuthority<'_, FileInput>,
    original: &ObjectInstance,
    updates: impl Iterator<Item = (&'a str, &'a Value)> + Clone,
) -> BuiltinResult<ObjectInstance> {
    let runtime = authority.runtime;
    let mut replacement = original.clone();
    crate::execution::object::replacement::replace_properties_captured(
        runtime,
        authority.allocation,
        &mut replacement,
        updates,
        |message, cause| {
            host_allocation_runtime_error(
                Some(runtime),
                "RunMat:parquetDatastore:Metadata",
                message,
                cause,
            )
        },
        |message| {
            crate::build_runtime_error(message)
                .with_builtin(CALLER)
                .with_identifier("RunMat:parquetDatastore:Metadata")
                .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
                .build()
        },
    )?;
    Ok(replacement)
}
#[derive(Default)]
struct InventoryReadback {
    files: Vec<String>,
    folders: Vec<String>,
    seen_folders: HashSet<String>,
}

impl InventoryReadback {
    fn push(&mut self, path: &Path) -> BuiltinResult<()> {
        let folder = path
            .parent()
            .and_then(Path::to_str)
            .ok_or_else(invalid_files)?;
        if self.seen_folders.insert(folder.to_owned()) {
            self.folders.push(folder.to_owned());
        }
        self.files
            .push(path.to_str().ok_or_else(invalid_files)?.to_owned());
        Ok(())
    }

    fn files(&self, cell: bool) -> BuiltinResult<Value> {
        names_array(&self.files, cell, true)
    }

    fn folders(&self) -> BuiltinResult<Value> {
        names_array(&self.folders, true, true)
    }
}

pub(super) fn names_array(names: &[String], cell: bool, column: bool) -> BuiltinResult<Value> {
    let (rows, cols) = if column {
        (names.len(), 1)
    } else {
        (1, names.len())
    };
    if !cell {
        return StringArray::new(names.to_vec(), vec![rows, cols])
            .map(Value::StringArray)
            .map_err(|_| invalid_files());
    }
    let values = names
        .iter()
        .map(|name| Value::CharArray(CharArray::new_row(name)))
        .collect();
    CellArray::new(values, rows, cols)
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
