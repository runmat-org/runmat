//! Admission-order assembly. Files and physical groups are enumerated by
//! the original selected inventory; no worker callback can reorder them.
use super::*;
use crate::builtins::table::import::{partition_method, ParquetParallelFile};
use crate::execution::native_parquet::{ParquetBatchProjection, ParquetWorkInput, RecordBatch};
use runmat_builtins::ParquetPartitionMethod;
use runmat_filesystem::SelectedPinnedFile;
use std::{future::Future, pin::Pin, rc::Rc, sync::Arc};

struct FileScan<'input> {
    file: Arc<SelectedPinnedFile<'input>>,
    projection: Rc<ParquetParallelFile>,
    ordinal: u64,
    group: usize,
}

struct ProjectOnOrigin<'a, 'selection> {
    authority: &'a BatchAuthority<'selection, FileInput>,
    projection: Rc<ParquetParallelFile>,
}

impl ParquetBatchProjection for ProjectOnOrigin<'_, '_> {
    fn check_authority(&self) -> BuiltinResult<()> {
        self.authority.check()
    }

    fn project<'a>(
        &'a self,
        batch: &'a RecordBatch,
    ) -> Pin<Box<dyn Future<Output = BuiltinResult<RootedValue>> + 'a>> {
        Box::pin(async move {
            let authority = self.authority;
            let check = || authority.check();
            authority
                .guard(self.projection.convert(
                    authority.runtime,
                    authority.allocation,
                    Some(batch),
                    &check,
                ))
                .await
        })
    }
}

pub(super) async fn scan(
    runtime: &RuntimeContext,
    allocation: &CapturedHostAllocation,
    descriptor: &ObjectInstance,
    paths: &[PathBuf],
    authority: &BatchAuthority<'_, FileInput>,
) -> BuiltinResult<RootedValue> {
    let execution = runtime.execution();
    let pool = execution.selected_parquet_pool().map_err(|cause| {
        crate::build_runtime_error(format!(
            "readall: cannot use the selected bounded Parquet worker pool: {cause}"
        ))
        .with_builtin("readall")
        .with_identifier("RunMat:readall:ParallelUnavailable")
        .with_source(cause)
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
    })?;
    let workers = pool.workers as usize;
    if workers == 0 {
        return Err(error(
            "readall",
            "RunMat:readall:ParallelUnavailable",
            "no bounded local Parquet worker is available",
        ));
    }
    let batch_rows = descriptor_batch_rows(runtime, descriptor, "readall")?.unwrap_or(1024) as u32;
    let method = partition_method(
        descriptor
            .property("PartitionMethod")
            .ok_or_else(|| invalid("readall"))?,
    )?;
    let method = match (method, read_size(descriptor, "readall")?) {
        (ParquetPartitionMethod::Auto, ReadSize::File) => ParquetPartitionMethod::File,
        (ParquetPartitionMethod::Auto, _) => ParquetPartitionMethod::RowGroup,
        (method @ ParquetPartitionMethod::File, ReadSize::File)
        | (method @ ParquetPartitionMethod::RowGroup, ReadSize::RowGroup | ReadSize::Rows(_))
        | (method @ ParquetPartitionMethod::Bytes, ReadSize::RowGroup) => method,
        _ => return Err(error(
            "readall",
            "RunMat:readall:InvalidParquetPartition",
            "PartitionMethod='file' requires file ReadSize, 'bytes' requires rowgroup ReadSize, and 'rowgroup' requires rowgroup or numeric ReadSize",
        )),
    };
    let block_bytes = array_datastore_positive_double_integer(
        descriptor
            .property("BlockSize")
            .ok_or_else(|| invalid("readall"))?,
        "BlockSize",
    )? as u64;
    let controls = DatastoreProjectionOptions::from_descriptor(descriptor)?;
    // Every wave in this invocation belongs to the same selected generation.
    // Another pool with the same number of workers is not a substitute.
    let check = || {
        authority.check()?;
        execution
            .check_selected_parquet_pool(&pool.handle)
            .map_err(|cause| cause.into_runtime_error_in_context(Some(runtime)))
    };
    let mut suffix = Suffix::new(None);
    let mut binding = None;
    let mut file_ordinal = 0_u64;
    if matches!(&authority.input, FileInput::Live(_)) {
        return Err(error(
            "readall",
            "RunMat:parquetDatastore:ParallelInput",
            "parallel reads require an immutable input inventory",
        ));
    }
    let mut current: Option<FileScan<'_>> = None;
    let mut locations =
        locations::Cursor::new(paths, locations::Options::parquet(descriptor, "readall")?);
    loop {
        let mut wave = Vec::new();
        let mut projections = Vec::new();
        while wave.len() < workers {
            check()?;
            if current.is_none() {
                let Some(file) = authority
                    .guard(locations.next_file(&authority.input, runtime, "readall"))
                    .await?
                else {
                    break;
                };
                let projection = authority
                    .guard(ParquetParallelFile::prepare(
                        runtime,
                        allocation,
                        &file,
                        &controls,
                        &mut binding,
                        &check,
                    ))
                    .await?;
                let crate::builtins::table::import::DatastoreFile::Pinned(file) = file else {
                    return Err(invalid("readall"));
                };
                let ordinal = file_ordinal;
                file_ordinal = ordinal.checked_add(1).ok_or_else(|| invalid("readall"))?;
                current = Some(FileScan {
                    file: Arc::new(file),
                    projection: Rc::new(projection),
                    ordinal,
                    group: 0,
                });
            }
            let file = current.as_mut().expect("selected Parquet file");
            let Some(partition) = file.projection.next_plan(
                &mut file.group,
                method,
                block_bytes,
                batch_rows,
                &check,
            )?
            else {
                current = None;
                continue;
            };
            wave.push(ParquetWorkInput {
                file: Arc::clone(&file.file),
                file_ordinal: file.ordinal,
                schema: file.projection.schema(),
                partition,
                projection: Box::new(ProjectOnOrigin {
                    authority,
                    projection: Rc::clone(&file.projection),
                }),
            });
            projections.push(Rc::clone(&file.projection));
        }
        if wave.is_empty() {
            break;
        }
        // Do not wrap the whole supervisor in the short-circuiting range
        // guard: it has to retain cancellation long enough to reap the child.
        let results = execution
            .execute_selected_parquet_wave(&pool.handle, wave, runtime)
            .map_err(|cause| cause.into_runtime_error_in_context(Some(runtime)))?
            .await
            .map_err(|cause| cause.into_runtime_error_in_context(Some(runtime)))?;
        check()?;
        if results.len() != projections.len() {
            return Err(invalid("readall"));
        }
        for (batches, projection) in results.into_iter().zip(projections) {
            if batches.is_empty() {
                let empty = authority
                    .guard(projection.convert(runtime, allocation, None, &check))
                    .await?;
                authority
                    .guard(suffix.append(runtime, allocation, empty))
                    .await?;
                continue;
            }
            for table in batches {
                authority
                    .guard(suffix.append(runtime, allocation, table))
                    .await?;
            }
        }
    }
    let output = authority.guard(suffix.finish(runtime, allocation)).await?;
    check()?;
    Ok(output)
}
