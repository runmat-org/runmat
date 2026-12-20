//! Drive Arrow's request/response decoders from exact immutable input ranges.
//! Transport parts are bounded. Arrow retains the physical footer and one row
//! group's columns, including codec scratch, so only unrestricted operations
//! can select this path. A record-batch row count is not a memory permit.
use super::*;
use crate::context::{host_allocation::CapturedHostAllocation, RuntimeContext};
use crate::execution::{
    native_parquet::{ParquetArrowReader, ParquetArrowStep, ParquetFooter},
    RootedValue,
};
use ::parquet::{arrow::push_decoder::ParquetPushDecoderBuilder, file::metadata::ParquetMetaData};
use arrow_array::RecordBatch;
use runmat_filesystem::SelectedPinnedFile;

/// Serial reads hold one open file for both footer and column ranges.
/// Only immutable inputs can be delegated to parallel workers.
pub(in crate::builtins::table) enum DatastoreFile<'a> {
    Pinned(SelectedPinnedFile<'a>),
    Native {
        path: std::path::PathBuf,
        size: u64,
        handle: std::sync::Mutex<runmat_filesystem::File>,
    },
}

impl DatastoreFile<'_> {
    fn size(&self) -> u64 {
        match self {
            Self::Pinned(file) => file.size(),
            Self::Native { size, .. } => *size,
        }
    }

    pub(in crate::builtins::table) fn metadata(&self) -> std::io::Result<(&std::path::Path, u64)> {
        match self {
            Self::Pinned(file) => file.metadata(),
            Self::Native { path, size, .. } => Ok((path, *size)),
        }
    }
}

use std::sync::Arc;

mod window;
mod parallel;
mod range;
pub(in crate::builtins::table) use parallel::ParquetParallelFile;
#[cfg(test)]
pub(in crate::builtins::table) use range::read_admitted_range;
use range::read_range;
pub(in crate::builtins::table) use window::{PhysicalWindow, ReadSelection};

#[derive(Clone, Copy)]
pub(in crate::builtins::table) enum ReadUnit {
    File,
    RowGroup,
    Rows,
}

/// The exact selected file and the footer read through its immutable grant.
/// Cursor discovery transfers both to the decoder for the chosen unit.
pub(in crate::builtins::table) struct PreparedParquetInput<'a> {
    file: DatastoreFile<'a>,
    metadata: ParquetMetaData,
}

impl<'a> PreparedParquetInput<'a> {
    pub(in crate::builtins::table) async fn open(
        runtime: &RuntimeContext,
        allocation: &CapturedHostAllocation,
        file: DatastoreFile<'a>,
        check: &impl Fn() -> BuiltinResult<()>,
    ) -> BuiltinResult<Self> {
        require_ordinary(runtime, allocation)?;
        let metadata = footer(runtime, allocation, &file, check).await?;
        Ok(Self { file, metadata })
    }

    pub(in crate::builtins::table) fn first_available_unit(
        &self,
        first_group: usize,
        first_row: usize,
        unit: ReadUnit,
        check: &impl Fn() -> BuiltinResult<()>,
    ) -> BuiltinResult<Option<usize>> {
        check()?;
        match unit {
            // A physically empty file is still a file-mode unit. A file
            // with no row groups supplies no group-mode unit.
            ReadUnit::File => return Ok(Some(first_group)),
            ReadUnit::RowGroup => {
                return Ok((first_group < self.metadata.num_row_groups()).then_some(first_group));
            }
            ReadUnit::Rows => {}
        }
        for (group, row_group) in self
            .metadata
            .row_groups()
            .iter()
            .enumerate()
            .skip(first_group)
        {
            check()?;
            let rows = usize::try_from(row_group.num_rows()).map_err(decode)?;
            let row = if group == first_group { first_row } else { 0 };
            if row < rows {
                return Ok(Some(group));
            }
        }
        Ok(None)
    }
}

pub(in crate::builtins::table) struct PinnedParquetBatches<'a> {
    file: DatastoreFile<'a>,
    options: ParquetReadOptions,
    projection: projection::TableProjection,
    decoder: ParquetArrowReader,
    finished: bool,
    physical_window: Option<PhysicalWindow>,
}

impl<'a> PinnedParquetBatches<'a> {
    pub(in crate::builtins::table) async fn prepare_binding(
        runtime: &RuntimeContext,
        allocation: &CapturedHostAllocation,
        file: &DatastoreFile<'_>,
        controls: &DatastoreProjectionOptions,
        check: &impl Fn() -> BuiltinResult<()>,
    ) -> BuiltinResult<ParquetDatastoreBinding> {
        require_ordinary(runtime, allocation)?;
        let metadata = footer(runtime, allocation, file, check).await?;
        let decoder =
            ParquetPushDecoderBuilder::try_new_decoder(Arc::new(metadata)).map_err(decode)?;
        check()?;
        ParquetDatastoreBinding::prepare(decoder.schema(), decoder.parquet_schema(), controls)
    }

    pub(in crate::builtins::table) async fn variable_names(
        runtime: &RuntimeContext,
        allocation: &CapturedHostAllocation,
        file: &DatastoreFile<'_>,
        controls: &DatastoreProjectionOptions,
        selected_only: bool,
        check: &impl Fn() -> BuiltinResult<()>,
    ) -> BuiltinResult<Vec<String>> {
        require_ordinary(runtime, allocation)?;
        let metadata = footer(runtime, allocation, file, check).await?;
        let decoder =
            ParquetPushDecoderBuilder::try_new_decoder(Arc::new(metadata)).map_err(decode)?;
        check()?;
        if selected_only {
            ParquetDatastoreBinding::selected_variable_names(decoder.schema(), controls)
        } else {
            ParquetDatastoreBinding::variable_names(decoder.schema(), controls)
        }
    }

    pub(in crate::builtins::table) async fn open(
        runtime: &RuntimeContext,
        allocation: &CapturedHostAllocation,
        file: DatastoreFile<'a>,
        controls: &DatastoreProjectionOptions,
        binding: &mut Option<ParquetDatastoreBinding>,
        batch_rows: Option<usize>,
        selection: ReadSelection,
        check: &impl Fn() -> BuiltinResult<()>,
    ) -> BuiltinResult<Self> {
        let prepared = PreparedParquetInput::open(runtime, allocation, file, check).await?;
        Self::open_prepared(
            runtime, allocation, prepared, controls, binding, batch_rows, selection, check,
        )
    }

    pub(in crate::builtins::table) fn open_prepared(
        runtime: &RuntimeContext,
        allocation: &CapturedHostAllocation,
        prepared: PreparedParquetInput<'a>,
        controls: &DatastoreProjectionOptions,
        binding: &mut Option<ParquetDatastoreBinding>,
        batch_rows: Option<usize>,
        selection: ReadSelection,
        check: &impl Fn() -> BuiltinResult<()>,
    ) -> BuiltinResult<Self> {
        require_ordinary(runtime, allocation)?;
        check()?;
        let PreparedParquetInput { file, metadata } = prepared;
        let decoder =
            ParquetPushDecoderBuilder::try_new_decoder(Arc::new(metadata)).map_err(decode)?;
        let (projection, options) = if let Some(binding) = binding.as_ref() {
            binding.projection(decoder.schema(), decoder.parquet_schema())?
        } else {
            let first = ParquetDatastoreBinding::prepare(
                decoder.schema(),
                decoder.parquet_schema(),
                controls,
            )?;
            let result = first.projection(decoder.schema(), decoder.parquet_schema())?;
            *binding = Some(first);
            result
        };
        let (row_groups, selected, physical_window) = match selection {
            ReadSelection::Rows { group, row, count } => {
                let planned = window::plan(decoder.metadata(), group, row, count, check)?;
                (planned.groups, planned.selection, Some(planned.window))
            }
            ReadSelection::Group(group) if group < decoder.metadata().num_row_groups() => {
                (vec![group], None, None)
            }
            ReadSelection::Group(_) => {
                return Err(invalid_argument("Parquet row group is no longer selected"))
            }
            ReadSelection::All => (
                selected_row_groups(decoder.metadata().num_row_groups(), &options)?,
                None,
                None,
            ),
        };
        let mut decoder = decoder
            .with_projection(projection.mask())
            .with_row_groups(row_groups);
        if let Some(rows) = selected {
            decoder = decoder.with_row_selection(rows);
        }
        if let Some(rows) = batch_rows {
            decoder = decoder.with_batch_size(rows);
        }
        check()?;
        let decoder = ParquetArrowReader::new(decoder.build().map_err(decode)?);
        check()?;
        Ok(Self {
            file,
            options,
            projection,
            decoder,
            finished: false,
            physical_window,
        })
    }

    pub(in crate::builtins::table) fn physical_window(&self) -> Option<PhysicalWindow> {
        self.physical_window
    }

    pub(in crate::builtins::table) async fn next(
        &mut self,
        runtime: &RuntimeContext,
        allocation: &CapturedHostAllocation,
        check: &impl Fn() -> BuiltinResult<()>,
    ) -> BuiltinResult<Option<RootedValue>> {
        self.next_with_limit(runtime, allocation, None, check).await
    }

    /// Restrict the already filtered batch before constructing tabular
    /// output. The caller owns the cross-batch row limit.
    pub(in crate::builtins::table) async fn next_with_limit(
        &mut self,
        runtime: &RuntimeContext,
        allocation: &CapturedHostAllocation,
        rows: Option<usize>,
        check: &impl Fn() -> BuiltinResult<()>,
    ) -> BuiltinResult<Option<RootedValue>> {
        require_ordinary(runtime, allocation)?;
        if self.finished {
            return Ok(None);
        }
        let mut cooperation = runtime.cpu_cooperation();
        loop {
            check()?;
            cooperation
                .checkpoint(1)
                .await
                .map_err(|cause| cause.into_runtime_error_in_context(Some(runtime)))?;
            check()?;
            match self.decoder.advance().map_err(decode)? {
                ParquetArrowStep::Batch { batch, .. } => {
                    return self
                        .convert(runtime, allocation, Some(&batch), rows, check)
                        .await
                        .map(Some);
                }
                ParquetArrowStep::RowGroup => {}
                ParquetArrowStep::Ranges(ranges) => {
                    for range in ranges {
                        let bytes =
                            read_range(runtime, allocation, &self.file, &range, check).await?;
                        self.decoder.push_range(range, bytes).map_err(decode)?;
                    }
                }
                ParquetArrowStep::Finished { batch_count } => {
                    self.finished = true;
                    if batch_count != 0 {
                        return Ok(None);
                    }
                    // A zero-row file still contributes its table schema.
                    let empty = self.convert(runtime, allocation, None, rows, check).await?;
                    return Ok(Some(empty));
                }
            }
        }
    }

    async fn convert(
        &self,
        runtime: &RuntimeContext,
        allocation: &CapturedHostAllocation,
        batch: Option<&RecordBatch>,
        rows: Option<usize>,
        check: &impl Fn() -> BuiltinResult<()>,
    ) -> BuiltinResult<RootedValue> {
        project_batch(
            runtime,
            allocation,
            &self.projection,
            &self.options,
            batch,
            rows,
            check,
        )
        .await
    }
}

async fn project_batch(
    runtime: &RuntimeContext,
    allocation: &CapturedHostAllocation,
    projection: &projection::TableProjection,
    options: &ParquetReadOptions,
    batch: Option<&RecordBatch>,
    rows: Option<usize>,
    check: &impl Fn() -> BuiltinResult<()>,
) -> BuiltinResult<RootedValue> {
    check()?;
    let mut columns = projection.columns()?;
    let height = if let Some(batch) = batch {
        let batch = projection
            .retain_matching(Some(runtime), batch, check)
            .await?;
        let batch = if let Some(rows) = rows.filter(|rows| *rows < batch.num_rows()) {
            std::borrow::Cow::Owned(batch.slice(0, rows))
        } else {
            batch
        };
        projection.append(&batch, &mut columns)?;
        batch.num_rows()
    } else {
        0
    };
    let zoned = projection.supports_zoned(&columns);
    let result = projection
        .finish(Some(runtime), options, columns, height, zoned, check)
        .await?;
    RootedValue::in_captured_context(result, runtime, allocation)
}

async fn footer(
    runtime: &RuntimeContext,
    allocation: &CapturedHostAllocation,
    file: &DatastoreFile<'_>,
    check: &impl Fn() -> BuiltinResult<()>,
) -> BuiltinResult<ParquetMetaData> {
    let plan = ParquetFooter::new(file.size()).map_err(decode)?;
    let trailer = read_range(runtime, allocation, file, &plan.trailer_range(), check).await?;
    let metadata_range = plan.metadata_range(&trailer).map_err(decode)?;
    let metadata = read_range(runtime, allocation, file, &metadata_range, check).await?;
    check()?;
    let result = plan.decode(trailer, metadata).map_err(decode)?;
    check()?;
    Ok(result)
}

fn require_ordinary(
    runtime: &RuntimeContext,
    allocation: &CapturedHostAllocation,
) -> BuiltinResult<()> {
    if allocation.is_managed() {
        return Err(decode(
            "Arrow row-group decoding requires an unrestricted workspace",
        ));
    }
    allocation.check(runtime).map_err(decode)?;
    Ok(())
}

fn decode(source: impl std::fmt::Display) -> crate::RuntimeError {
    table_error(
        &TABLE_ERROR_UNSUPPORTED_FILE,
        format!("parquetDatastore: {source}"),
    )
}
