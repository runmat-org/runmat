//! Drive Arrow's request/response decoders from exact immutable input ranges.
//! Transport parts are bounded. Arrow retains the physical footer and one row
//! group's columns, including codec scratch, so only unrestricted operations
//! can select this path. A record-batch row count is not a memory permit.
use super::*;
use crate::context::{host_allocation::CapturedHostAllocation, RuntimeContext};
use crate::execution::RootedValue;
use ::parquet::{
    arrow::{
        arrow_reader::ParquetRecordBatchReader,
        push_decoder::{ParquetPushDecoder, ParquetPushDecoderBuilder},
    },
    file::metadata::{FooterTail, PageIndexPolicy, ParquetMetaData, ParquetMetaDataPushDecoder},
    DecodeResult,
};
use arrow_array::RecordBatch;
use bytes::Bytes;
use runmat_filesystem::SelectedPinnedFile;
use std::{ops::Range, sync::Arc};

mod window;
pub(in crate::builtins::table) use window::{PhysicalWindow, ReadSelection};

#[derive(Clone, Copy)]
pub(in crate::builtins::table) enum ReadUnit {
    File,
    RowGroup,
    Rows,
}

pub(in crate::builtins::table) struct PinnedParquetBatches<'a> {
    file: SelectedPinnedFile<'a>,
    options: ParquetReadOptions,
    projection: projection::TableProjection,
    decoder: ParquetPushDecoder,
    group: Option<ParquetRecordBatchReader>,
    emitted: bool,
    finished: bool,
    physical_window: Option<PhysicalWindow>,
}

impl<'a> PinnedParquetBatches<'a> {
    pub(in crate::builtins::table) async fn prepare_binding(
        runtime: &RuntimeContext,
        allocation: &CapturedHostAllocation,
        file: &SelectedPinnedFile<'_>,
        controls: &DatastoreProjectionOptions,
        check: &impl Fn() -> BuiltinResult<()>,
    ) -> BuiltinResult<ParquetDatastoreBinding> {
        require_ordinary(runtime, allocation)?;
        let metadata = footer(file, check).await?;
        let decoder =
            ParquetPushDecoderBuilder::try_new_decoder(Arc::new(metadata)).map_err(decode)?;
        check()?;
        ParquetDatastoreBinding::prepare(decoder.schema(), decoder.parquet_schema(), controls)
    }

    pub(in crate::builtins::table) async fn variable_names(
        runtime: &RuntimeContext,
        allocation: &CapturedHostAllocation,
        file: &SelectedPinnedFile<'_>,
        controls: &DatastoreProjectionOptions,
        selected_only: bool,
        check: &impl Fn() -> BuiltinResult<()>,
    ) -> BuiltinResult<Vec<String>> {
        require_ordinary(runtime, allocation)?;
        let metadata = footer(file, check).await?;
        let decoder =
            ParquetPushDecoderBuilder::try_new_decoder(Arc::new(metadata)).map_err(decode)?;
        check()?;
        if selected_only {
            ParquetDatastoreBinding::selected_variable_names(decoder.schema(), controls)
        } else {
            ParquetDatastoreBinding::variable_names(decoder.schema(), controls)
        }
    }

    pub(in crate::builtins::table) async fn first_available_unit(
        file: &SelectedPinnedFile<'_>,
        first_group: usize,
        first_row: usize,
        unit: ReadUnit,
        check: &impl Fn() -> BuiltinResult<()>,
    ) -> BuiltinResult<Option<usize>> {
        let metadata = footer(file, check).await?;
        match unit {
            // A physically empty file is still a file-mode unit. A file
            // with no row groups supplies no group-mode unit.
            ReadUnit::File => return Ok(Some(first_group)),
            ReadUnit::RowGroup => {
                return Ok((first_group < metadata.num_row_groups()).then_some(first_group));
            }
            ReadUnit::Rows => {}
        }
        for (group, row_group) in metadata.row_groups().iter().enumerate().skip(first_group) {
            check()?;
            let rows = usize::try_from(row_group.num_rows()).map_err(decode)?;
            let row = if group == first_group { first_row } else { 0 };
            if row < rows {
                return Ok(Some(group));
            }
        }
        Ok(None)
    }

    pub(in crate::builtins::table) async fn open(
        runtime: &RuntimeContext,
        allocation: &CapturedHostAllocation,
        file: SelectedPinnedFile<'a>,
        controls: &DatastoreProjectionOptions,
        binding: &mut Option<ParquetDatastoreBinding>,
        batch_rows: Option<usize>,
        selection: ReadSelection,
        check: &impl Fn() -> BuiltinResult<()>,
    ) -> BuiltinResult<Self> {
        require_ordinary(runtime, allocation)?;
        check()?;
        let metadata = footer(&file, check).await?;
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
        Ok(Self {
            file,
            options,
            projection,
            decoder: decoder.build().map_err(decode)?,
            group: None,
            emitted: false,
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
            if let Some(group) = &mut self.group {
                if let Some(batch) = group.next() {
                    let batch = batch.map_err(decode)?;
                    let value = self
                        .convert(runtime, allocation, Some(&batch), rows, check)
                        .await?;
                    self.emitted = true;
                    return Ok(Some(value));
                }
                self.group = None;
            }
            match self.decoder.try_next_reader().map_err(decode)? {
                DecodeResult::Data(group) => {
                    // The extracted reader owns exactly this row group.
                    self.decoder.clear_all_ranges();
                    self.group = Some(group);
                }
                DecodeResult::NeedsData(ranges) => {
                    for range in ranges {
                        let bytes = read_range(&self.file, &range, check).await?;
                        self.decoder.push_range(range, bytes).map_err(decode)?;
                    }
                }
                DecodeResult::Finished => {
                    self.finished = true;
                    if self.emitted {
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
        check()?;
        let mut columns = self.projection.columns()?;
        let height = if let Some(batch) = batch {
            let batch = self
                .projection
                .retain_matching(Some(runtime), batch, check)
                .await?;
            let batch = if let Some(rows) = rows.filter(|rows| *rows < batch.num_rows()) {
                std::borrow::Cow::Owned(batch.slice(0, rows))
            } else {
                batch
            };
            self.projection.append(&batch, &mut columns)?;
            batch.num_rows()
        } else {
            0
        };
        let zoned = self.projection.supports_zoned(&columns);
        let result = self
            .projection
            .finish(Some(runtime), &self.options, columns, height, zoned, check)
            .await?;
        RootedValue::in_captured_context(result, runtime, allocation)
    }
}

async fn footer(
    file: &SelectedPinnedFile<'_>,
    check: &impl Fn() -> BuiltinResult<()>,
) -> BuiltinResult<ParquetMetaData> {
    let size = file.size();
    let trailer_range = size
        .checked_sub(FOOTER_TRAILER_BYTES)
        .filter(|start| *start >= PARQUET_HEADER_BYTES)
        .ok_or_else(|| decode("missing Parquet footer trailer"))?..size;
    let trailer = read_range(file, &trailer_range, check).await?;
    let tail = FooterTail::try_from(trailer.as_ref()).map_err(decode)?;
    let metadata_range = metadata_extent(trailer_range.start, tail.metadata_length() as u64)
        .ok_or_else(|| decode("Parquet footer metadata lies outside the immutable file"))?;
    let metadata = read_range(file, &metadata_range, check).await?;
    check()?;
    let mut decoder = ParquetMetaDataPushDecoder::try_new(file.size())
        .map_err(decode)?
        .with_page_index_policy(PageIndexPolicy::Skip);
    decoder.push_range(trailer_range, trailer).map_err(decode)?;
    decoder
        .push_range(metadata_range, metadata)
        .map_err(decode)?;
    let result = decoder.try_decode().map_err(decode)?;
    check()?;
    match result {
        DecodeResult::Data(metadata) => Ok(metadata),
        DecodeResult::NeedsData(_) | DecodeResult::Finished => Err(decode(
            "Parquet decoder did not consume its admitted metadata extent",
        )),
    }
}

const PARQUET_HEADER_BYTES: u64 = 4;
const FOOTER_TRAILER_BYTES: u64 = 8;

/// Establish the on-file metadata envelope before Arrow can decode or
/// allocate it. This bounds offsets, not the parser/storage allocations.
fn metadata_extent(trailer_start: u64, metadata_bytes: u64) -> Option<Range<u64>> {
    let start = trailer_start.checked_sub(metadata_bytes)?;
    (metadata_bytes != 0 && start >= PARQUET_HEADER_BYTES).then_some(start..trailer_start)
}

#[cfg(test)]
#[test]
fn parquet_footer_extent_stays_between_header_and_trailer() {
    assert_eq!(metadata_extent(56, 20), Some(36..56));
    assert_eq!(metadata_extent(56, 52), Some(4..56));
    assert_eq!(metadata_extent(56, 53), None);
    assert_eq!(metadata_extent(56, 57), None);
    assert_eq!(metadata_extent(56, 0), None);
}

async fn read_range(
    file: &SelectedPinnedFile<'_>,
    range: &Range<u64>,
    check: &impl Fn() -> BuiltinResult<()>,
) -> BuiltinResult<Bytes> {
    use runmat_filesystem::workspace::streaming::MAX_WORKSPACE_HOST_PART_BYTES;

    check()?;
    let extent = range
        .end
        .checked_sub(range.start)
        .filter(|extent| *extent != 0 && range.end <= file.size())
        .and_then(|extent| usize::try_from(extent).ok())
        .ok_or_else(|| decode("Parquet range is outside the immutable file"))?;
    let (mut grant, _revoker) = file.range_grant(range.clone()).map_err(decode)?;
    let mut cursor = range.start;
    if extent <= MAX_WORKSPACE_HOST_PART_BYTES {
        let bytes = grant.read_range(cursor, extent).await.map_err(decode)?;
        check()?;
        return Ok(Bytes::from(bytes));
    }
    let mut result = Vec::new();
    result.try_reserve_exact(extent).map_err(decode)?;
    while cursor != range.end {
        check()?;
        let count = (range.end - cursor).min(MAX_WORKSPACE_HOST_PART_BYTES as u64) as usize;
        let part = grant.read_range(cursor, count).await.map_err(decode)?;
        check()?;
        result.extend(part);
        cursor += count as u64;
    }
    Ok(Bytes::from(result))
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
