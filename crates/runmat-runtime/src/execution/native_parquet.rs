//! Native Arrow push decoder shared by the selected datastore and local
//! process composition. It has no filesystem, Runtime, or rehydration port.
//! Callers must admit decoder memory independently of the transport parts.
use ::parquet::{
    arrow::{arrow_reader::ParquetRecordBatchReader, push_decoder::ParquetPushDecoder},
    errors::{ParquetError, Result},
    file::metadata::{FooterTail, PageIndexPolicy, ParquetMetaData, ParquetMetaDataPushDecoder},
    DecodeResult,
};
pub use arrow_array::RecordBatch;
pub use arrow_schema::SchemaRef;
use bytes::Bytes;
use std::{future::Future, ops::Range, pin::Pin};

mod result;
pub use result::{encode_parquet_arrow_batch, ParquetPartitionResults, PreparedParquetBatch};

/// The originating Runtime owns this exact immutable file receipt. Native
/// services do not serialize it or resolve its name again in a worker.
pub struct ParquetWorkInput<'a> {
    pub file: std::sync::Arc<runmat_filesystem::SelectedPinnedFile<'a>>,
    pub file_ordinal: u64,
    pub partition: ParquetPartitionPlan,
    pub schema: SchemaRef,
    pub projection: Box<dyn ParquetBatchProjection + 'a>,
}

/// Project verified physical batches only on the original selected caller.
/// The process service keeps these typed values provisional until retirement.
pub trait ParquetBatchProjection {
    /// Check the original Runtime/filesystem/allocation selection even while
    /// serving worker input, before any output batch is available.
    fn check_authority(&self) -> crate::BuiltinResult<()>;

    fn project<'a>(
        &'a self,
        batch: &'a RecordBatch,
    ) -> Pin<Box<dyn Future<Output = crate::BuiltinResult<super::RootedValue>> + 'a>>;
}

/// Exact unfiltered physical source admitted for one native partition.
/// Variables and predicates are interpreted by the owning Runtime. The
/// worker receives only resolved physical column and row-group indices.
#[derive(Clone, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ParquetPartitionPlan {
    pub row_groups: Option<Range<u64>>,
    pub root_columns: Option<Vec<u64>>,
    pub rows: u64,
    pub batch_rows: u32,
}

impl ParquetPartitionPlan {
    pub fn open(self, metadata: ParquetMetaData) -> Result<ParquetArrowReader> {
        use ::parquet::arrow::{push_decoder::ParquetPushDecoderBuilder, ProjectionMask};
        use std::sync::Arc;

        if self.batch_rows == 0 {
            return Err(invalid("Parquet partition batch row extent is zero"));
        }
        let mut decoder = ParquetPushDecoderBuilder::try_new_decoder(Arc::new(metadata))?;
        let groups = decoder.metadata().row_groups();
        let span = match self.row_groups {
            Some(selected) => {
                let start = usize::try_from(selected.start)
                    .map_err(|_| invalid("Parquet partition row group does not fit the host"))?;
                let end = usize::try_from(selected.end)
                    .map_err(|_| invalid("Parquet partition row group does not fit the host"))?;
                if start >= end || end > groups.len() {
                    return Err(invalid("Parquet partition group span is not in the footer"));
                }
                start..end
            }
            None => 0..groups.len(),
        };
        let rows = groups[span.clone()]
            .iter()
            .try_fold(0_u64, |count, group| {
                u64::try_from(group.num_rows())
                    .ok()
                    .and_then(|rows| count.checked_add(rows))
                    .ok_or_else(|| invalid("Parquet partition has an invalid row count"))
            })?;
        decoder = decoder.with_row_groups(span.collect());
        if rows != self.rows {
            return Err(invalid(
                "Parquet partition rows differ from the selected footer",
            ));
        }
        if let Some(columns) = self.root_columns {
            let schema = decoder.parquet_schema();
            let field_count = schema.root_schema().get_fields().len() as u64;
            if columns.windows(2).any(|pair| pair[0] >= pair[1])
                || columns.last().is_some_and(|index| *index >= field_count)
            {
                return Err(invalid("Parquet partition columns do not match the footer"));
            }
            let mask =
                ProjectionMask::roots(schema, columns.into_iter().map(|index| index as usize));
            decoder = decoder.with_projection(mask);
        }
        Ok(ParquetArrowReader::new(
            decoder.with_batch_size(self.batch_rows as usize).build()?,
        ))
    }
}

const PARQUET_HEADER_BYTES: u64 = 4;
const FOOTER_TRAILER_BYTES: u64 = 8;

/// Footer read geometry, derived solely from the exact selected file size.
pub struct ParquetFooter {
    file_bytes: u64,
    trailer: Range<u64>,
}

impl ParquetFooter {
    pub fn new(file_bytes: u64) -> Result<Self> {
        let start = file_bytes
            .checked_sub(FOOTER_TRAILER_BYTES)
            .filter(|start| *start >= PARQUET_HEADER_BYTES)
            .ok_or_else(|| invalid("missing Parquet footer trailer"))?;
        Ok(Self {
            file_bytes,
            trailer: start..file_bytes,
        })
    }

    pub fn trailer_range(&self) -> Range<u64> {
        self.trailer.clone()
    }

    /// Validate the footer envelope before allocating or reading it.
    pub fn metadata_range(&self, trailer: &[u8]) -> Result<Range<u64>> {
        let tail = FooterTail::try_from(trailer)?;
        metadata_extent(self.trailer.start, tail.metadata_length() as u64)
            .ok_or_else(|| invalid("Parquet footer metadata lies outside the immutable file"))
    }

    pub fn decode(self, trailer: Bytes, metadata: Bytes) -> Result<ParquetMetaData> {
        let range = self.metadata_range(&trailer)?;
        if range.end - range.start != metadata.len() as u64 {
            return Err(invalid("wrong Parquet footer metadata extent"));
        }
        let mut decoder = ParquetMetaDataPushDecoder::try_new(self.file_bytes)?
            .with_page_index_policy(PageIndexPolicy::Skip);
        decoder.push_range(self.trailer, trailer)?;
        decoder.push_range(range, metadata)?;
        match decoder.try_decode()? {
            DecodeResult::Data(metadata) => Ok(metadata),
            DecodeResult::NeedsData(_) | DecodeResult::Finished => Err(invalid(
                "Parquet decoder did not consume its admitted metadata extent",
            )),
        }
    }
}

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

/// A physical batch's ordinal is local to the one admitted decoder
/// partition. Its parent supplies the inventory file and partition order.
pub enum ParquetArrowStep {
    Ranges(Vec<Range<u64>>),
    /// Starts a row group's reader; the caller checkpoints before decoding it.
    RowGroup,
    Batch {
        ordinal: u64,
        batch: RecordBatch,
    },
    Finished {
        batch_count: u64,
    },
}

pub struct ParquetArrowReader {
    decoder: ParquetPushDecoder,
    group: Option<ParquetRecordBatchReader>,
    batches: u64,
}

impl ParquetArrowReader {
    pub fn new(decoder: ParquetPushDecoder) -> Self {
        Self {
            decoder,
            group: None,
            batches: 0,
        }
    }

    pub fn push_range(&mut self, range: Range<u64>, data: Bytes) -> Result<()> {
        if range.end.checked_sub(range.start) != Some(data.len() as u64) {
            return Err(invalid("wrong Parquet row-group range length"));
        }
        self.decoder.push_range(range, data)
    }

    pub fn advance(&mut self) -> Result<ParquetArrowStep> {
        if let Some(group) = &mut self.group {
            if let Some(batch) = group.next() {
                let batch = batch?;
                let ordinal = self.batches;
                self.batches = self
                    .batches
                    .checked_add(1)
                    .ok_or_else(|| invalid("Parquet batch ordinal overflow"))?;
                return Ok(ParquetArrowStep::Batch { ordinal, batch });
            }
            self.group = None;
        }
        match self.decoder.try_next_reader()? {
            DecodeResult::Data(group) => {
                // The extracted reader owns this row group's needed backing.
                self.decoder.clear_all_ranges();
                self.group = Some(group);
                Ok(ParquetArrowStep::RowGroup)
            }
            DecodeResult::NeedsData(ranges) => Ok(ParquetArrowStep::Ranges(ranges)),
            DecodeResult::Finished => Ok(ParquetArrowStep::Finished {
                batch_count: self.batches,
            }),
        }
    }
}

fn invalid(reason: &str) -> ParquetError {
    ParquetError::General(reason.into())
}
