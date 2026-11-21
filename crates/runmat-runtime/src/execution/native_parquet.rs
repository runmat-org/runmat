//! Native Arrow push decoder shared by the selected datastore and local
//! process composition. It has no filesystem, Runtime, or rehydration port.
//! Callers must admit decoder memory independently of the transport parts.
use ::parquet::{
    arrow::{arrow_reader::ParquetRecordBatchReader, push_decoder::ParquetPushDecoder},
    errors::{ParquetError, Result},
    file::metadata::{FooterTail, PageIndexPolicy, ParquetMetaData, ParquetMetaDataPushDecoder},
    DecodeResult,
};
use arrow_array::RecordBatch;
use bytes::Bytes;
use std::ops::Range;

mod result;
pub use result::{encode_parquet_arrow_batch, ParquetPartitionResults};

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
