//! Lossless physical Arrow batches for a selected native Parquet attempt.
//! The parent already has the projected schema and exact physical row
//! count from the source plan. RunMat value projection happens after ingress.
use arrow_array::RecordBatch;
use arrow_ipc::{reader::StreamReader, writer::StreamWriter, MessageHeader};
use arrow_schema::SchemaRef;
use std::io::{self, Write};

/// Encode one physical batch as the standard uncompressed Arrow IPC stream.
/// This limit governs the encoded result, not the worker's Arrow allocations.
pub fn encode_parquet_arrow_batch(batch: &RecordBatch, limit: usize) -> io::Result<Vec<u8>> {
    let mut output = BoundedStream {
        bytes: Vec::new(),
        limit,
    };
    let mut writer = StreamWriter::try_new(&mut output, batch.schema_ref()).map_err(invalid)?;
    writer.write(batch).map_err(invalid)?;
    writer.finish().map_err(invalid)?;
    drop(writer);
    Ok(output.bytes)
}

struct BoundedStream {
    bytes: Vec<u8>,
    limit: usize,
}

impl Write for BoundedStream {
    fn write(&mut self, part: &[u8]) -> io::Result<usize> {
        if self
            .bytes
            .len()
            .checked_add(part.len())
            .is_none_or(|end| end > self.limit)
        {
            return Err(invalid(
                "encoded Parquet batch exceeds its admitted output extent",
            ));
        }
        self.bytes.try_reserve_exact(part.len()).map_err(invalid)?;
        self.bytes.extend_from_slice(part);
        Ok(part.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Ordered receiver for one exact planned partition. The process owner
/// authenticates the attempt/partition and retains its pending result until
/// the original child has retired.
pub struct ParquetPartitionResults {
    schema: SchemaRef,
    remaining_rows: u64,
    next_batch: u64,
    max_batch_bytes: usize,
}

impl ParquetPartitionResults {
    pub fn new(schema: SchemaRef, rows: u64, max_batch_bytes: usize) -> Self {
        Self {
            schema,
            remaining_rows: rows,
            next_batch: 0,
            max_batch_bytes,
        }
    }

    pub fn next_batch_ordinal(&self) -> u64 {
        self.next_batch
    }

    pub fn max_batch_bytes(&self) -> usize {
        self.max_batch_bytes
    }

    /// Reject missing/replayed ordinals, wrong schemas, or impossible
    /// extents before making this batch visible to selected table projection.
    pub fn accept(&mut self, ordinal: u64, input: &[u8]) -> io::Result<RecordBatch> {
        if ordinal != self.next_batch {
            return Err(invalid(
                "Parquet worker batch ordinal is not the next planned ordinal",
            ));
        }
        if input.len() > self.max_batch_bytes {
            return Err(invalid(
                "Parquet worker batch exceeds its admitted output extent",
            ));
        }
        let rows = inspect_batch_extent(input, self.remaining_rows)?;
        let mut reader = StreamReader::try_new(input, None).map_err(invalid)?;
        let received_schema = reader.schema();
        if received_schema.as_ref() != self.schema.as_ref()
            || received_schema
                .fields()
                .iter()
                .zip(self.schema.fields())
                .any(|(received, expected)| {
                    received.dict_is_ordered() != expected.dict_is_ordered()
                })
        {
            return Err(invalid(
                "Parquet worker batch schema differs from the parent projection",
            ));
        }
        let batch = reader
            .next()
            .ok_or_else(|| invalid("Parquet worker response omitted its declared batch"))?
            .map_err(invalid)?;
        if batch.num_rows() as u64 != rows || reader.next().is_some() {
            return Err(invalid(
                "Parquet worker response differs from its batch manifest",
            ));
        }
        self.next_batch = self
            .next_batch
            .checked_add(1)
            .ok_or_else(|| invalid("Parquet worker batch ordinal overflow"))?;
        self.remaining_rows -= rows;
        Ok(batch)
    }

    /// A terminal result cannot skip rows, omit batches or certify a prefix.
    pub fn finish(self, batch_count: u64) -> io::Result<()> {
        if self.next_batch != batch_count || self.remaining_rows != 0 {
            return Err(invalid("Parquet worker partition is incomplete"));
        }
        Ok(())
    }
}

/// Arrow's stream reader allocates from message length prefixes. Validate
/// their physical extents and refuse compressed/concatenated messages before
/// entering it. The Arrow library still owns metadata and array validation.
fn inspect_batch_extent(mut input: &[u8], remaining_rows: u64) -> io::Result<u64> {
    let mut schema_seen = false;
    let mut rows = None;
    loop {
        let (prefix, rest) = input
            .split_at_checked(8)
            .ok_or_else(|| invalid("truncated Arrow message prefix"))?;
        if prefix[..4] != [0xff; 4] {
            return Err(invalid("invalid Arrow continuation marker"));
        }
        let len = usize::try_from(i32::from_le_bytes(prefix[4..].try_into().unwrap()))
            .map_err(invalid)?;
        if len == 0 {
            if !rest.is_empty() {
                return Err(invalid("trailing data after the Parquet Arrow batch"));
            }
            return rows.ok_or_else(|| invalid("Parquet worker did not supply a record batch"));
        }
        let (metadata, rest) = rest
            .split_at_checked(len)
            .ok_or_else(|| invalid("Arrow metadata exceeds the available frame"))?;
        let message = arrow_ipc::root_as_message(metadata).map_err(invalid)?;
        let body_len = usize::try_from(message.bodyLength()).map_err(invalid)?;
        let (_, next) = rest
            .split_at_checked(body_len)
            .ok_or_else(|| invalid("Arrow body exceeds the available frame"))?;
        match message.header_type() {
            MessageHeader::Schema if !schema_seen && body_len == 0 => schema_seen = true,
            MessageHeader::DictionaryBatch if schema_seen && rows.is_none() => {
                let dictionary = message
                    .header_as_dictionary_batch()
                    .and_then(|dictionary| dictionary.data())
                    .ok_or_else(|| invalid("missing Arrow dictionary header"))?;
                inspect_record_extent(dictionary, body_len)?;
            }
            MessageHeader::RecordBatch if schema_seen && rows.is_none() => {
                let batch = message
                    .header_as_record_batch()
                    .ok_or_else(|| invalid("missing Arrow record batch header"))?;
                inspect_record_extent(batch, body_len)?;
                let count = u64::try_from(batch.length()).map_err(invalid)?;
                if count == 0 || count > remaining_rows {
                    return Err(invalid("Parquet record batch exceeds the planned rows"));
                }
                rows = Some(count);
            }
            _ => return Err(invalid("unexpected Arrow message in one Parquet batch")),
        }
        input = next;
    }
}

fn inspect_record_extent(batch: arrow_ipc::RecordBatch<'_>, body: usize) -> io::Result<()> {
    if batch.compression().is_some() {
        return Err(invalid("Parquet worker Arrow payload must be uncompressed"));
    }
    if let Some(buffers) = batch.buffers() {
        for buffer in buffers {
            if buffer.offset() < 0
                || buffer.length() < 0
                || buffer
                    .offset()
                    .checked_add(buffer.length())
                    .is_none_or(|end| end as u64 > body as u64)
            {
                return Err(invalid("Arrow buffer exceeds its admitted body"));
            }
        }
    }
    Ok(())
}

fn invalid(source: impl std::fmt::Display) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, source.to_string())
}

#[cfg(test)]
mod tests;
