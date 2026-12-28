//! Results too large to travel inside the terminal envelope.
//!
//! The output values are encoded as one compressed stream and cut into pieces, each a result
//! object of its own. Every output of the response then refers to the first piece. The receiver
//! joins the pieces and gets back the response that the program returned.
use std::io::{Read, Write};

use flate2::{read::DeflateDecoder, write::DeflateEncoder, Compression};
use runmat_execution::value::{
    read_stored_values, write_stored_values, ValueLimits, ValuePayload, ValueRef, ValueRefKind,
};
use runmat_execution::Digest;

use super::{
    ProgramExecutionObject, ProgramExecutionResponse, MAX_PROGRAM_EXECUTION_RESULT_OBJECTS,
};
use crate::{ArtifactAccess, ArtifactError, ArtifactResult};

/// The largest encoded length of one piece, including its header.
pub const LARGE_RESULT_PIECE_BYTES: usize = 8 * 1024 * 1024;
pub const LARGE_RESULT_PIECE_MEDIA_TYPE: &str = "application/vnd.runmat.result-piece";
pub const LARGE_RESULT_PIECE_SCHEMA: &str = "runmat-result-piece-v1";
/// Every sentence about a result that a run cannot store begins with these words.
pub const RESULT_TOO_LARGE: &str = "The run had to store ";

/// A piece begins with its position (u32) and the bytes of all output values (u64), both little
/// endian. The position also keeps pieces of equal content apart.
const HEADER_BYTES: usize = 12;
/// Deflate turns one byte into at most this many.
const MAXIMUM_EXPANSION: u64 = 1032;

/// What the run may use for its result.
#[derive(Clone, Copy, Debug)]
pub struct LargeResultBudget {
    /// The encoded values that one message or stored envelope can carry.
    pub envelope_bytes: u64,
    pub memory_bytes: u64,
    pub scratch_bytes: u64,
}

pub fn is_large_result_piece(reference: &ValueRef) -> bool {
    reference.media_type == LARGE_RESULT_PIECE_MEDIA_TYPE
        && reference.value_schema == LARGE_RESULT_PIECE_SCHEMA
}

impl ProgramExecutionResponse {
    /// The outputs of this response are stored as the pieces of one large result.
    pub fn is_large_result(&self) -> bool {
        matches!(
            self,
            Self::ExternalizedSuccess { result_objects, .. }
                if result_objects.first().is_some_and(is_large_result_piece)
        )
    }

    /// Move outputs that exceed the inline limits into pieces and hand each piece to `store`.
    /// Any other response comes back unchanged. A result that exceeds the budget becomes a
    /// failure that names its size and the limit.
    pub fn store_large_result(
        self,
        authorization_scope: &str,
        budget: LargeResultBudget,
        store: &mut dyn FnMut(ProgramExecutionObject) -> ArtifactResult<()>,
    ) -> ArtifactResult<Self> {
        let Self::Success { mut outputs } = self else {
            return Ok(self);
        };
        // Every result that fits keeps the form that earlier versions read.
        if ValuePayload::validate_all(&outputs, ValueLimits::default()).is_ok()
            && encoded_bytes(&outputs)? <= budget.envelope_bytes
        {
            return Ok(Self::Success { outputs });
        }
        let value_bytes =
            ValuePayload::inline_bytes(&outputs).map_err(crate::error::contract_error)?;
        if value_bytes > budget.memory_bytes {
            return Ok(too_large(value_bytes, budget.memory_bytes, "memory"));
        }
        let mut pieces = PieceWriter {
            access: access(authorization_scope),
            value_bytes,
            scratch_bytes: budget.scratch_bytes,
            stored_bytes: 0,
            exceeded: false,
            piece: Vec::new(),
            references: Vec::new(),
            store,
        };
        pieces.begin();
        let mut encoder = std::io::BufWriter::with_capacity(
            64 * 1024,
            DeflateEncoder::new(&mut pieces, Compression::fast()),
        );
        let encoded = write_stored_values(&mut outputs, &mut encoder)
            .and_then(|()| encoder.flush())
            .and_then(|()| encoder.get_mut().try_finish());
        drop(encoder);
        let encoded = encoded.and_then(|()| pieces.finish_piece());
        if pieces.exceeded {
            // Compressing can add a little. The person knows the size of the values.
            let bytes = if value_bytes > budget.scratch_bytes {
                value_bytes
            } else {
                pieces.stored_bytes
            };
            return Ok(too_large(bytes, budget.scratch_bytes, "disk space"));
        }
        encoded?;
        let result_objects = pieces.references;
        let first = result_objects
            .first()
            .cloned()
            .ok_or_else(|| ArtifactError::Invalid("large result has no pieces".into()))?;
        Ok(Self::ExternalizedSuccess {
            outputs: vec![ValuePayload::Object(Box::new(first)); outputs.len()],
            result_objects,
        })
    }

    /// Join the pieces of a large result, given in the order of the response's inventory.
    pub fn restore_large_result(self, pieces: Vec<ProgramExecutionObject>) -> ArtifactResult<Self> {
        let Self::ExternalizedSuccess {
            outputs,
            result_objects,
        } = self
        else {
            return Err(malformed("the response has no stored pieces"));
        };
        if pieces.len() != result_objects.len() {
            return Err(malformed("the number of pieces differs from the inventory"));
        }
        let mut value_bytes = None;
        for (index, (piece, reference)) in pieces.iter().zip(&result_objects).enumerate() {
            piece.validate()?;
            let (position, bytes) = piece_header(piece)?;
            if &piece.reference != reference
                || usize::try_from(position).ok() != Some(index)
                || *value_bytes.get_or_insert(bytes) != bytes
            {
                return Err(malformed("a piece is out of place"));
            }
        }
        let value_bytes = value_bytes.ok_or_else(|| malformed("there are no pieces"))?;
        let stored_bytes = pieces.iter().map(|piece| piece.bytes.len() as u64);
        let maximum_bytes = stored_bytes.sum::<u64>().saturating_mul(MAXIMUM_EXPANSION);
        let mut decoder = DeflateDecoder::new(PieceReader {
            pieces: pieces.into_iter(),
            current: Vec::new(),
            offset: 0,
        });
        let values = read_stored_values(&mut decoder, maximum_bytes)?;
        if values.len() != outputs.len()
            || ValuePayload::inline_bytes(&values).map_err(crate::error::contract_error)?
                != value_bytes
        {
            return Err(malformed("the joined values differ from their record"));
        }
        Ok(Self::Success { outputs: values })
    }
}

/// The bytes of all output values, which every piece of a large result records.
pub fn large_result_value_bytes(piece: &ProgramExecutionObject) -> ArtifactResult<u64> {
    piece_header(piece).map(|(_, value_bytes)| value_bytes)
}

fn piece_header(piece: &ProgramExecutionObject) -> ArtifactResult<(u32, u64)> {
    let header = piece
        .bytes
        .get(..HEADER_BYTES)
        .filter(|_| is_large_result_piece(&piece.reference))
        .ok_or_else(|| malformed("an object is not a piece of a result"))?;
    let (position, value_bytes) = header.split_at(4);
    Ok((
        u32::from_le_bytes(position.try_into().expect("header holds four bytes")),
        u64::from_le_bytes(value_bytes.try_into().expect("header holds eight bytes")),
    ))
}

fn encoded_bytes(outputs: &[ValuePayload]) -> ArtifactResult<u64> {
    struct Counter(u64);
    impl Write for Counter {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0 += bytes.len() as u64;
            Ok(bytes.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut counter = Counter(0);
    serde_json::to_writer(&mut counter, outputs)
        .map_err(|error| ArtifactError::Encoding(error.to_string()))?;
    Ok(counter.0)
}

fn too_large(bytes: u64, limit: u64, resource: &str) -> ProgramExecutionResponse {
    let (bytes, limit) = distinct_megabytes(bytes, limit);
    ProgramExecutionResponse::Failure {
        message: format!(
            "{RESULT_TOO_LARGE}a result of {bytes} MB, which is more than the {limit} MB of {resource} it was given, so it was ended. Return less data.",
        ),
    }
}

/// Two sizes in MB (a million bytes), with as many decimals as it takes to tell them apart.
pub fn distinct_megabytes(first: u64, second: u64) -> (String, String) {
    let text = |bytes: u64, decimals: usize| format!("{:.decimals$}", bytes as f64 / 1e6);
    (1..=6)
        .map(|decimals| (text(first, decimals), text(second, decimals)))
        .find(|(first, second)| first != second)
        .unwrap_or_else(|| (text(first, 1), text(second, 1)))
}

fn malformed(reason: &str) -> ArtifactError {
    ArtifactError::Invalid(format!("large result is malformed: {reason}"))
}

fn access(authorization_scope: &str) -> ArtifactAccess {
    ArtifactAccess {
        authorization_scope: authorization_scope.into(),
        encryption_context: Digest::sha256(
            [b"runmat-large-result\0", authorization_scope.as_bytes()].concat(),
        ),
    }
}

struct PieceWriter<'a> {
    access: ArtifactAccess,
    value_bytes: u64,
    scratch_bytes: u64,
    stored_bytes: u64,
    exceeded: bool,
    piece: Vec<u8>,
    references: Vec<ValueRef>,
    store: &'a mut dyn FnMut(ProgramExecutionObject) -> ArtifactResult<()>,
}

impl PieceWriter<'_> {
    fn begin(&mut self) {
        self.piece.clear();
        self.piece
            .extend_from_slice(&(self.references.len() as u32).to_le_bytes());
        self.piece
            .extend_from_slice(&self.value_bytes.to_le_bytes());
    }

    fn finish_piece(&mut self) -> std::io::Result<()> {
        if self.piece.len() == HEADER_BYTES {
            return Ok(());
        }
        // The encoder writes once more when it is dropped. That isn't another piece.
        if self.exceeded {
            return Err(std::io::Error::other("the result exceeds its storage"));
        }
        self.stored_bytes += self.piece.len() as u64;
        self.exceeded = self.stored_bytes > self.scratch_bytes;
        if self.exceeded || self.references.len() == MAX_PROGRAM_EXECUTION_RESULT_OBJECTS {
            return Err(std::io::Error::other("the result exceeds its storage"));
        }
        let bytes = self.piece.clone();
        let logical_digest = Digest::sha256(&bytes);
        let reference = ValueRef {
            schema_version: runmat_execution::schema::VALUE_PAYLOAD_SCHEMA_VERSION,
            id: self.access.value_id(logical_digest),
            logical_digest,
            encoded_length: bytes.len() as u64,
            media_type: LARGE_RESULT_PIECE_MEDIA_TYPE.into(),
            value_schema: LARGE_RESULT_PIECE_SCHEMA.into(),
            encryption_context: self.access.encryption_context,
            kind: ValueRefKind::ResultObject,
            authorization_scope: self.access.authorization_scope.clone(),
            resident_fence: None,
        };
        (self.store)(ProgramExecutionObject {
            reference: reference.clone(),
            bytes,
        })
        .map_err(std::io::Error::other)?;
        self.references.push(reference);
        self.begin();
        Ok(())
    }
}

impl Write for PieceWriter<'_> {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        if self.piece.len() == LARGE_RESULT_PIECE_BYTES {
            self.finish_piece()?;
        }
        let taken = bytes.len().min(LARGE_RESULT_PIECE_BYTES - self.piece.len());
        self.piece.extend_from_slice(&bytes[..taken]);
        Ok(taken)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Reads the content of the pieces in order and frees each one behind it.
struct PieceReader {
    pieces: std::vec::IntoIter<ProgramExecutionObject>,
    current: Vec<u8>,
    offset: usize,
}

impl Read for PieceReader {
    fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
        while self.offset >= self.current.len() {
            let Some(piece) = self.pieces.next() else {
                return Ok(0);
            };
            self.current = piece.bytes;
            self.offset = HEADER_BYTES;
        }
        let taken = buffer.len().min(self.current.len() - self.offset);
        buffer[..taken].copy_from_slice(&self.current[self.offset..self.offset + taken]);
        self.offset += taken;
        Ok(taken)
    }
}

#[cfg(test)]
#[path = "large_result/tests.rs"]
mod tests;
