//! Immutable TensorBundle v1 index and one-shard tensor lookup. Selecting a
//! key from SavedModel resource metadata is a separate admission step.
mod table;
#[cfg(test)]
pub(super) mod tests;

use super::super::protobuf::{ReadError, Wire, WireValue};
use super::constants::Constant;
use super::proto::{set, shape, Float};
use ReadError::{Invalid, Unsupported};

type Result<T> = std::result::Result<T, ReadError>;
pub(super) const MAX_INDEX: usize = 8 * 1024 * 1024;
pub(super) const MAX_SHARD: usize = 64 * 1024 * 1024;
pub(super) const NUMERIC_SHARD: &str = "variables/variables.data-00000-of-00001";
pub(super) const INDEX: &str = "variables/variables.index";

pub(super) struct Index<'a>(table::Entries<'a>);

impl<'a> Index<'a> {
    pub(super) fn decode(index: &'a [u8]) -> Result<Self> {
        if index.len() > MAX_INDEX {
            return Err(Invalid("TensorBundle index exceeds its byte limit"));
        }
        let records = table::entries(index)?;
        let header = *records
            .get(&b""[..])
            .ok_or(Invalid("TensorBundle header key is missing"))?;
        header_v1(header)?;
        Ok(Self(records))
    }

    pub(super) fn numeric(
        &self,
        shard: &[u8],
        key: &str,
        expected_dtype: Float,
        expected_shape: &[usize],
        budget: &mut usize,
    ) -> Result<Constant> {
        let (entry, span) = self.entry_span(key, expected_dtype, expected_shape, shard.len())?;
        let data = &shard[span];
        if table::masked_crc32c(data) != entry.checksum {
            return Err(Invalid("TensorBundle tensor checksum disagrees"));
        }
        Constant::from_raw(expected_dtype, expected_shape.to_vec(), data, budget)
    }

    pub(super) fn span(
        &self,
        key: &str,
        dtype: Float,
        shape: &[usize],
        shard_len: usize,
    ) -> Result<std::ops::Range<usize>> {
        self.entry_span(key, dtype, shape, shard_len)
            .map(|(_, span)| span)
    }

    fn entry_span(
        &self,
        key: &str,
        dtype: Float,
        shape: &[usize],
        shard_len: usize,
    ) -> Result<(Entry, std::ops::Range<usize>)> {
        if shard_len > MAX_SHARD || key.is_empty() {
            return Err(Invalid("invalid TensorBundle shard or tensor key"));
        }
        let bytes = self
            .0
            .get(key.as_bytes())
            .ok_or(Invalid("TensorBundle is missing a required key"))?;
        let entry = Entry::decode(bytes, dtype, shape)?;
        let end = entry
            .offset
            .checked_add(entry.size)
            .filter(|&end| end <= shard_len)
            .ok_or(Invalid("TensorBundle tensor exceeds its shard"))?;
        let span = entry.offset..end;
        Ok((entry, span))
    }
}

fn header_v1(bytes: &[u8]) -> Result<()> {
    let (mut shards, mut endian, mut version) = (None, None, None);
    let mut wire = Wire::new(bytes);
    while let Some((tag, value)) = wire.next()? {
        match tag {
            1 => set(&mut shards, value.varint()?)?,
            2 => set(&mut endian, value.varint()?)?,
            3 => set(&mut version, value.bytes()?)?,
            _ => return Err(Unsupported("unknown TensorBundle header field")),
        }
    }
    if shards != Some(1) || endian.unwrap_or(0) != 0 {
        return Err(Unsupported(
            "TensorBundle requires one little-endian data shard",
        ));
    }
    let mut wire = Wire::new(version.ok_or(Invalid("TensorBundle version is missing"))?);
    let (mut producer, mut consumer) = (None, None);
    while let Some((tag, value)) = wire.next()? {
        match tag {
            1 => set(&mut producer, value.varint()?)?,
            2 => set(&mut consumer, value.varint()?)?,
            _ => return Err(Unsupported("unknown TensorBundle version constraints")),
        }
    }
    if producer != Some(1) || consumer.unwrap_or(0) > 1 {
        return Err(Unsupported("expected TensorBundle producer version 1"));
    }
    Ok(())
}

struct Entry {
    offset: usize,
    size: usize,
    checksum: u32,
}

impl Entry {
    fn decode(bytes: &[u8], expected_dtype: Float, expected_shape: &[usize]) -> Result<Self> {
        let (mut dtype, mut dims, mut shard, mut offset, mut size, mut checksum) =
            (None, None, None, None, None, None);
        let mut wire = Wire::new(bytes);
        while let Some((tag, value)) = wire.next()? {
            match tag {
                1 => set(&mut dtype, Float::decode(value)?)?,
                2 => set(&mut dims, shape(value.bytes()?)?)?,
                3 => set(&mut shard, value.varint()?)?,
                4 => set(&mut offset, extent(value)?)?,
                5 => set(&mut size, extent(value)?)?,
                6 => {
                    let WireValue::Fixed32(word) = value else {
                        return Err(Invalid("TensorBundle checksum must be fixed32"));
                    };
                    set(&mut checksum, u32::from_le_bytes(word))?;
                }
                7 => {
                    return Err(Unsupported(
                        "partitioned TensorBundle tensors are unsupported",
                    ))
                }
                _ => return Err(Unsupported("unknown TensorBundle entry field")),
            }
        }
        if shard.unwrap_or(0) != 0 {
            return Err(Invalid("TensorBundle tensor refers to a missing shard"));
        }
        if dtype != Some(expected_dtype)
            || !dims.is_some_and(|dims| {
                dims.len() == expected_shape.len()
                    && dims
                        .into_iter()
                        .zip(expected_shape)
                        .all(|(actual, &expected)| actual == Some(expected))
            })
        {
            return Err(Invalid(
                "TensorBundle tensor class or shape disagrees with its resource",
            ));
        }
        let expected_size = expected_shape
            .iter()
            .try_fold(expected_dtype.width(), |bytes, dim| bytes.checked_mul(*dim))
            .filter(|size| *size != 0)
            .ok_or(Invalid("TensorBundle tensor size overflows or is empty"))?;
        if size != Some(expected_size) {
            return Err(Invalid(
                "TensorBundle tensor byte size disagrees with its shape",
            ));
        }
        Ok(Self {
            offset: offset.unwrap_or(0),
            size: expected_size,
            checksum: checksum.unwrap_or(0),
        })
    }
}

fn extent(value: WireValue<'_>) -> Result<usize> {
    let number =
        usize::try_from(value.varint()?).map_err(|_| Invalid("TensorBundle extent overflows"))?;
    if number > MAX_SHARD {
        return Err(Invalid("TensorBundle extent exceeds shard limit"));
    }
    Ok(number)
}
