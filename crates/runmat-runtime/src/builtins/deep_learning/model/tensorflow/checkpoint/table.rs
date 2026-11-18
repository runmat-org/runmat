//! TensorBundle v1's bounded, uncompressed TensorFlow table index.
use std::{cmp::Ordering, collections::BTreeMap, ops::Range};

use super::{ReadError, Result, Wire};
use ReadError::{Invalid, Unsupported};

const MAGIC: u64 = 0xdb47_7524_8b80_fb57;
const FOOTER_BYTES: usize = 48;
const TRAILER_BYTES: usize = 5;
const MAX_BLOCKS: usize = 2048;
const MAX_RECORDS: usize = 8192;
const MAX_KEY_BYTES: usize = 1024;

pub(super) type Entries<'a> = BTreeMap<Box<[u8]>, &'a [u8]>;

const CRC32C: [u32; 256] = {
    let mut table = [0; 256];
    let mut index = 0;
    while index < 256 {
        let mut value = index as u32;
        let mut bit = 0;
        while bit < 8 {
            value = (value >> 1) ^ if value & 1 != 0 { 0x82f6_3b78 } else { 0 };
            bit += 1;
        }
        table[index] = value;
        index += 1;
    }
    table
};

pub(super) fn masked_crc32c(bytes: &[u8]) -> u32 {
    let checksum = !bytes.iter().fold(!0u32, |state, &byte| {
        CRC32C[(state as u8 ^ byte) as usize] ^ (state >> 8)
    });
    checksum.rotate_right(15).wrapping_add(0xa282_ead8)
}

fn read_u32(bytes: &[u8]) -> u32 {
    u32::from_le_bytes(bytes.try_into().expect("already bounded fixed32"))
}

#[derive(Clone, Copy)]
struct Handle {
    offset: usize,
    size: usize,
}

impl Handle {
    fn parse(wire: &mut Wire<'_>) -> Result<Self> {
        let offset = usize::try_from(wire.varint()?)
            .map_err(|_| Invalid("TensorBundle table offset overflows"))?;
        let size = usize::try_from(wire.varint()?)
            .map_err(|_| Invalid("TensorBundle table block size overflows"))?;
        Ok(Self { offset, size })
    }

    fn range(self, limit: usize) -> Result<Range<usize>> {
        let end = self
            .offset
            .checked_add(self.size)
            .and_then(|end| end.checked_add(TRAILER_BYTES))
            .filter(|end| *end <= limit)
            .ok_or(Invalid("TensorBundle block span exceeds index file"))?;
        Ok(self.offset..end)
    }

    fn block(self, table: &[u8]) -> Result<&[u8]> {
        let bytes = &table[self.range(table.len())?];
        let kind = bytes[self.size];
        if kind != 0 {
            return Err(Unsupported(
                "compressed TensorBundle indexes are unsupported",
            ));
        }
        let (payload, checksum) = bytes.split_at(self.size + 1);
        if read_u32(checksum) != masked_crc32c(payload) {
            return Err(Invalid("TensorBundle table block checksum disagrees"));
        }
        Ok(&bytes[..self.size])
    }
}

/// Check the table before exposing any named BundleEntryProto. The writer
/// stores contiguous data blocks plus empty metaindex, index and footer.
pub(super) fn entries(index: &[u8]) -> Result<Entries<'_>> {
    let position = index
        .len()
        .checked_sub(FOOTER_BYTES)
        .ok_or(Invalid("truncated TensorBundle table footer"))?;
    let (table, footer) = index.split_at(position);
    let (footer, magic) = footer.split_at(FOOTER_BYTES - 8);
    if u64::from_le_bytes(magic.try_into().expect("footer magic")) != MAGIC {
        return Err(Invalid("not a TensorBundle table"));
    }
    let mut footer = Wire::new(footer);
    let meta = Handle::parse(&mut footer)?;
    let index = Handle::parse(&mut footer)?;
    if footer
        .take(footer.remaining())?
        .iter()
        .any(|&byte| byte != 0)
    {
        return Err(Invalid("nonzero TensorBundle footer padding"));
    }
    if meta.range(table.len())?.end != index.offset || index.range(table.len())?.end != table.len()
    {
        return Err(Invalid("misplaced TensorBundle index or metaindex"));
    }
    block_entries(meta.block(table)?, MAX_RECORDS, |_, _| {
        Err(Unsupported(
            "TensorBundle index auxiliary blocks are unsupported",
        ))
    })?;

    let mut output = Entries::new();
    let mut previous_separator: Option<Box<[u8]>> = None;
    let mut next_block = 0;
    block_entries(index.block(table)?, MAX_BLOCKS, |separator, handle| {
        let mut handle = Wire::new(handle);
        let data = Handle::parse(&mut handle)?;
        if !handle.is_empty() || data.offset != next_block {
            return Err(Invalid(
                "invalid, repeated or out-of-order TensorBundle data block",
            ));
        }
        next_block = data.range(meta.offset)?.end;
        let mut count = 0;
        block_entries(data.block(table)?, MAX_RECORDS, |key, value| {
            if output.len() == MAX_RECORDS {
                return Err(Invalid("TensorBundle record limit exceeded"));
            }
            if key > separator
                || previous_separator
                    .as_deref()
                    .is_some_and(|previous| key <= previous)
            {
                return Err(Invalid(
                    "TensorBundle block entries disagree with index boundaries",
                ));
            }
            if output.insert(key.into(), value).is_some() {
                return Err(Invalid("TensorBundle has duplicate keys"));
            }
            count += 1;
            Ok(())
        })?;
        if count == 0 {
            return Err(Invalid("empty TensorBundle data block"));
        }
        previous_separator = Some(separator.into());
        Ok(())
    })?;
    if next_block != meta.offset || output.is_empty() {
        return Err(Invalid("TensorBundle index does not cover its data blocks"));
    }
    Ok(output)
}

fn block_entries<'a>(
    block: &'a [u8],
    limit: usize,
    mut visit: impl FnMut(&[u8], &'a [u8]) -> Result<()>,
) -> Result<()> {
    let (size, count_bytes) = block
        .split_at_checked(block.len().saturating_sub(4))
        .filter(|(_, tail)| tail.len() == 4)
        .ok_or(Invalid("truncated TensorBundle restart count"))?;
    let restart_count = read_u32(count_bytes) as usize;
    let body_len = restart_count
        .checked_mul(4)
        .and_then(|n| size.len().checked_sub(n))
        .filter(|_| restart_count > 0)
        .ok_or(Invalid("invalid TensorBundle restart array"))?;
    let (body, restart_bytes) = size.split_at(body_len);
    let mut restarts = restart_bytes
        .chunks_exact(4)
        .map(|word| read_u32(word) as usize)
        .peekable();
    if restarts.peek().copied() != Some(0) {
        return Err(Invalid("TensorBundle first block restart must be zero"));
    }
    if body.is_empty() {
        return if restart_count == 1 {
            Ok(())
        } else {
            Err(Invalid("empty TensorBundle block has extra restart points"))
        };
    }
    let mut wire = Wire::new(body);
    let mut key = Vec::with_capacity(MAX_KEY_BYTES);
    let mut previous = Vec::with_capacity(MAX_KEY_BYTES);
    let mut count = 0;
    while !wire.is_empty() {
        let offset = body_len - wire.remaining();
        if restarts.peek().is_some_and(|&next| next < offset) {
            return Err(Invalid("TensorBundle restart does not point to an entry"));
        }
        let restart = restarts.next_if_eq(&offset).is_some();
        let shared = usize::try_from(wire.varint()?)
            .map_err(|_| Invalid("TensorBundle prefix size overflows"))?;
        let suffix = usize::try_from(wire.varint()?)
            .map_err(|_| Invalid("TensorBundle key size overflows"))?;
        let value = usize::try_from(wire.varint()?)
            .map_err(|_| Invalid("TensorBundle value size overflows"))?;
        if count == limit
            || shared > previous.len()
            || restart && shared != 0
            || shared.checked_add(suffix).is_none_or(|n| n > MAX_KEY_BYTES)
        {
            return Err(Invalid("invalid TensorBundle entry counts or key prefix"));
        }
        key.clear();
        key.extend_from_slice(&previous[..shared]);
        key.extend_from_slice(wire.take(suffix)?);
        if count != 0 && previous.cmp(&key) != Ordering::Less {
            return Err(Invalid(
                "TensorBundle table keys are not strictly ascending",
            ));
        }
        visit(&key, wire.take(value)?)?;
        std::mem::swap(&mut key, &mut previous);
        count += 1;
    }
    if restarts.next().is_some() {
        return Err(Invalid("TensorBundle restarts exceed block entries"));
    }
    Ok(())
}
