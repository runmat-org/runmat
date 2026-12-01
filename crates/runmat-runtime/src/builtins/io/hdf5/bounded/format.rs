//! Low-level HDF5 structures read from one in-memory file snapshot.
//!
//! Every read checks its range against the snapshot before it copies or
//! allocates, so a corrupt length can only produce an error. References:
//! HDF5 File Format Specification Version 3.0 (superblock 0-3, object header
//! 1-2, B-tree 1, symbol table node, local heap, global heap collection, and
//! the dataspace, datatype, layout, link, link info, attribute and attribute
//! info messages).
use super::Error;

pub(super) const SIGNATURE: &[u8; 8] = b"\x89HDF\r\n\x1a\n";
const MAX_MESSAGES: usize = 4096;
const MAX_CHUNKS: usize = 64;
pub(super) const MAX_TREE_DEPTH: usize = 16;

pub(super) const MSG_DATASPACE: u16 = 0x0001;
pub(super) const MSG_LINK_INFO: u16 = 0x0002;
pub(super) const MSG_DATATYPE: u16 = 0x0003;
pub(super) const MSG_LINK: u16 = 0x0006;
pub(super) const MSG_EXTERNAL: u16 = 0x0007;
pub(super) const MSG_LAYOUT: u16 = 0x0008;
pub(super) const MSG_FILTERS: u16 = 0x000B;
pub(super) const MSG_ATTRIBUTE: u16 = 0x000C;
const MSG_CONTINUATION: u16 = 0x0010;
pub(super) const MSG_SYMBOL_TABLE: u16 = 0x0011;
pub(super) const MSG_ATTRIBUTE_INFO: u16 = 0x0015;
const MSG_REFERENCE_COUNT: u16 = 0x0016;

/// Bounded little-endian reader over one byte range of the snapshot.
#[derive(Clone)]
pub(super) struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
    pub(super) offsets: u8,
    pub(super) lengths: u8,
}

impl<'a> Cursor<'a> {
    pub(super) fn new(bytes: &'a [u8], pos: usize, offsets: u8, lengths: u8) -> Self {
        Self {
            bytes,
            pos,
            offsets,
            lengths,
        }
    }

    pub(super) fn pos(&self) -> usize {
        self.pos
    }

    pub(super) fn take(&mut self, count: usize) -> Result<&'a [u8], Error> {
        let end = self
            .pos
            .checked_add(count)
            .filter(|&end| end <= self.bytes.len())
            .ok_or(Error::Invalid("HDF5 structure extends past its container"))?;
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    pub(super) fn skip(&mut self, count: usize) -> Result<(), Error> {
        self.take(count).map(|_| ())
    }

    pub(super) fn u8(&mut self) -> Result<u8, Error> {
        Ok(self.take(1)?[0])
    }

    pub(super) fn u16(&mut self) -> Result<u16, Error> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    pub(super) fn u32(&mut self) -> Result<u32, Error> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    pub(super) fn uint(&mut self, width: u8) -> Result<u64, Error> {
        let b = self.take(usize::from(width))?;
        if width > 8 {
            return Err(Error::Unsupported("HDF5 integer field wider than 64 bits"));
        }
        Ok(b.iter()
            .rev()
            .fold(0u64, |value, &byte| (value << 8) | u64::from(byte)))
    }

    /// An address field; `None` is the undefined address (all bits set).
    pub(super) fn address(&mut self) -> Result<Option<u64>, Error> {
        let width = self.offsets;
        let value = self.uint(width)?;
        let undefined = if width == 8 {
            u64::MAX
        } else {
            (1u64 << (u32::from(width) * 8)) - 1
        };
        Ok((value != undefined).then_some(value))
    }

    pub(super) fn length(&mut self) -> Result<u64, Error> {
        let width = self.lengths;
        self.uint(width)
    }
}

pub(super) fn to_usize(value: u64) -> Result<usize, Error> {
    usize::try_from(value).map_err(|_| Error::Invalid("HDF5 extent exceeds this target"))
}

pub(super) struct Superblock {
    pub(super) offsets: u8,
    pub(super) lengths: u8,
    pub(super) base: u64,
    pub(super) root: u64,
}

pub(super) fn superblock(bytes: &[u8]) -> Result<Superblock, Error> {
    // The superblock may follow a user block of 0, 512, 1024, 2048... bytes.
    let mut at = 0usize;
    loop {
        if bytes.get(at..at + 8) == Some(SIGNATURE.as_slice()) {
            break;
        }
        at = if at == 0 { 512 } else { at * 2 };
        if at >= bytes.len() {
            return Err(Error::Invalid("the file is not an HDF5 file"));
        }
    }
    let mut c = Cursor::new(bytes, at + 8, 8, 8);
    let version = c.u8()?;
    match version {
        0 | 1 => {
            c.skip(4)?; // free-space, root symbol table, reserved, shared header versions
            let offsets = c.u8()?;
            let lengths = c.u8()?;
            check_widths(offsets, lengths)?;
            c.skip(1 + 2 + 2 + 4)?; // reserved, leaf K, internal K, consistency flags
            if version == 1 {
                c.skip(4)?; // indexed storage K and reserved
            }
            c.offsets = offsets;
            c.lengths = lengths;
            let base = c.address()?.unwrap_or(0);
            c.address()?; // free-space info
            c.address()?; // end of file
            c.address()?; // driver information
                          // Root group symbol table entry.
            c.address()?; // link name offset
            let root = c
                .address()?
                .ok_or(Error::Invalid("HDF5 root group has no object header"))?;
            Ok(Superblock {
                offsets,
                lengths,
                base,
                root,
            })
        }
        2 | 3 => {
            let offsets = c.u8()?;
            let lengths = c.u8()?;
            check_widths(offsets, lengths)?;
            c.skip(1)?; // consistency flags
            c.offsets = offsets;
            c.lengths = lengths;
            let base = c.address()?.unwrap_or(0);
            c.address()?; // superblock extension
            c.address()?; // end of file
            let root = c
                .address()?
                .ok_or(Error::Invalid("HDF5 root group has no object header"))?;
            Ok(Superblock {
                offsets,
                lengths,
                base,
                root,
            })
        }
        _ => Err(Error::Unsupported("unsupported HDF5 superblock version")),
    }
}

fn check_widths(offsets: u8, lengths: u8) -> Result<(), Error> {
    if [offsets, lengths]
        .iter()
        .all(|width| matches!(width, 2 | 4 | 8))
    {
        Ok(())
    } else {
        Err(Error::Unsupported(
            "unsupported HDF5 offset or length width",
        ))
    }
}

/// One header message: its type and the byte range of its body.
#[derive(Clone)]
pub(super) struct Message {
    pub(super) kind: u16,
    pub(super) flags: u8,
    pub(super) start: usize,
    pub(super) end: usize,
}

pub(super) struct ObjectHeader {
    pub(super) messages: Vec<Message>,
    pub(super) references: u32,
}

/// Parse an object header (version 1 or 2) and its continuation chunks.
pub(super) fn object_header(
    bytes: &[u8],
    address: usize,
    offsets: u8,
    lengths: u8,
    base: u64,
) -> Result<ObjectHeader, Error> {
    let mut messages = Vec::new();
    let mut references = 1u32;
    let mut pending: Vec<(usize, usize, bool)> = Vec::new();
    let mut visited = Vec::new();
    let v2 = bytes.get(address..address + 4) == Some(b"OHDR".as_slice());
    let mut v2_creation_order = false;
    let mut v1_remaining = 0usize;
    if v2 {
        let mut c = Cursor::new(bytes, address + 4, offsets, lengths);
        if c.u8()? != 2 {
            return Err(Error::Unsupported("unsupported HDF5 object header version"));
        }
        let flags = c.u8()?;
        if flags & 0x20 != 0 {
            c.skip(16)?;
        }
        if flags & 0x10 != 0 {
            c.skip(4)?;
        }
        v2_creation_order = flags & 0x04 != 0;
        let size = to_usize(c.uint(1u8 << (flags & 0x03))?)?;
        pending.push((c.pos(), size, false));
    } else {
        let mut c = Cursor::new(bytes, address, offsets, lengths);
        if c.u8()? != 1 {
            return Err(Error::Unsupported("unsupported HDF5 object header version"));
        }
        c.skip(1)?;
        v1_remaining = usize::from(c.u16()?);
        references = c.u32()?;
        let size = to_usize(u64::from(c.u32()?))?;
        // Version 1 headers align their first message to 8 bytes.
        pending.push((address + 16, size, false));
    }
    while let Some((start, size, continuation)) = pending.pop() {
        if visited.contains(&start) || visited.len() == MAX_CHUNKS {
            return Err(Error::Invalid("HDF5 object header continuation cycle"));
        }
        visited.push(start);
        let end = start
            .checked_add(size)
            .filter(|&end| end <= bytes.len())
            .ok_or(Error::Invalid("HDF5 object header extends past the file"))?;
        let chunk = &bytes[..end];
        let mut c = Cursor::new(chunk, start, offsets, lengths);
        let limit = if v2 {
            if continuation && c.take(4)? != b"OCHK" {
                return Err(Error::Invalid(
                    "HDF5 continuation chunk lacks its signature",
                ));
            }
            // A version 2 chunk ends with a 4-byte checksum; chunk 0's size
            // excludes it, a continuation length includes it.
            if continuation {
                end.checked_sub(4)
                    .ok_or(Error::Invalid("short HDF5 continuation chunk"))?
            } else {
                end
            }
        } else {
            end
        };
        loop {
            let header = if v2 {
                4 + if v2_creation_order { 2 } else { 0 }
            } else {
                8
            };
            if c.pos() + header > limit || (!v2 && v1_remaining == 0) {
                break;
            }
            let (kind, body, flags) = if v2 {
                let kind = u16::from(c.u8()?);
                let body = usize::from(c.u16()?);
                let flags = c.u8()?;
                if v2_creation_order {
                    c.skip(2)?;
                }
                (kind, body, flags)
            } else {
                let kind = c.u16()?;
                let body = usize::from(c.u16()?);
                let flags = c.u8()?;
                c.skip(3)?;
                v1_remaining -= 1;
                (kind, body, flags)
            };
            let body_start = c.pos();
            if body_start + body > limit {
                return Err(Error::Invalid("HDF5 header message exceeds its chunk"));
            }
            c.skip(body)?;
            if messages.len() == MAX_MESSAGES {
                return Err(Error::Unsupported(
                    "HDF5 object header has too many messages",
                ));
            }
            match kind {
                MSG_CONTINUATION => {
                    let mut m =
                        Cursor::new(&bytes[..body_start + body], body_start, offsets, lengths);
                    let at = m
                        .address()?
                        .ok_or(Error::Invalid("HDF5 continuation has no address"))?;
                    let length = to_usize(m.length()?)?;
                    let at = to_usize(
                        base.checked_add(at)
                            .ok_or(Error::Invalid("HDF5 continuation address overflows"))?,
                    )?;
                    pending.push((at, length, true));
                }
                MSG_REFERENCE_COUNT => {
                    let mut m =
                        Cursor::new(&bytes[..body_start + body], body_start, offsets, lengths);
                    m.skip(1)?;
                    references = m.u32()?;
                }
                _ => messages.push(Message {
                    kind,
                    flags,
                    start: body_start,
                    end: body_start + body,
                }),
            }
        }
    }
    Ok(ObjectHeader {
        messages,
        references,
    })
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Space {
    Scalar,
    Null,
    Simple(Vec<u64>),
}

impl Space {
    pub(super) fn count(&self) -> Result<usize, Error> {
        match self {
            Space::Scalar => Ok(1),
            Space::Null => Ok(0),
            Space::Simple(dims) => dims.iter().try_fold(1usize, |total, &dim| {
                total
                    .checked_mul(to_usize(dim)?)
                    .ok_or(Error::Invalid("HDF5 dataspace extent overflows"))
            }),
        }
    }
}

pub(super) fn dataspace(c: &mut Cursor<'_>) -> Result<Space, Error> {
    let version = c.u8()?;
    let rank = usize::from(c.u8()?);
    let flags = c.u8()?;
    let kind = match version {
        1 => {
            c.skip(5)?;
            if rank == 0 {
                0
            } else {
                1
            }
        }
        2 => c.u8()?,
        _ => return Err(Error::Unsupported("unsupported HDF5 dataspace version")),
    };
    if rank > 32 {
        return Err(Error::Invalid("HDF5 dataspace rank exceeds 32"));
    }
    let dims = (0..rank)
        .map(|_| c.length())
        .collect::<Result<Vec<_>, _>>()?;
    if flags & 0x01 != 0 {
        for _ in 0..rank {
            c.length()?;
        }
    }
    match kind {
        0 => Ok(Space::Scalar),
        1 => Ok(Space::Simple(dims)),
        2 => Ok(Space::Null),
        _ => Err(Error::Invalid("invalid HDF5 dataspace type")),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Type {
    /// Fixed-width text: element size and whether NUL or space padding ends it.
    FixedText {
        size: usize,
        space_padded: bool,
    },
    VariableText,
    Float32,
    Float64,
    Other,
}

pub(super) fn datatype(c: &mut Cursor<'_>) -> Result<(Type, usize), Error> {
    let head = c.u8()?;
    let class = head & 0x0f;
    let bits = c.take(3)?;
    let size = to_usize(u64::from(c.u32()?))?;
    let kind = match class {
        3 => Type::FixedText {
            size,
            space_padded: bits[0] & 0x0f == 2,
        },
        9 if bits[0] & 0x0f == 1 => Type::VariableText,
        9 => {
            return Err(Error::Unsupported(
                "variable-length HDF5 sequences are unsupported",
            ))
        }
        1 => {
            // Bit 0 is byte order (0 = little-endian); bit 6 is VAX order.
            if bits[0] & 0x41 != 0 {
                return Err(Error::Unsupported(
                    "HDF5 floating-point data must be little-endian",
                ));
            }
            match size {
                4 => Type::Float32,
                8 => Type::Float64,
                _ => {
                    return Err(Error::Unsupported(
                        "HDF5 floating-point width must be 4 or 8 bytes",
                    ))
                }
            }
        }
        _ => Type::Other,
    };
    Ok((kind, size))
}

/// Read the NUL-terminated name at `offset` of a local heap data segment.
pub(super) fn heap_name(segment: &[u8], offset: usize) -> Result<String, Error> {
    let tail = segment
        .get(offset..)
        .ok_or(Error::Invalid("HDF5 link name offset exceeds its heap"))?;
    let len = tail
        .iter()
        .position(|&b| b == 0)
        .ok_or(Error::Invalid("HDF5 link name is unterminated"))?;
    String::from_utf8(tail[..len].to_vec())
        .map_err(|_| Error::Invalid("HDF5 link name is not UTF-8"))
}
