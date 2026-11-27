//! Bounded HDF5 archive reader for model importers, on every target.
//!
//! The importer reads the file once through the captured filesystem provider
//! (its size is capped by the caller) and parses that snapshot here. Nothing
//! calls the HDF5 C library, so variable-length string attributes are read
//! with their declared length checked against the global heap object and the
//! caller's limit before any allocation. Admission keeps the archive rules of
//! the earlier native reader: hard links only, one owner per member, local
//! unfiltered contiguous or compact IEEE single/double datasets.
mod format;

use format::{Cursor, Message, ObjectHeader, Space, Type};
use std::fmt;

const MAX_GROUP_LINKS: usize = 1024;
const MAX_ATTRIBUTES: usize = 32;
const MAX_TEXT_BYTES: usize = 64 * 1024;
const NAME_BYTES: usize = 256;
const MAX_HEAP_OBJECTS: usize = 1 << 20;

#[derive(Debug)]
pub(in crate::builtins) enum Error {
    Unsupported(&'static str),
    Invalid(&'static str),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Unsupported(text) | Error::Invalid(text) => f.write_str(text),
        }
    }
}

impl std::error::Error for Error {}

pub(in crate::builtins) struct Archive {
    bytes: Vec<u8>,
    offsets: u8,
    lengths: u8,
    base: u64,
    root: usize,
}

impl Archive {
    /// Parse the superblock of a complete file snapshot.
    pub(in crate::builtins) fn from_bytes(bytes: Vec<u8>) -> Result<Self, Error> {
        let block = format::superblock(&bytes)?;
        let root = Self::absolute_in(&bytes, block.base, block.root)?;
        Ok(Self {
            offsets: block.offsets,
            lengths: block.lengths,
            base: block.base,
            root,
            bytes,
        })
    }

    fn absolute_in(bytes: &[u8], base: u64, address: u64) -> Result<usize, Error> {
        let at = base
            .checked_add(address)
            .ok_or(Error::Invalid("HDF5 address overflows"))?;
        let at = format::to_usize(at)?;
        if at >= bytes.len() {
            return Err(Error::Invalid("HDF5 address lies outside the file"));
        }
        Ok(at)
    }

    fn absolute(&self, address: u64) -> Result<usize, Error> {
        Self::absolute_in(&self.bytes, self.base, address)
    }

    fn cursor(&self, start: usize, end: usize) -> Cursor<'_> {
        Cursor::new(&self.bytes[..end], start, self.offsets, self.lengths)
    }

    fn header(&self, at: usize) -> Result<ObjectHeader, Error> {
        format::object_header(&self.bytes, at, self.offsets, self.lengths, self.base)
    }

    pub(in crate::builtins) fn root(&self) -> Result<Group<'_>, Error> {
        Ok(Group {
            archive: self,
            header: self.header(self.root)?,
        })
    }

    /// Read one variable-length text element (a global heap reference).
    fn heap_text(&self, c: &mut Cursor<'_>, limit: usize) -> Result<Vec<u8>, Error> {
        let length = format::to_usize(u64::from(c.u32()?))?;
        let collection = c
            .address()?
            .ok_or(Error::Invalid("HDF5 variable-length text has no heap"))?;
        let index = c.u32()?;
        if length > limit {
            return Err(Error::Invalid("HDF5 text exceeds its admitted byte extent"));
        }
        if length == 0 {
            return Ok(Vec::new());
        }
        let at = self.absolute(collection)?;
        let mut h = Cursor::new(&self.bytes, at, self.offsets, self.lengths);
        if h.take(4)? != b"GCOL" || h.u8()? != 1 {
            return Err(Error::Invalid("invalid HDF5 global heap collection"));
        }
        h.skip(3)?;
        let size = format::to_usize(h.length()?)?;
        let end = at
            .checked_add(size)
            .filter(|&end| end <= self.bytes.len())
            .ok_or(Error::Invalid("HDF5 global heap extends past the file"))?;
        let mut h = Cursor::new(&self.bytes[..end], h.pos(), self.offsets, self.lengths);
        let object_header = 8 + usize::from(self.lengths);
        for _ in 0..MAX_HEAP_OBJECTS {
            if h.pos() + object_header > end {
                break;
            }
            let id = h.u16()?;
            h.skip(6)?; // reference count and reserved
            let object = format::to_usize(h.length()?)?;
            if id == 0 {
                break; // free space runs to the end of the collection
            }
            if u32::from(id) == index {
                if object != length {
                    return Err(Error::Invalid(
                        "HDF5 text length disagrees with its heap object",
                    ));
                }
                return Ok(h.take(length)?.to_vec());
            }
            let padded = object
                .checked_add(7)
                .map(|n| n & !7)
                .ok_or(Error::Invalid("HDF5 heap object size overflows"))?;
            h.skip(padded)?;
        }
        Err(Error::Invalid("missing HDF5 global heap object"))
    }
}

pub(in crate::builtins) struct Group<'a> {
    archive: &'a Archive,
    header: ObjectHeader,
}

struct Attribute {
    space: Space,
    kind: Type,
    data: (usize, usize),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LinkKind {
    Hard(u64),
    Other,
}

fn first<'h>(header: &'h ObjectHeader, kind: u16) -> Option<&'h Message> {
    header.messages.iter().find(|m| m.kind == kind)
}

impl<'a> Group<'a> {
    fn body(&self, message: &Message) -> Cursor<'a> {
        self.archive.cursor(message.start, message.end)
    }

    fn attributes(&self) -> Result<Vec<(String, Attribute)>, Error> {
        if let Some(info) = first(&self.header, format::MSG_ATTRIBUTE_INFO) {
            let mut c = self.body(info);
            c.skip(1)?;
            let flags = c.u8()?;
            if flags & 0x01 != 0 {
                c.skip(2)?;
            }
            if c.address()?.is_some() {
                return Err(Error::Unsupported(
                    "dense HDF5 attribute storage is unsupported",
                ));
            }
        }
        let mut out = Vec::new();
        for message in self
            .header
            .messages
            .iter()
            .filter(|m| m.kind == format::MSG_ATTRIBUTE)
        {
            if out.len() == MAX_ATTRIBUTES {
                return Err(Error::Unsupported(
                    "HDF5 group has too many archive attributes",
                ));
            }
            out.push(self.attribute(message)?);
        }
        Ok(out)
    }

    fn attribute(&self, message: &Message) -> Result<(String, Attribute), Error> {
        let mut c = self.body(message);
        let version = c.u8()?;
        let flags = c.u8()?;
        let name_size = usize::from(c.u16()?);
        let type_size = usize::from(c.u16()?);
        let space_size = usize::from(c.u16()?);
        if version >= 2 && flags & 0x03 != 0 {
            return Err(Error::Unsupported(
                "shared HDF5 attribute types are unsupported",
            ));
        }
        if version == 3 {
            c.skip(1)?; // name character set
        } else if version != 1 && version != 2 {
            return Err(Error::Unsupported(
                "unsupported HDF5 attribute message version",
            ));
        }
        let pad = |n: usize| if version == 1 { (n + 7) & !7 } else { n };
        let name = c.take(pad(name_size))?;
        let name = name[..name_size.min(name.len())]
            .split(|&b| b == 0)
            .next()
            .unwrap_or_default();
        let name = String::from_utf8(name.to_vec())
            .map_err(|_| Error::Invalid("HDF5 attribute name is not UTF-8"))?;
        let type_start = c.pos();
        let (kind, _) = format::datatype(&mut c)?;
        c = self
            .archive
            .cursor(type_start + pad(type_size), message.end);
        let space_start = c.pos();
        let space = format::dataspace(&mut c)?;
        let data_start = space_start + pad(space_size);
        if data_start > message.end {
            return Err(Error::Invalid("HDF5 attribute message is truncated"));
        }
        Ok((
            name,
            Attribute {
                space,
                kind,
                data: (data_start, message.end),
            },
        ))
    }

    fn named_attribute(&self, name: &str) -> Result<Attribute, Error> {
        self.attributes()?
            .into_iter()
            .find(|(candidate, _)| candidate == name)
            .map(|(_, attribute)| attribute)
            .ok_or(Error::Invalid("missing named HDF5 attribute"))
    }

    pub(in crate::builtins) fn attribute_names(&self) -> Result<Vec<String>, Error> {
        let names: Vec<String> = self
            .attributes()?
            .into_iter()
            .map(|(name, _)| name)
            .collect();
        if !names.iter().all(|name| name_is_local(name)) {
            return Err(Error::Unsupported(
                "HDF5 archive attribute names exceed limits",
            ));
        }
        Ok(names)
    }

    /// Text elements of an attribute, fixed-width or variable-length.
    fn texts(&self, attribute: &Attribute, limit: usize) -> Result<Vec<Vec<u8>>, Error> {
        let count = attribute.space.count()?;
        let (start, end) = attribute.data;
        let mut c = self.archive.cursor(start, end);
        let mut out = Vec::with_capacity(count.min(MAX_GROUP_LINKS));
        for _ in 0..count {
            let text = match attribute.kind {
                Type::FixedText { size, space_padded } => {
                    if size > limit {
                        return Err(Error::Invalid("HDF5 text exceeds its admitted byte extent"));
                    }
                    let raw = c.take(size)?;
                    let len = if space_padded {
                        raw.iter().rposition(|&b| b != b' ').map_or(0, |i| i + 1)
                    } else {
                        raw.iter().position(|&b| b == 0).unwrap_or(raw.len())
                    };
                    raw[..len].to_vec()
                }
                Type::VariableText => self.archive.heap_text(&mut c, limit)?,
                _ => {
                    return Err(Error::Unsupported(
                        "expected fixed-width or variable-length HDF5 text",
                    ))
                }
            };
            out.push(text);
        }
        Ok(out)
    }

    /// A scalar text attribute (fixed-width or variable-length, ASCII or UTF-8).
    pub(in crate::builtins) fn scalar_text(
        &self,
        name: &str,
        limit: usize,
    ) -> Result<Vec<u8>, Error> {
        let attribute = self.named_attribute(name)?;
        if attribute.space != Space::Scalar && attribute.space != Space::Simple(vec![1]) {
            return Err(Error::Invalid("expected a scalar HDF5 metadata attribute"));
        }
        let text = self
            .texts(&attribute, limit.min(MAX_TEXT_BYTES))?
            .pop()
            .ok_or(Error::Invalid("HDF5 scalar metadata is empty"))?;
        std::str::from_utf8(&text).map_err(|_| Error::Invalid("invalid UTF-8 in HDF5 text"))?;
        Ok(text)
    }

    /// A one-dimensional list of archive names.
    pub(in crate::builtins) fn names(
        &self,
        name: &str,
        limit: usize,
    ) -> Result<Vec<String>, Error> {
        let attribute = self.named_attribute(name)?;
        let count = match &attribute.space {
            Space::Simple(dims) if dims.len() == 1 => format::to_usize(dims[0])?,
            Space::Null => 0,
            _ => {
                return Err(Error::Invalid(
                    "expected a one-dimensional HDF5 name attribute",
                ))
            }
        };
        if count > limit {
            return Err(Error::Invalid("HDF5 name attribute has too many names"));
        }
        if count == 0 {
            // Legacy Keras writes an empty vector for a layer without parameters.
            return Ok(Vec::new());
        }
        self.texts(&attribute, NAME_BYTES)?
            .into_iter()
            .map(|bytes| {
                if bytes.is_empty() || !bytes.iter().all(u8::is_ascii_graphic) {
                    return Err(Error::Invalid("invalid HDF5 name attribute text"));
                }
                String::from_utf8(bytes)
                    .map_err(|_| Error::Invalid("invalid HDF5 name attribute text"))
            })
            .collect()
    }

    fn all_links(&self) -> Result<Vec<(String, LinkKind)>, Error> {
        let archive = self.archive;
        let mut out = Vec::new();
        if let Some(table) = first(&self.header, format::MSG_SYMBOL_TABLE) {
            let mut c = self.body(table);
            let tree = c
                .address()?
                .ok_or(Error::Invalid("HDF5 group has no B-tree"))?;
            let heap = c
                .address()?
                .ok_or(Error::Invalid("HDF5 group has no local heap"))?;
            let at = archive.absolute(heap)?;
            let mut h = Cursor::new(&archive.bytes, at, archive.offsets, archive.lengths);
            if h.take(4)? != b"HEAP" || h.u8()? != 0 {
                return Err(Error::Invalid("invalid HDF5 local heap"));
            }
            h.skip(3)?;
            let size = format::to_usize(h.length()?)?;
            h.length()?;
            let data = archive.absolute(
                h.address()?
                    .ok_or(Error::Invalid("HDF5 heap has no data"))?,
            )?;
            let segment = archive
                .bytes
                .get(
                    data..data
                        .checked_add(size)
                        .ok_or(Error::Invalid("HDF5 heap overflows"))?,
                )
                .ok_or(Error::Invalid("HDF5 local heap extends past the file"))?;
            self.tree(tree, segment, 0, &mut out)?;
        } else {
            if let Some(info) = first(&self.header, format::MSG_LINK_INFO) {
                let mut c = self.body(info);
                c.skip(1)?;
                if c.u8()? & 0x01 != 0 {
                    c.skip(8)?;
                }
                if c.address()?.is_some() {
                    return Err(Error::Unsupported("dense HDF5 link storage is unsupported"));
                }
            }
            for message in self
                .header
                .messages
                .iter()
                .filter(|m| m.kind == format::MSG_LINK)
            {
                let mut c = self.body(message);
                if c.u8()? != 1 {
                    return Err(Error::Unsupported("unsupported HDF5 link message version"));
                }
                let flags = c.u8()?;
                let kind = if flags & 0x08 != 0 { c.u8()? } else { 0 };
                if flags & 0x04 != 0 {
                    c.skip(8)?;
                }
                if flags & 0x10 != 0 {
                    c.skip(1)?;
                }
                let len = format::to_usize(c.uint(1u8 << (flags & 0x03))?)?;
                let name = String::from_utf8(c.take(len)?.to_vec())
                    .map_err(|_| Error::Invalid("HDF5 link name is not UTF-8"))?;
                let link = if kind == 0 {
                    LinkKind::Hard(
                        c.address()?
                            .ok_or(Error::Invalid("HDF5 hard link has no address"))?,
                    )
                } else {
                    LinkKind::Other
                };
                out.push((name, link));
                if out.len() > MAX_GROUP_LINKS {
                    return Err(Error::Invalid("HDF5 group exceeds archive link limits"));
                }
            }
        }
        Ok(out)
    }

    fn tree(
        &self,
        address: u64,
        segment: &[u8],
        depth: usize,
        out: &mut Vec<(String, LinkKind)>,
    ) -> Result<(), Error> {
        if depth > format::MAX_TREE_DEPTH {
            return Err(Error::Invalid("HDF5 group B-tree is too deep"));
        }
        let archive = self.archive;
        let at = archive.absolute(address)?;
        let mut c = Cursor::new(&archive.bytes, at, archive.offsets, archive.lengths);
        if c.take(4)? != b"TREE" || c.u8()? != 0 {
            return Err(Error::Invalid("invalid HDF5 group B-tree node"));
        }
        let level = c.u8()?;
        let entries = usize::from(c.u16()?);
        c.address()?;
        c.address()?;
        let mut children = Vec::with_capacity(entries.min(MAX_GROUP_LINKS));
        for _ in 0..entries {
            c.length()?; // key: heap offset of the left boundary name
            children.push(
                c.address()?
                    .ok_or(Error::Invalid("HDF5 B-tree child is undefined"))?,
            );
        }
        for child in children {
            if level > 0 {
                self.tree(child, segment, depth + 1, out)?;
                continue;
            }
            let at = archive.absolute(child)?;
            let mut s = Cursor::new(&archive.bytes, at, archive.offsets, archive.lengths);
            if s.take(4)? != b"SNOD" || s.u8()? != 1 {
                return Err(Error::Invalid("invalid HDF5 symbol table node"));
            }
            s.skip(1)?;
            let symbols = usize::from(s.u16()?);
            for _ in 0..symbols {
                let offsets = s.offsets;
                let name = format::to_usize(s.uint(offsets)?)?;
                let header = s.address()?;
                let cache = s.u32()?;
                s.skip(4 + 16)?;
                // Cache type 2 marks a soft link stored in the scratch pad;
                // it has no object header address.
                let link = match header {
                    Some(header) if cache != 2 => LinkKind::Hard(header),
                    _ => LinkKind::Other,
                };
                out.push((format::heap_name(segment, name)?, link));
                if out.len() > MAX_GROUP_LINKS {
                    return Err(Error::Invalid("HDF5 group exceeds archive link limits"));
                }
            }
        }
        Ok(())
    }

    /// Hard-link member names; any other link kind is rejected.
    pub(in crate::builtins) fn links(&self) -> Result<Vec<String>, Error> {
        self.all_links()?
            .into_iter()
            .map(|(name, link)| match link {
                LinkKind::Hard(_) if name_is_local(&name) => Ok(name),
                LinkKind::Hard(_) => Err(Error::Invalid("invalid HDF5 archive member name")),
                LinkKind::Other => Err(Error::Unsupported(
                    "non-hard HDF5 links are outside archive admission",
                )),
            })
            .collect()
    }

    fn child(&self, name: &str) -> Result<ObjectHeader, Error> {
        if !name_is_local(name) {
            return Err(Error::Invalid("invalid HDF5 archive member name"));
        }
        let link = self
            .all_links()?
            .into_iter()
            .find(|(candidate, _)| candidate == name)
            .map(|(_, link)| link)
            .ok_or(Error::Invalid("missing named HDF5 archive member"))?;
        let LinkKind::Hard(address) = link else {
            return Err(Error::Unsupported(
                "non-hard HDF5 links are outside archive admission",
            ));
        };
        let header = self.archive.header(self.archive.absolute(address)?)?;
        if header.references != 1 {
            return Err(Error::Unsupported(
                "HDF5 archive members must have one local owner",
            ));
        }
        Ok(header)
    }

    pub(in crate::builtins) fn group(&self, name: &str) -> Result<Self, Error> {
        let header = self.child(name)?;
        if first(&header, format::MSG_SYMBOL_TABLE).is_none()
            && first(&header, format::MSG_LAYOUT).is_some()
        {
            return Err(Error::Invalid("HDF5 archive member is not a group"));
        }
        Ok(Self {
            archive: self.archive,
            header,
        })
    }

    pub(in crate::builtins) fn floating(
        &self,
        name: &str,
        expected: &[usize],
    ) -> Result<Floating<'a>, Error> {
        let header = self.child(name)?;
        let message = |kind| {
            first(&header, kind).ok_or(Error::Invalid("HDF5 dataset lacks a required message"))
        };
        if header.messages.iter().any(|m| {
            m.flags & 0x02 != 0 && matches!(m.kind, format::MSG_DATATYPE | format::MSG_DATASPACE)
        }) {
            return Err(Error::Unsupported(
                "shared HDF5 dataset types are unsupported",
            ));
        }
        let space = format::dataspace(&mut self.body(message(format::MSG_DATASPACE)?))?;
        let dims: Vec<usize> = match &space {
            Space::Simple(dims) => dims
                .iter()
                .map(|&d| format::to_usize(d))
                .collect::<Result<_, _>>()?,
            Space::Scalar => Vec::new(),
            Space::Null => return Err(Error::Invalid("HDF5 parameter has no data")),
        };
        if dims != expected {
            return Err(Error::Invalid(
                "HDF5 parameter shape disagrees with the model",
            ));
        }
        let (kind, _) = format::datatype(&mut self.body(message(format::MSG_DATATYPE)?))?;
        let (class, width) = match kind {
            Type::Float32 => (FloatClass::Single, 4usize),
            Type::Float64 => (FloatClass::Double, 8),
            _ => {
                return Err(Error::Unsupported(
                    "HDF5 weights require native IEEE single or double",
                ))
            }
        };
        if first(&header, format::MSG_FILTERS).is_some() {
            return Err(Error::Unsupported(
                "HDF5 weights must use unfiltered storage",
            ));
        }
        if first(&header, format::MSG_EXTERNAL).is_some() {
            return Err(Error::Unsupported(
                "external HDF5 weight data are not admitted",
            ));
        }
        let elements = expected
            .iter()
            .try_fold(1usize, |total, &dim| total.checked_mul(dim))
            .filter(|len| *len > 0)
            .ok_or(Error::Invalid("HDF5 weight extent overflows"))?;
        let bytes = elements
            .checked_mul(width)
            .ok_or(Error::Invalid("HDF5 weight extent overflows"))?;
        let range = self.layout(message(format::MSG_LAYOUT)?, bytes)?;
        Ok(Floating {
            archive: self.archive,
            class,
            range,
        })
    }

    /// The file range of a contiguous or compact dataset of `bytes` bytes.
    fn layout(&self, message: &Message, bytes: usize) -> Result<std::ops::Range<usize>, Error> {
        let mut c = self.body(message);
        let version = c.u8()?;
        let range = match version {
            1 | 2 => {
                let rank = usize::from(c.u8()?);
                let class = c.u8()?;
                c.skip(5)?;
                match class {
                    1 => {
                        let address = c.address()?.ok_or(Error::Unsupported(
                            "HDF5 weights require allocated in-file storage",
                        ))?;
                        let at = self.archive.absolute(address)?;
                        at..at
                            .checked_add(bytes)
                            .ok_or(Error::Invalid("HDF5 dataset extent overflows"))?
                    }
                    0 => {
                        c.skip(rank * 4)?;
                        let size = format::to_usize(u64::from(c.u32()?))?;
                        if size != bytes {
                            return Err(Error::Invalid(
                                "HDF5 compact data size disagrees with its shape",
                            ));
                        }
                        c.pos()..c.pos() + size
                    }
                    _ => {
                        return Err(Error::Unsupported(
                            "HDF5 weights must use contiguous or compact storage",
                        ))
                    }
                }
            }
            3 | 4 => match c.u8()? {
                0 => {
                    let size = usize::from(c.u16()?);
                    if size != bytes {
                        return Err(Error::Invalid(
                            "HDF5 compact data size disagrees with its shape",
                        ));
                    }
                    c.pos()..c.pos() + size
                }
                1 => {
                    let address = c.address()?.ok_or(Error::Unsupported(
                        "HDF5 weights require allocated in-file storage",
                    ))?;
                    if format::to_usize(c.length()?)? != bytes {
                        return Err(Error::Invalid("HDF5 dataset bytes disagree with its shape"));
                    }
                    let at = self.archive.absolute(address)?;
                    at..at
                        .checked_add(bytes)
                        .ok_or(Error::Invalid("HDF5 dataset extent overflows"))?
                }
                _ => {
                    return Err(Error::Unsupported(
                        "HDF5 weights must use contiguous or compact storage",
                    ))
                }
            },
            _ => {
                return Err(Error::Unsupported(
                    "unsupported HDF5 layout message version",
                ))
            }
        };
        if range.end > self.archive.bytes.len() {
            return Err(Error::Invalid(
                "HDF5 dataset bytes exceed the opened file extent",
            ));
        }
        Ok(range)
    }
}

fn name_is_local(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= NAME_BYTES
        && name
            .bytes()
            .all(|byte| byte.is_ascii_graphic() && !matches!(byte, b'/' | b'\\'))
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(in crate::builtins) enum FloatClass {
    Single,
    Double,
}

pub(in crate::builtins) enum Words {
    Single(Vec<f32>),
    Double(Vec<f64>),
}

pub(in crate::builtins) struct Floating<'a> {
    archive: &'a Archive,
    pub(in crate::builtins) class: FloatClass,
    range: std::ops::Range<usize>,
}

impl Floating<'_> {
    pub(in crate::builtins) fn range(&self) -> std::ops::Range<u64> {
        self.range.start as u64..self.range.end as u64
    }

    pub(in crate::builtins) fn read(&self) -> Result<Words, Error> {
        let bytes = &self.archive.bytes[self.range.clone()];
        Ok(match self.class {
            FloatClass::Single => Words::Single(
                bytes
                    .chunks_exact(4)
                    .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                    .collect(),
            ),
            FloatClass::Double => Words::Double(
                bytes
                    .chunks_exact(8)
                    .map(|b| f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
                    .collect(),
            ),
        })
    }
}

#[cfg(test)]
mod tests;
