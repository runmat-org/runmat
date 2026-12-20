//! Level-5 MCOS string references point into a shared unnamed uint8 matrix.
//! Decode only the string schema. Never execute a class restoration callback.
use super::super::super::format::{
    MatArray, MatClass, MatData, MI_INT32, MI_INT8, MI_MATRIX, MI_UINT32, MI_UINT64, MI_UINT8,
};
use super::{arrays::ParsedMatrix, load_error, Endian};
use crate::BuiltinResult;
use runmat_value::{NumericStorage, StringElement};
use std::io::Cursor;

fn invalid() -> crate::RuntimeError {
    load_error("load: malformed or unsupported MAT string subsystem")
}
fn require(ok: bool) -> BuiltinResult<()> {
    if ok {
        Ok(())
    } else {
        Err(invalid())
    }
}

// Borrow the wrapper's nested fields. An untrusted length must fit the
// enclosing tag before it can affect any allocation.
struct Fields<'a> {
    bytes: &'a [u8],
    e: Endian,
}
impl<'a> Fields<'a> {
    fn take(&mut self, len: usize) -> BuiltinResult<&'a [u8]> {
        let (head, tail) = self.bytes.split_at_checked(len).ok_or_else(invalid)?;
        self.bytes = tail;
        Ok(head)
    }
    fn field(&mut self, kind: u32) -> BuiltinResult<&'a [u8]> {
        let tag = self.take(8)?;
        let word = self.e.read_u32(&tag[..4]);
        if word >> 16 != 0 {
            let n = (word >> 16) as usize;
            require(word & 65535 == kind && n <= 4)?;
            return Ok(&tag[4..4 + n]);
        }
        require(word == kind)?;
        let n = self.e.read_u32(&tag[4..]) as usize;
        let result = self.take(n)?;
        self.take((8 - n % 8) % 8)?;
        Ok(result)
    }
    fn matrix(&mut self, class: u32) -> BuiltinResult<Self> {
        let mut m = Self {
            bytes: self.field(MI_MATRIX)?,
            e: self.e,
        };
        let flags = m.field(MI_UINT32)?;
        require(flags.len() == 8 && self.e.read_u32(&flags[..4]) == class)?;
        Ok(m)
    }
    fn dims(&mut self) -> BuiltinResult<[usize; 2]> {
        let d = self.field(MI_INT32)?;
        require(d.len() == 8 && self.field(MI_INT8)?.is_empty())?;
        Ok([
            self.e.read_u32(&d[..4]) as usize,
            self.e.read_u32(&d[4..]) as usize,
        ])
    }
    fn vector(&mut self, class: u32, kind: u32, width: usize) -> BuiltinResult<&'a [u8]> {
        let mut m = self.matrix(class)?;
        let [a, b] = m.dims()?;
        let data = m.field(kind)?;
        require(
            m.bytes.is_empty()
                && (a == 1 || b == 1)
                && a.checked_mul(b).and_then(|n| n.checked_mul(width)) == Some(data.len()),
        )?;
        Ok(data)
    }
    fn opaque(&mut self, class: &[u8]) -> BuiltinResult<&'a [u8]> {
        let name = self.field(MI_INT8)?;
        require(self.field(MI_INT8)? == b"MCOS" && self.field(MI_INT8)? == class)?;
        Ok(name)
    }
}

pub(super) fn reference(cursor: Cursor<&[u8]>, e: Endian) -> BuiltinResult<ParsedMatrix> {
    let mut fields = Fields {
        bytes: &cursor.get_ref()[cursor.position() as usize..],
        e,
    };
    let name = std::str::from_utf8(fields.opaque(b"string")?)
        .map_err(|_| invalid())?
        .to_owned();
    let words = fields.vector(13, MI_UINT32, 4)?;
    require(words.len() == 24 && fields.bytes.is_empty())?;
    let word = |i: usize| e.read_u32(&words[i * 4..i * 4 + 4]);
    require(
        [word(0), word(1), word(2), word(3)] == [0xdd000000, 2, 1, 1] && word(4) > 0 && word(5) > 0,
    )?;
    Ok(ParsedMatrix {
        name,
        array: MatArray {
            dims: vec![1, 1],
            class: MatClass::Object,
            data: MatData::StringReference {
                object: word(4),
                class: word(5),
            },
        },
    })
}

fn decode_strings(data: &[u8], e: Endian) -> BuiltinResult<MatArray> {
    let mut f = Fields { bytes: data, e };
    require(e.read_u64(f.take(8)?) == 1)?;
    let rank = usize::try_from(e.read_u64(f.take(8)?)).map_err(|_| invalid())?;
    require(rank >= 2 && rank <= f.bytes.len() / 8)?;
    let mut dims = Vec::with_capacity(rank);
    let mut count = 1usize;
    for _ in 0..rank {
        let d = usize::try_from(e.read_u64(f.take(8)?)).map_err(|_| invalid())?;
        count = count.checked_mul(d).ok_or_else(invalid)?;
        dims.push(d);
    }
    let lengths = f.take(count.checked_mul(8).ok_or_else(invalid)?)?;
    let mut values = Vec::with_capacity(count);
    for chunk in lengths.chunks_exact(8) {
        let len = e.read_u64(chunk);
        if len == u64::MAX {
            values.push(StringElement::Missing);
            continue;
        }
        let n = usize::try_from(len)
            .ok()
            .and_then(|x| x.checked_mul(2))
            .ok_or_else(invalid)?;
        let units = f.take(n)?.chunks_exact(2).map(|x| e.read_u16(x));
        let text = char::decode_utf16(units)
            .collect::<Result<String, _>>()
            .map_err(|_| invalid())?;
        values.push(StringElement::from(text));
    }
    require(f.bytes.len() < 8 && f.bytes.iter().all(|b| *b == 0))?;
    Ok(MatArray {
        class: MatClass::Object,
        dims,
        data: MatData::Strings { values },
    })
}

struct Directory<'a> {
    metadata: &'a [u8],
    payloads: Vec<&'a [u8]>,
    e: Endian,
}
impl<'a> Directory<'a> {
    fn parse(bytes: &'a [u8], e: Endian) -> BuiltinResult<Self> {
        let mut file = Fields { bytes, e };
        require(
            file.take(8)?
                == match e {
                    Endian::Little => b"\0\x01IM\0\0\0\0",
                    Endian::Big => b"\x01\0MI\0\0\0\0",
                },
        )?;
        let mut record = file.matrix(2)?;
        require(record.dims()? == [1, 1])?;
        let width = record.field(MI_INT32)?;
        let names = record.field(MI_INT8)?;
        require(
            width.len() == 4
                && e.read_u32(width) as usize == names.len()
                && names.starts_with(b"MCOS\0"),
        )?;
        let mut wrapper = record.matrix(17)?;
        require(wrapper.opaque(b"FileWrapper__")?.is_empty())?;
        let mut cells = wrapper.matrix(1)?;
        let [rows, cols] = cells.dims()?;
        require(cols == 1 && rows >= 6 && rows <= cells.bytes.len() / 8)?;
        let metadata = cells.vector(9, MI_UINT8, 1)?;
        require(cells.field(MI_MATRIX)?.is_empty())?;
        let mut payloads = Vec::new();
        for _ in 0..rows - 5 {
            payloads.push(cells.vector(15, MI_UINT64, 8)?)
        }
        for _ in 0..3 {
            cells.field(MI_MATRIX)?;
        }
        require(
            cells.bytes.is_empty()
                && wrapper.bytes.is_empty()
                && record.bytes.is_empty()
                && file.bytes.is_empty(),
        )?;
        Ok(Self {
            metadata,
            payloads,
            e,
        })
    }
    fn lookup(&self, object: u32, class: u32) -> BuiltinResult<&'a [u8]> {
        let index = lookup(self.metadata, self.e, object, class)?;
        self.payloads.get(index).copied().ok_or_else(invalid)
    }
}
fn lookup(m: &[u8], e: Endian, object: u32, class: u32) -> BuiltinResult<usize> {
    let word = |pos: usize| e.read_u32(&m[pos..pos + 4]) as usize;
    require(m.len() >= 40 && word(0) == 4 && word(4) == 2 && class == 1)?;
    let offsets: [usize; 8] = std::array::from_fn(|i| word(8 + 4 * i));
    require(offsets[0] >= 40 && offsets.is_sorted() && offsets[7] == m.len())?;
    require(
        m[40..offsets[0]].starts_with(b"any\0string\0")
            && offsets[1] - offsets[0] >= 32
            && word(offsets[0] + 20) == 2,
    )?;
    let id = object as usize;
    require(id > 0 && id < (offsets[3] - offsets[2]) / 24)?;
    let obj = offsets[2] + 24 * id;
    require(word(obj) == class as usize && word(obj + 20) == id)?;
    let save = word(obj + 12);
    require(save > 0 && save <= (offsets[2] - offsets[1]).saturating_sub(8) / 16)?;
    let prop = offsets[1] + 8 + 16 * (save - 1);
    require([word(prop), word(prop + 4), word(prop + 8)] == [1, 1, 1])?;
    Ok(word(prop + 12))
}
pub(super) fn resolve(
    mut vars: Vec<(String, MatArray)>,
    e: Endian,
) -> BuiltinResult<Vec<(String, MatArray)>> {
    if !vars
        .iter()
        .any(|(_, a)| matches!(a.data, MatData::StringReference { .. }))
    {
        return Ok(vars);
    }
    let mut unnamed = vars.iter().enumerate().filter(|(_, v)| v.0.is_empty());
    let idx = unnamed.next().ok_or_else(invalid)?.0;
    require(unnamed.next().is_none())?;
    let (_, system) = vars.remove(idx);
    let MatData::Numeric {
        real: NumericStorage::U8(bytes),
        imag: None,
    } = system.data
    else {
        return Err(invalid());
    };
    require(system.dims == [1, bytes.len()])?;
    let dir = Directory::parse(&bytes, e)?;
    let mut seen = std::collections::HashSet::new();
    for (_, array) in &mut vars {
        if let MatData::StringReference { object, class } = array.data {
            let data = dir.lookup(object, class)?;
            require(seen.insert(data.as_ptr()))?;
            *array = decode_strings(data, e)?;
        }
    }
    Ok(vars)
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn string_payload_index(m: &[u8], object: u32, class: u32) -> BuiltinResult<usize> {
    lookup(m, Endian::Little, object, class)
}
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn string_payload(bytes: &[u8]) -> BuiltinResult<MatArray> {
    decode_strings(bytes, Endian::Little)
}
