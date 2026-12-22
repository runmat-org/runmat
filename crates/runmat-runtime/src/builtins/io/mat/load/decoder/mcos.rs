//! Resolve supported MCOS references through the unnamed subsystem matrix.
//! Wire class names must agree with the allowlisted class and its property schema.
use super::super::super::format::{
    MatArray, MatClass, MatData, MI_INT32, MI_INT8, MI_MATRIX, MI_UINT32, MI_UINT64, MI_UINT8,
};
use super::{arrays::ParsedMatrix, load_error, Endian};
use crate::BuiltinResult;
use runmat_value::{NumericStorage, StringElement};
use std::io::Cursor;

fn invalid() -> crate::RuntimeError {
    load_error("load: malformed or unsupported MAT object subsystem")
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
    fn subsystem_record(&mut self) -> BuiltinResult<Self> {
        require(
            self.take(8)?
                == match self.e {
                    Endian::Little => b"\0\x01IM\0\0\0\0",
                    Endian::Big => b"\x01\0MI\0\0\0\0",
                },
        )?;
        let mut record = self.matrix(2)?;
        require(record.dims()? == [1, 1])?;
        let width = record.field(MI_INT32)?;
        let names = record.field(MI_INT8)?;
        require(
            width.len() == 4
                && self.e.read_u32(width) as usize == names.len()
                && names.starts_with(b"MCOS\0"),
        )?;
        Ok(record)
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
    let name_bytes = fields.field(MI_INT8)?;
    require(fields.field(MI_INT8)? == b"MCOS")?;
    let kind = match fields.field(MI_INT8)? {
        b"string" => "string",
        b"table" => "table",
        b"dictionary" => "dictionary",
        b"timetable" => "timetable",
        b"containers.Map" => "containers.Map",
        b"graph" => "graph",
        b"digraph" => "digraph",
        b"categorical" => "categorical",
        b"duration" => "duration",
        b"datetime" => "datetime",
        _ => return Err(load_error("load: unsupported MCOS class")),
    };
    let name = std::str::from_utf8(name_bytes)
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
            data: MatData::McosReference {
                name: kind,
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
        let mut record = file.subsystem_record()?;
        let mut wrapper = record.matrix(17)?;
        require(wrapper.opaque(b"FileWrapper__")?.is_empty())?;
        let mut cells = wrapper.matrix(1)?;
        let [rows, cols] = cells.dims()?;
        require(cols == 1 && rows >= 6 && rows <= cells.bytes.len() / 8)?;
        let metadata = cells.vector(9, MI_UINT8, 1)?;
        require(cells.field(MI_MATRIX)?.is_empty())?;
        let mut payloads = Vec::new();
        for _ in 0..rows - 5 {
            let framed = cells.bytes;
            cells.field(MI_MATRIX)?;
            payloads.push(&framed[..framed.len() - cells.bytes.len()]);
        }
        for _ in 0..3 {
            cells.field(MI_MATRIX)?;
        }
        // A writer may terminate the stream with a second unnamed
        // subsystem whose only field is an empty MCOS matrix.
        if !file.bytes.is_empty() {
            let bytes = file.vector(9, MI_UINT8, 1)?;
            let mut nested = Fields { bytes, e };
            let mut marker = nested.subsystem_record()?;
            require(
                marker.field(MI_MATRIX)?.is_empty()
                    && marker.bytes.is_empty()
                    && nested.bytes.is_empty(),
            )?;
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
}

// Class and object IDs are one-based. Property payload indices are zero-based.
// Each record consists of a count and triples (name, storage, index), padded
// to an eight-byte boundary. Only values stored in the wrapper are accepted.
fn lookup(m: &[u8], e: Endian, object: u32, class: u32, name: &str) -> BuiltinResult<Vec<usize>> {
    let expected = crate::builtins::io::mat::strings::schema(name).ok_or_else(invalid)?;
    properties(
        m,
        e,
        object,
        class,
        name,
        expected,
        matches!(name, "timetable" | "dictionary"),
    )
}

fn properties(
    m: &[u8],
    e: Endian,
    object: u32,
    class: u32,
    name: &str,
    expected: &[&str],
    nested: bool,
) -> BuiltinResult<Vec<usize>> {
    let word = |pos: usize| e.read_u32(&m[pos..pos + 4]) as usize;
    require(m.len() >= 40 && word(0) == 4)?;
    let o: [usize; 8] = std::array::from_fn(|i| word(8 + 4 * i));
    require(o[0] >= 40 && o.is_sorted() && o[7] <= m.len())?;
    // Some v4 directories end with a one-entry extension index pointing
    // to an empty eight-byte record. Reject unknown records or offsets.
    if o[7] != m.len() {
        require(
            m.len() - o[7] == 16
                && word(o[7]) == 1
                && word(o[7] + 4) == o[7] + 8
                && m[o[7] + 8..].iter().all(|&x| x == 0),
        )?;
    }
    let names = &m[40..o[0]];
    let label = |id: usize| -> BuiltinResult<&str> {
        require(id > 0 && id <= word(4))?;
        let bytes = names.split(|&b| b == 0).nth(id - 1).ok_or_else(invalid)?;
        std::str::from_utf8(bytes).map_err(|_| invalid())
    };
    let cid = class as usize;
    require(cid > 0 && cid < (o[1] - o[0]) / 16)?;
    let record = o[0] + 16 * cid;
    let internal = matches!(name, "MLGraph" | "MLDigraph");
    let (namespace, class_name) = if internal {
        ("matlab.internal.graph", name)
    } else {
        name.rsplit_once('.').unwrap_or(("", name))
    };
    require(if namespace.is_empty() {
        word(record) == 0
    } else {
        label(word(record))? == namespace
    })?;
    require(label(word(record + 4))? == class_name)?;
    let id = object as usize;
    require(id > 0 && id < (o[3] - o[2]) / 24)?;
    let obj = o[2] + 24 * id;
    // The final word is the serialization order. In nested files it
    // differs from the one-based object index used by the reference.
    require(word(obj) == cid && word(obj + 4) == 0 && word(obj + 8) == 0)?;
    if !nested {
        require(word(obj + 20) == id)?;
    }
    let (section, index) = if matches!(name, "string" | "timetable") {
        require(word(obj + 16) == 0)?;
        (1, word(obj + 12))
    } else {
        require(word(obj + 12) == 0)?;
        (3, word(obj + 16))
    };
    let mut start = o[section].checked_add(8).ok_or_else(invalid)?;
    let end = o[section + 1];
    require(index > 0 && index <= (end - o[section]) / 8)?;
    for i in 1..=index {
        require(start <= end && end - start >= 4)?;
        let count = word(start);
        require(count <= (end - start - 4) / 12)?;
        if i == index {
            // Zero-variable property tables omit the data cell.
            let expected = if nested && name == "table" && count == 6 {
                &expected[1..]
            } else {
                expected
            };
            require(count == expected.len())?;
            let mut mapping = vec![usize::MAX; count];
            for k in 0..count {
                let p = start + 4 + k * 12;
                let key = label(word(p))?;
                let dest = expected
                    .iter()
                    .position(|s| *s == key)
                    .ok_or_else(invalid)?;
                require(mapping[dest] == usize::MAX)?;
                if internal && key == "IsMultigraph" {
                    require(word(p + 4) == 2 && word(p + 8) <= 1)?;
                } else {
                    require(word(p + 4) == 1)?;
                }
                mapping[dest] = word(p + 8);
            }
            return Ok(mapping);
        }
        start = (start + 4 + count * 12)
            .checked_add(7)
            .ok_or_else(invalid)?
            & !7;
    }
    Err(invalid())
}
pub(super) fn resolve(
    mut vars: Vec<(String, MatArray)>,
    e: Endian,
) -> BuiltinResult<Vec<(String, MatArray)>> {
    if !vars.iter().any(|(_, a)| has_reference(a)) {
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
        resolve_node(array, &dir, &mut seen)?;
    }
    Ok(vars)
}

fn has_reference(a: &MatArray) -> bool {
    match &a.data {
        MatData::McosReference { .. } => true,
        MatData::Cell { elements } => elements.iter().any(has_reference),
        MatData::Struct { field_values, .. } => field_values.iter().any(has_reference),
        _ => false,
    }
}

type Seen = std::collections::HashSet<usize>;

fn resolve_node(a: &mut MatArray, dir: &Directory<'_>, seen: &mut Seen) -> BuiltinResult<()> {
    match &mut a.data {
        MatData::McosReference {
            name,
            object,
            class,
        } => {
            let name = *name;
            let (object, class) = (*object, *class);
            if matches!(name, "graph" | "digraph") {
                a.data = graph::decode(dir, seen, name, object, class)?;
            } else {
                let fields = dir.fields(seen, name, object, class)?;
                if name == "string" {
                    let [payload]: [MatArray; 1] = fields.try_into().map_err(|_| invalid())?;
                    *a = payload;
                } else {
                    a.data = MatData::McosProperties { name, fields };
                }
            }
        }
        MatData::Cell { elements: children }
        | MatData::Struct {
            field_values: children,
            ..
        } => {
            for child in children {
                resolve_node(child, dir, seen)?;
            }
        }
        _ => {}
    }
    Ok(())
}

impl Directory<'_> {
    fn field(&self, seen: &mut Seen, index: usize, string: bool) -> BuiltinResult<MatArray> {
        let framed = self.payloads.get(index).copied().ok_or_else(invalid)?;
        require(seen.insert(index))?;
        let mut input = Fields {
            bytes: framed,
            e: self.e,
        };
        if string {
            return decode_strings(input.vector(15, MI_UINT64, 8)?, self.e);
        }
        let field = super::arrays::parse_matrix(
            input.field(MI_MATRIX)?,
            self.e,
            super::TextEncoding::External,
        )?;
        require(field.name.is_empty())?;
        Ok(field.array)
    }
    fn fields(
        &self,
        seen: &mut Seen,
        name: &str,
        object: u32,
        class: u32,
    ) -> BuiltinResult<Vec<MatArray>> {
        let schema = crate::builtins::io::mat::strings::schema(name).ok_or_else(invalid)?;
        let indices = properties(self.metadata, self.e, object, class, name, schema, true)?;
        let mut fields = Vec::with_capacity(schema.len());
        if name == "table" && indices.len() == 6 {
            fields.push(MatArray {
                class: MatClass::Cell,
                dims: vec![1, 0],
                data: MatData::Cell { elements: vec![] },
            });
        }
        for i in indices {
            fields.push(self.field(seen, i, name == "string")?);
        }
        if name == "table" {
            self.resolve_string_columns(seen, &mut fields)?;
        }
        if name == "timetable" {
            resolve_row_times(self.metadata, self.e, &mut fields, |index| {
                self.field(seen, index, false)
            })?;
        }
        if name == "dictionary" {
            resolve_dictionary_strings(self.metadata, self.e, &mut fields, |index| {
                self.field(seen, index, true)
            })?;
        }
        Ok(fields)
    }

    fn resolve_string_columns(
        &self,
        seen: &mut Seen,
        fields: &mut [MatArray],
    ) -> BuiltinResult<()> {
        let [data, _, height, ..] = fields else {
            return Err(invalid());
        };
        let MatData::Numeric {
            real: NumericStorage::F64(rows),
            imag: None,
        } = &height.data
        else {
            return Err(invalid());
        };
        let MatData::Cell { elements } = &mut data.data else {
            return Err(invalid());
        };
        for column in elements {
            // A six-row uint32 column is valid ordinary data. Do not
            // reinterpret it as an object on the basis of its prefix.
            if column.dims != [6, 1] || rows.as_slice() == [6.] {
                continue;
            }
            let MatData::Numeric {
                real: NumericStorage::U32(words),
                imag: None,
            } = &column.data
            else {
                continue;
            };
            let [0xdd000000, 2, 1, 1, id, class] = words.as_slice() else {
                continue;
            };
            // Resolve only primitive strings. The directory validates
            // both class and property identity before reading the payload.
            let [index]: [usize; 1] =
                properties(self.metadata, self.e, *id, *class, "string", &["any"], true)?
                    .try_into()
                    .map_err(|_| invalid())?;
            *column = self.field(seen, index, true)?;
        }
        Ok(())
    }
}

// A timetable saves its properties as one structure. Only rowTimes
// carries a typed reference. Never interpret ordinary uint32 variables as IDs.
fn resolve_row_times(
    metadata: &[u8],
    e: Endian,
    fields: &mut [MatArray],
    mut read: impl FnMut(usize) -> BuiltinResult<MatArray>,
) -> BuiltinResult<()> {
    let [record] = fields else {
        return Err(invalid());
    };
    let MatData::Struct {
        field_names,
        field_values,
    } = &mut record.data
    else {
        return Err(invalid());
    };
    let i = field_names
        .iter()
        .position(|k| k == "rowTimes")
        .ok_or_else(invalid)?;
    let times = field_values.get_mut(i).ok_or_else(invalid)?;
    let MatData::Numeric {
        real: NumericStorage::U32(words),
        imag: None,
    } = &times.data
    else {
        return Err(invalid());
    };
    let [0xdd000000, 2, 1, 1, id, class] = words.as_slice() else {
        return Err(invalid());
    };
    require(times.dims == [6, 1])?;
    for name in ["duration", "datetime"] {
        if let Ok(indices) = properties(
            metadata,
            e,
            *id,
            *class,
            name,
            crate::builtins::io::mat::strings::schema(name).ok_or_else(invalid)?,
            true,
        ) {
            let fields = indices
                .into_iter()
                .map(&mut read)
                .collect::<BuiltinResult<Vec<_>>>()?;
            *times = MatArray {
                class: MatClass::Object,
                dims: vec![1, 1],
                data: MatData::McosProperties { name, fields },
            };
            return Ok(());
        }
    }
    Err(invalid())
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn resolve_hdf_row_times(
    metadata: &[u8],
    fields: &mut [MatArray],
    mut read: impl FnMut(usize) -> Result<MatArray, String>,
) -> Result<(), String> {
    resolve_row_times(metadata, Endian::Little, fields, |index| {
        read(index).map_err(|e| load_error(format!("load: {e}")))
    })
    .map_err(|e| e.to_string())
}

// Combined dictionary columns and their immediate cell elements can
// reference string payloads. Never dispatch a class constructor from disk.
fn resolve_dictionary_strings(
    metadata: &[u8],
    e: Endian,
    fields: &mut [MatArray],
    mut read: impl FnMut(usize) -> BuiltinResult<MatArray>,
) -> BuiltinResult<()> {
    let [record] = fields else {
        return Err(invalid());
    };
    let MatData::Struct {
        field_names,
        field_values,
    } = &mut record.data
    else {
        return Err(invalid());
    };
    for (name, field) in field_names.iter().zip(field_values) {
        if !matches!(name.as_str(), "Key" | "Value") {
            continue;
        }
        let mut resolve = |value: &mut MatArray| -> BuiltinResult<()> {
            if let MatData::Numeric {
                real: NumericStorage::U32(words),
                imag: None,
            } = &value.data
            {
                if let [0xdd000000, 2, 1, 1, id, class] = words.as_slice() {
                    if value.dims == [6, 1] {
                        let indices =
                            properties(metadata, e, *id, *class, "string", &["any"], true)?;
                        let [index] = indices.as_slice() else {
                            return Err(invalid());
                        };
                        *value = read(*index)?;
                    }
                }
            }
            Ok(())
        };
        if let MatData::Cell { elements } = &mut field.data {
            for element in elements {
                resolve(element)?;
            }
        } else {
            resolve(field)?;
        }
    }
    Ok(())
}
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn resolve_hdf_dictionary(
    metadata: &[u8],
    fields: &mut [MatArray],
    mut read: impl FnMut(usize) -> Result<MatArray, String>,
) -> Result<(), String> {
    resolve_dictionary_strings(metadata, Endian::Little, fields, |i| {
        read(i).map_err(|e| load_error(format!("load: {e}")))
    })
    .map_err(|e| e.to_string())
}

mod graph;

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn object_payload_indices(
    m: &[u8],
    object: u32,
    class: u32,
    name: &str,
) -> BuiltinResult<Vec<usize>> {
    lookup(m, Endian::Little, object, class, name)
}
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn string_payload(bytes: &[u8]) -> BuiltinResult<MatArray> {
    decode_strings(bytes, Endian::Little)
}

#[test]
fn directory_accepts_only_bounded_empty_extension_records() {
    let mut directory = crate::builtins::io::mat::strings::Directory::default();
    let (id, class) = directory.add(&MatData::Strings { values: vec![] }).unwrap();
    let (map_id, map_class) = directory
        .add(&MatData::McosProperties {
            name: "containers.Map",
            fields: vec![MatArray {
                class: MatClass::Struct,
                dims: vec![1, 1],
                data: MatData::Struct {
                    field_names: vec![],
                    field_values: vec![],
                },
            }],
        })
        .unwrap();
    let mut m = directory.metadata().unwrap();
    let verify = |m: &[u8]| properties(m, Endian::Little, id, class, "string", &["any"], true);
    assert_eq!(verify(&m).unwrap(), vec![0]);
    assert_eq!(
        lookup(&m, Endian::Little, map_id, map_class, "containers.Map").unwrap(),
        vec![1]
    );
    let mut wrong_namespace = m.clone();
    let pos = wrong_namespace
        .windows(10)
        .position(|p| p == b"containers")
        .unwrap();
    wrong_namespace[pos] = b'C';
    assert!(lookup(
        &wrong_namespace,
        Endian::Little,
        map_id,
        map_class,
        "containers.Map"
    )
    .is_err());
    let offset = m.len() as u32;
    for word in [1, offset + 8, 0, 0] {
        m.extend(word.to_le_bytes())
    }
    assert_eq!(verify(&m).unwrap(), vec![0]);
    assert!(verify(&m[..m.len() - 1]).is_err());
    m[offset as usize + 4] ^= 8;
    assert!(verify(&m).is_err());
    m[offset as usize + 4] ^= 8;
    *m.last_mut().unwrap() = 1;
    assert!(verify(&m).is_err());
}
