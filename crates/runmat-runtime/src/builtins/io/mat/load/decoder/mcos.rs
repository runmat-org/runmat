//! Resolve supported MCOS references through the unnamed subsystem matrix.
//! Builtins use fixed schemas. Project properties require a separate current-class check.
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
    let class_bytes = fields.field(MI_INT8)?;
    let kind = match class_bytes {
        b"string" => "string",
        b"function_handle_workspace" => "function_handle_workspace",
        b"table" => "table",
        b"dictionary" => "dictionary",
        b"timetable" => "timetable",
        b"containers.Map" => "containers.Map",
        b"graph" => "graph",
        b"digraph" => "digraph",
        b"categorical" => "categorical",
        b"duration" => "duration",
        b"datetime" => "datetime",
        _ => {
            let words = fields.vector(13, MI_UINT32, 4)?;
            require(fields.bytes.is_empty())?;
            return Ok(ParsedMatrix {
                name: std::str::from_utf8(name_bytes)
                    .map_err(|_| invalid())?
                    .to_owned(),
                array: project_reference(
                    std::str::from_utf8(class_bytes).map_err(|_| invalid())?,
                    &words
                        .chunks_exact(4)
                        .map(|bytes| e.read_u32(bytes))
                        .collect::<Vec<_>>(),
                )?,
            });
        }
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

pub(crate) fn project_reference(name: &str, words: &[u32]) -> BuiltinResult<MatArray> {
    let [0xdd000000, rank, tail @ ..] = words else {
        return Err(invalid());
    };
    let rank = *rank as usize;
    require((2..=32).contains(&rank) && tail.len() > rank + 1)?;
    require(name.split('.').all(|part| {
        let mut chars = part.chars();
        chars.next().is_some_and(char::is_alphabetic)
            && chars.all(|c| c == '_' || c.is_alphanumeric())
    }))?;
    let dims: Vec<_> = tail[..rank].iter().map(|n| *n as usize).collect();
    let (&class, objects) = tail[rank..].split_last().ok_or_else(invalid)?;
    require(
        class != 0
            && !objects.contains(&0)
            && dims.iter().try_fold(1usize, |n, d| n.checked_mul(*d)) == Some(objects.len()),
    )?;
    Ok(MatArray {
        class: MatClass::Object,
        dims,
        data: MatData::McosProject {
            name: name.to_owned(),
            class,
            objects: objects.to_vec(),
            payload: None,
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
    defaults: &'a [u8],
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
        require(cols == 1 && rows >= 4 && rows <= cells.bytes.len() / 8)?;
        let metadata = cells.vector(9, MI_UINT8, 1)?;
        require(metadata.len() >= 40)?;
        let overhead = match e.read_u32(&metadata[..4]) {
            2 => 3,
            4 => 5,
            _ => return Err(invalid()),
        };
        require(rows > overhead)?;
        require(cells.field(MI_MATRIX)?.is_empty())?;
        let mut payloads = Vec::new();
        for _ in 0..rows - overhead {
            let framed = cells.bytes;
            cells.field(MI_MATRIX)?;
            payloads.push(&framed[..framed.len() - cells.bytes.len()]);
        }
        if overhead == 5 {
            cells.field(MI_MATRIX)?;
            cells.field(MI_MATRIX)?;
        }
        let defaults = cells.field(MI_MATRIX)?;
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
            defaults,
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
        // Function workspaces are nested under the handle. Their serialization
        // order can be zero even when the object reference is one-based.
        matches!(
            name,
            "timetable" | "dictionary" | "function_handle_workspace"
        ),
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
    let entries = property_entries(m, e, object, class, name, nested)?;
    let expected = if nested && name == "table" && entries.len() == 6 {
        &expected[1..]
    } else {
        expected
    };
    require(entries.len() == expected.len())?;
    let mut mapping = vec![usize::MAX; entries.len()];
    for (key, index) in entries {
        let dest = expected
            .iter()
            .position(|s| *s == key)
            .ok_or_else(invalid)?;
        require(mapping[dest] == usize::MAX)?;
        mapping[dest] = index;
    }
    Ok(mapping)
}

fn directory_class(m: &[u8], e: Endian, class: u32) -> BuiltinResult<([usize; 8], &str, &str)> {
    let word = |pos: usize| e.read_u32(&m[pos..pos + 4]) as usize;
    require(m.len() >= 40 && matches!(word(0), 2 | 4))?;
    let mut o: [usize; 8] = std::array::from_fn(|i| word(8 + 4 * i));
    if word(0) == 2 {
        require(o[5] == m.len() && o[6..] == [0, 0])?;
        o[6..].fill(m.len());
    }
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
    let namespace = if word(record) == 0 {
        ""
    } else {
        label(word(record))?
    };
    Ok((o, namespace, label(word(record + 4))?))
}

fn property_entries<'a>(
    m: &'a [u8],
    e: Endian,
    object: u32,
    class: u32,
    name: &str,
    nested: bool,
) -> BuiltinResult<Vec<(&'a str, usize)>> {
    let (o, package, short_name) = directory_class(m, e, class)?;
    let word = |pos: usize| e.read_u32(&m[pos..pos + 4]) as usize;
    let names = &m[40..o[0]];
    let label = |id: usize| -> BuiltinResult<&str> {
        require(id > 0 && id <= word(4))?;
        let bytes = names.split(|&b| b == 0).nth(id - 1).ok_or_else(invalid)?;
        std::str::from_utf8(bytes).map_err(|_| invalid())
    };
    let cid = class as usize;
    let internal = matches!(name, "MLGraph" | "MLDigraph");
    let (namespace, class_name) = if internal {
        ("matlab.internal.graph", name)
    } else {
        name.rsplit_once('.').unwrap_or(("", name))
    };
    require(namespace == package && class_name == short_name)?;
    let id = object as usize;
    require(id > 0 && id < (o[3] - o[2]) / 24)?;
    let obj = o[2] + 24 * id;
    // The final word is the serialization order. In nested files it
    // differs from the one-based object index used by the reference.
    require(word(obj) == cid && word(obj + 4) == 0 && word(obj + 8) == 0)?;
    if !nested {
        require(word(obj + 20) == id)?;
    }
    let (section, index) = if matches!(name, "string" | "timetable" | "function_handle_workspace") {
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
            let mut mapping = Vec::with_capacity(count);
            for k in 0..count {
                let p = start + 4 + k * 12;
                let key = label(word(p))?;
                if internal && key == "IsMultigraph" {
                    require(word(p + 4) == 2 && word(p + 8) <= 1)?;
                } else {
                    require(word(p + 4) == 1)?;
                }
                mapping.push((key, word(p + 8)));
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
// Materialize only the property records here. This does not authorize
// constructors, load methods, or class definitions from the file.
type ProjectCache = std::collections::HashMap<u32, (String, u32, std::sync::Arc<MatArray>)>;

fn resolve_project(
    array: &mut MatArray,
    metadata: &[u8],
    e: Endian,
    cache: &mut ProjectCache,
    read: &mut dyn FnMut(Option<usize>, bool) -> BuiltinResult<MatArray>,
    depth: usize,
    in_property: bool,
) -> BuiltinResult<()> {
    require(depth <= 64)?;
    // Only inside a serialized property can the column of uint32 words
    // designate another object. Ordinary workspace uint32 values stay data.
    if in_property {
        if let MatData::Numeric {
            real: NumericStorage::U32(words),
            imag: None,
        } = &array.data
        {
            if words.first() == Some(&0xdd000000)
                && array.dims == [words.len(), 1]
                && words.len() >= 6
            {
                let class = words[words.len() - 1];
                let (_, package, short) = directory_class(metadata, e, class)?;
                if package.is_empty() && short == "string" {
                    let [_, 2, 1, 1, id, _] = words.as_slice() else {
                        return Err(invalid());
                    };
                    let indices = properties(metadata, e, *id, class, "string", &["any"], true)?;
                    *array = read(Some(indices[0]), true)?;
                    return Ok(());
                }
                let name = if package.is_empty() {
                    short.to_owned()
                } else {
                    format!("{package}.{short}")
                };
                *array = project_reference(&name, words)?;
            }
        }
    }
    match &mut array.data {
        MatData::Cell { elements }
        | MatData::Struct {
            field_values: elements,
            ..
        } => {
            for child in elements {
                resolve_project(child, metadata, e, cache, read, depth + 1, in_property)?;
            }
        }
        MatData::McosProject {
            name,
            class,
            objects,
            payload,
        } => {
            if let [id] = objects.as_slice() {
                if let Some((cached_name, cached_class, value)) = cache.get(id) {
                    // Alias only an already decoded, type-checked payload.
                    require(
                        cached_name == name && *cached_class == *class && value.dims == array.dims,
                    )?;
                    *payload = Some(value.clone());
                    return Ok(());
                }
            }
            let mut columns: Vec<Vec<MatArray>> = Vec::new();
            let mut names = Vec::new();
            for &id in objects.iter() {
                let entries = property_entries(metadata, e, id, *class, name, true)?;
                // An empty property list refers to the class defaults in the
                // last FileWrapper cell. Never evaluate a default expression.
                let record = if entries.is_empty() {
                    let table = read(None, false)?;
                    let MatData::Cell { elements } = table.data else {
                        return Err(invalid());
                    };
                    let item = elements
                        .into_iter()
                        .nth(*class as usize)
                        .ok_or_else(invalid)?;
                    require(item.dims == [1, 1])?;
                    let MatData::Struct {
                        field_names,
                        field_values,
                    } = item.data
                    else {
                        return Err(invalid());
                    };
                    require(!field_names.is_empty() && field_names.len() == field_values.len())?;
                    field_names
                        .into_iter()
                        .zip(field_values)
                        .collect::<Vec<_>>()
                } else {
                    entries
                        .into_iter()
                        .map(|(key, index)| Ok((key.to_owned(), read(Some(index), false)?)))
                        .collect::<BuiltinResult<Vec<_>>>()?
                };
                if names.is_empty() {
                    let mut unique = std::collections::HashSet::new();
                    for (key, _) in &record {
                        require(
                            !key.is_empty() && !key.starts_with("__runmat_") && unique.insert(key),
                        )?;
                        names.push(key.clone());
                        columns.push(Vec::new());
                    }
                }
                require(names.len() == record.len())?;
                for ((key, mut value), (field, column)) in
                    record.into_iter().zip(names.iter().zip(&mut columns))
                {
                    require(key == field.as_str())?;
                    resolve_project(&mut value, metadata, e, cache, read, depth + 1, true)?;
                    column.push(value);
                }
            }
            let value = std::sync::Arc::new(MatArray {
                class: MatClass::Object,
                dims: array.dims.clone(),
                data: MatData::Object {
                    class_name: name.clone(),
                    field_names: names,
                    field_values: columns.into_iter().flatten().collect(),
                },
            });
            if objects.len() == 1 {
                let id = &objects[0];
                cache.insert(*id, (name.clone(), *class, value.clone()));
            }
            *payload = Some(value);
        }
        _ => {}
    }
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn resolve_hdf_project(
    arrays: &mut [(String, MatArray)],
    metadata: &[u8],
    mut read: impl FnMut(Option<usize>, bool) -> Result<MatArray, String>,
) -> Result<(), String> {
    let mut cache = ProjectCache::new();
    for (_, array) in arrays {
        resolve_project(
            array,
            metadata,
            Endian::Little,
            &mut cache,
            &mut |i, text| read(i, text).map_err(load_error),
            0,
            false,
        )
        .map_err(|e| e.to_string())?;
    }
    Ok(())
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
    let mut cache = ProjectCache::new();
    for (_, array) in &mut vars {
        resolve_project(
            array,
            dir.metadata,
            e,
            &mut cache,
            &mut |i, text| match i {
                Some(index) => dir.field(&mut seen, index, text),
                None => super::arrays::parse_matrix(dir.defaults, e, super::TextEncoding::External)
                    .map(|v| v.array),
            },
            0,
            false,
        )?;
        resolve_node(array, &dir, &mut seen)?;
    }
    Ok(vars)
}

pub(crate) fn has_reference(a: &MatArray) -> bool {
    match &a.data {
        MatData::McosProject { .. } | MatData::McosReference { .. } => true,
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
        let schema: &[&str] = if name == "function_handle_workspace" {
            &["any"]
        } else {
            crate::builtins::io::mat::strings::schema(name).ok_or_else(invalid)?
        };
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
        if matches!(name, "table" | "timetable") {
            resolve_string_columns(self.metadata, self.e, name, &mut fields, |index| {
                self.field(seen, index, true)
            })?;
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
}
fn resolve_string_columns(
    metadata: &[u8],
    e: Endian,
    name: &str,
    fields: &mut [MatArray],
    mut read: impl FnMut(usize) -> BuiltinResult<MatArray>,
) -> BuiltinResult<()> {
    let (data, height) = if name == "table" {
        let [data, _, height, ..] = fields else {
            return Err(invalid());
        };
        (data, height)
    } else {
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
        let data = field_names
            .iter()
            .position(|n| n == "data")
            .ok_or_else(invalid)?;
        let rows = field_names
            .iter()
            .position(|n| n == "numRows")
            .ok_or_else(invalid)?;
        let [data, height] = field_values
            .get_disjoint_mut([data, rows])
            .map_err(|_| invalid())?;
        (data, height)
    };
    let MatData::Cell { elements } = &mut data.data else {
        return Err(invalid());
    };
    let six = matches!(&height.data,MatData::Numeric{real:NumericStorage::F64(v),imag:None} if v.as_slice()==[6.]);
    for column in elements {
        // A six-row uint32 column is valid ordinary data. Do not
        // reinterpret it as an object on the basis of its prefix.
        if column.dims != [6, 1] {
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
        let indices = match properties(metadata, e, *id, *class, "string", &["any"], true) {
            Ok(indices) => indices,
            Err(_) if six => continue,
            Err(err) => return Err(err),
        };
        let [index] = indices.as_slice() else {
            return Err(invalid());
        };
        *column = read(*index)?;
    }
    Ok(())
}

// Resolve the row time axis independently of the table's data columns.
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
pub(crate) fn resolve_hdf_strings(
    name: &str,
    metadata: &[u8],
    fields: &mut [MatArray],
    mut read: impl FnMut(usize) -> Result<MatArray, String>,
) -> Result<(), String> {
    let load = |i| read(i).map_err(|e| load_error(format!("load: {e}")));
    if name == "dictionary" {
        resolve_dictionary_strings(metadata, Endian::Little, fields, load)
    } else {
        resolve_string_columns(metadata, Endian::Little, name, fields, load)
    }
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
    let property = MatArray {
        class: MatClass::Struct,
        dims: vec![1, 1],
        data: MatData::Struct {
            field_names: vec!["Amount".into()],
            field_values: vec![MatArray {
                class: MatClass::Logical,
                dims: vec![1, 1],
                data: MatData::Logical { data: vec![1] },
            }],
        },
    };
    let project = MatArray {
        class: MatClass::Object,
        dims: vec![1, 3],
        data: MatData::McosProject {
            name: "pkg.Item".into(),
            class: 0,
            objects: vec![1, 0, 1],
            payload: Some(std::sync::Arc::new(MatArray {
                class: MatClass::Cell,
                dims: vec![2, 1],
                data: MatData::Cell {
                    elements: vec![property.clone(), property],
                },
            })),
        },
    };
    assert_eq!(
        directory.marker(&project).unwrap(),
        [0xdd000000, 2, 1, 3, 3, 4, 3, 3]
    );
    let workspace = "function_handle_workspace";
    let (frame, frame_class) = directory
        .add(&MatData::McosProperties {
            name: workspace,
            fields: vec![project],
        })
        .unwrap();
    let mut m = directory.metadata().unwrap();
    let start = Endian::Little.read_u32(&m[16..20]) as usize + 24 * frame as usize;
    m[start + 20..start + 24].fill(0);
    assert_eq!(
        lookup(&m, Endian::Little, frame, frame_class, workspace).unwrap(),
        vec![4]
    );
    assert!(lookup(&m, Endian::Little, frame, map_class, workspace).is_err());
    assert_eq!(
        property_entries(&m, Endian::Little, 4, 3, "pkg.Item", true).unwrap(),
        vec![("Amount", 3)]
    );
    let verify = |m: &[u8]| properties(m, Endian::Little, id, class, "string", &["any"], true);
    assert_eq!(verify(&m).unwrap(), vec![0]);
    assert_eq!(
        lookup(&m, Endian::Little, map_id, map_class, "containers.Map").unwrap(),
        vec![1]
    );
    let reference = [0xdd000000, 2, 2, 1, 1, 2, 3];
    assert_eq!(
        project_reference("pkg.Item", &reference).unwrap().dims,
        [2, 1]
    );
    assert!(project_reference("pkg.Item", &reference[..6]).is_err());
    assert!(project_reference("pkg..Item", &reference).is_err());
    assert!(project_reference("pkg.Item", &[0xdd000000, 2, u32::MAX, u32::MAX, 1, 2]).is_err());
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
