//! Large arrays stored beside a message instead of inside its text.
//!
//! The stored form of a list of values is a fixed marker, the values as JSON with their number,
//! character and sparse arrays left empty, and then those arrays as raw little-endian bytes in
//! the order in which the values name them. A message keeps a [`ValueRef`] that holds the length
//! and the SHA-256 of the stored form.
use std::io::{Read, Write};

use super::{
    artifact_object_value_id, GraphNode, InlineValue, PayloadGraph, ValuePayload, ValueRef,
    ValueRefKind,
};
use crate::Digest;

pub const STORED_VALUE_MEDIA_TYPE: &str = "application/vnd.runmat.stored-value";
pub const STORED_VALUE_SCHEMA: &str = "runmat-stored-value-v1";
/// An array of this size or more always leaves the message.
pub const STORED_ARRAY_BYTES: u64 = 64 * 1024;
/// When the rest of a message is still larger than [`MESSAGE_ARRAY_BYTES`], arrays from this size
/// on leave it too.
pub const STORED_SMALL_ARRAY_BYTES: u64 = 1024;
pub const MESSAGE_ARRAY_BYTES: u64 = 512 * 1024;

const MARKER: &[u8; 8] = b"RMVALUE1";

/// Keeps stored forms until every message that names them is finished.
pub trait StoredValueStore {
    /// Write one stored form and return its digest and length. Equal bytes may share one object.
    fn write(
        &self,
        encode: &mut dyn FnMut(&mut dyn Write) -> std::io::Result<()>,
    ) -> std::io::Result<(Digest, u64)>;
    /// Hand the bytes of one stored form to `decode`. The store checks length and digest.
    fn read(
        &self,
        digest: Digest,
        length: u64,
        decode: &mut dyn FnMut(&mut dyn Read) -> std::io::Result<()>,
    ) -> std::io::Result<()>;
}

pub fn is_stored_value(reference: &ValueRef) -> bool {
    reference.media_type == STORED_VALUE_MEDIA_TYPE && reference.value_schema == STORED_VALUE_SCHEMA
}

/// Write the stored form of `values`. The arrays are taken out while the text is written and put
/// back before this returns.
pub fn write_stored_values(
    values: &mut [ValuePayload],
    output: &mut dyn Write,
) -> std::io::Result<()> {
    let mut arrays = Vec::new();
    for value in values.iter_mut() {
        visit_inline(value, &mut |inline| {
            take_arrays(inline, &mut arrays);
            Ok(())
        })?;
    }
    let text = serde_json::to_vec(&values);
    let written = text.map_err(std::io::Error::from).and_then(|text| {
        output.write_all(MARKER)?;
        write_section(output, &text)?;
        for array in &arrays {
            match array {
                Array::Bytes(bytes) => write_section(output, bytes)?,
                Array::U64(items) => write_items(output, items, |item| item.to_le_bytes())?,
                Array::U16(items) => write_items(output, items, |item| item.to_le_bytes())?,
            }
        }
        Ok(())
    });
    let mut arrays = arrays.into_iter();
    for value in values.iter_mut() {
        visit_inline(value, &mut |inline| put_arrays(inline, &mut arrays))?;
    }
    written
}

/// Read values written by [`write_stored_values`]. All sections together hold at most
/// `maximum_bytes`.
pub fn read_stored_values(
    input: &mut dyn Read,
    maximum_bytes: u64,
) -> std::io::Result<Vec<ValuePayload>> {
    let mut marker = [0; MARKER.len()];
    input.read_exact(&mut marker)?;
    if &marker != MARKER {
        return Err(malformed("it does not begin with the expected marker"));
    }
    let mut remaining = maximum_bytes;
    let text = read_section(input, &mut remaining)?;
    let mut values: Vec<ValuePayload> = serde_json::from_slice(&text)?;
    drop(text);
    for value in &mut values {
        visit_inline(value, &mut |inline| {
            read_arrays(inline, input, &mut remaining)
        })?;
    }
    if input.read(&mut [0])? != 0 {
        return Err(malformed("bytes follow its last array"));
    }
    Ok(values)
}

/// Move the large arrays of one message into `store`.
pub fn store_large_arrays(
    values: &mut [ValuePayload],
    store: &dyn StoredValueStore,
) -> std::io::Result<()> {
    store_arrays(&mut values.iter_mut().collect::<Vec<_>>(), store)
}

/// Bring every stored array of one message back into it.
pub fn load_stored_arrays(
    values: &mut [ValuePayload],
    store: &dyn StoredValueStore,
) -> std::io::Result<()> {
    values
        .iter_mut()
        .try_for_each(|value| load_arrays(value, store))
}

/// The bytes that the stored arrays of `values` occupy once they are loaded.
pub fn stored_array_bytes<'a>(values: impl IntoIterator<Item = &'a ValuePayload>) -> u64 {
    values
        .into_iter()
        .flat_map(stored_references)
        .fold(0, |bytes, reference| {
            bytes.saturating_add(reference.encoded_length)
        })
}

impl PayloadGraph {
    pub fn store_large_arrays(&mut self, store: &dyn StoredValueStore) -> std::io::Result<()> {
        store_arrays(
            &mut self
                .nodes
                .iter_mut()
                .filter_map(|node| match node {
                    GraphNode::Leaf { value } => Some(value),
                    _ => None,
                })
                .collect::<Vec<_>>(),
            store,
        )
    }

    pub fn load_stored_arrays(&mut self, store: &dyn StoredValueStore) -> std::io::Result<()> {
        self.nodes.iter_mut().try_for_each(|node| match node {
            GraphNode::Leaf { value } => load_arrays(value, store),
            _ => Ok(()),
        })
    }

    pub fn stored_array_bytes(&self) -> u64 {
        stored_array_bytes(self.nodes.iter().filter_map(|node| match node {
            GraphNode::Leaf { value } => Some(value),
            _ => None,
        }))
    }
}

/// Every stored array that `value` names.
pub fn stored_references(value: &ValuePayload) -> Vec<&ValueRef> {
    fn visit<'a>(value: &'a ValuePayload, found: &mut Vec<&'a ValueRef>) {
        match value {
            ValuePayload::Object(reference) if is_stored_value(reference) => found.push(reference),
            ValuePayload::Inline(inline) => match inline.as_ref() {
                InlineValue::Cell { values, .. } => values.iter().for_each(|v| visit(v, found)),
                InlineValue::Struct(fields) | InlineValue::DurableOrderedStruct(fields) => {
                    fields.iter().for_each(|field| visit(&field.value, found))
                }
                InlineValue::Symbolic(data) | InlineValue::ImmutableValueClass(data) => data
                    .fields
                    .iter()
                    .for_each(|field| visit(&field.value, found)),
                InlineValue::Callable(callable) => {
                    callable.captures.iter().for_each(|v| visit(v, found))
                }
                _ => {}
            },
            _ => {}
        }
    }
    let mut found = Vec::new();
    visit(value, &mut found);
    found
}

fn store_arrays(
    values: &mut [&mut ValuePayload],
    store: &dyn StoredValueStore,
) -> std::io::Result<()> {
    for minimum in [STORED_ARRAY_BYTES, STORED_SMALL_ARRAY_BYTES] {
        let mut kept = 0u64;
        for value in values.iter_mut() {
            visit_payloads(value, &mut |payload| {
                let ValuePayload::Inline(inline) = payload else {
                    return Ok(());
                };
                let bytes = array_bytes(inline);
                if bytes < minimum {
                    kept = kept.saturating_add(bytes);
                    return Ok(());
                }
                let (digest, length) = store.write(&mut |output| {
                    write_stored_values(std::slice::from_mut(&mut *payload), output)
                })?;
                *payload = ValuePayload::Object(Box::new(reference(digest, length)));
                Ok(())
            })?;
        }
        if kept <= MESSAGE_ARRAY_BYTES {
            break;
        }
    }
    Ok(())
}

fn reference(digest: Digest, length: u64) -> ValueRef {
    let encryption_context = Digest::sha256([]);
    let authorization_scope = "local-run";
    ValueRef {
        schema_version: crate::schema::VALUE_PAYLOAD_SCHEMA_VERSION,
        id: artifact_object_value_id(digest, encryption_context, authorization_scope),
        logical_digest: digest,
        encoded_length: length,
        media_type: STORED_VALUE_MEDIA_TYPE.into(),
        value_schema: STORED_VALUE_SCHEMA.into(),
        encryption_context,
        kind: ValueRefKind::BroadcastObject,
        authorization_scope: authorization_scope.into(),
        resident_fence: None,
    }
}

fn load_arrays(value: &mut ValuePayload, store: &dyn StoredValueStore) -> std::io::Result<()> {
    visit_payloads(value, &mut |payload| {
        let ValuePayload::Object(reference) = payload else {
            return Ok(());
        };
        if !is_stored_value(reference) {
            return Ok(());
        }
        let length = reference.encoded_length;
        let mut loaded = Vec::new();
        store.read(reference.logical_digest, length, &mut |input| {
            loaded = read_stored_values(input, length)?;
            Ok(())
        })?;
        match (loaded.pop(), loaded.is_empty()) {
            (Some(value @ ValuePayload::Inline(_)), true) => *payload = value,
            _ => return Err(malformed("it does not hold exactly one value")),
        }
        Ok(())
    })
}

/// Visit every payload, children before the container that holds them.
fn visit_payloads(
    value: &mut ValuePayload,
    visitor: &mut dyn FnMut(&mut ValuePayload) -> std::io::Result<()>,
) -> std::io::Result<()> {
    if let ValuePayload::Inline(inline) = value {
        match inline.as_mut() {
            InlineValue::Cell { values, .. } => {
                for value in values {
                    visit_payloads(value, visitor)?;
                }
            }
            InlineValue::Struct(fields) | InlineValue::DurableOrderedStruct(fields) => {
                for field in fields {
                    visit_payloads(&mut field.value, visitor)?;
                }
            }
            InlineValue::Symbolic(data) | InlineValue::ImmutableValueClass(data) => {
                for field in &mut data.fields {
                    visit_payloads(&mut field.value, visitor)?;
                }
            }
            InlineValue::Callable(callable) => {
                for value in &mut callable.captures {
                    visit_payloads(value, visitor)?;
                }
            }
            _ => {}
        }
    }
    visitor(value)
}

fn visit_inline(
    value: &mut ValuePayload,
    visitor: &mut dyn FnMut(&mut InlineValue) -> std::io::Result<()>,
) -> std::io::Result<()> {
    visit_payloads(value, &mut |payload| match payload {
        ValuePayload::Inline(inline) => visitor(inline),
        _ => Ok(()),
    })
}

/// The array bytes that `value` itself holds, without its children.
fn array_bytes(value: &InlineValue) -> u64 {
    let bytes = match value {
        InlineValue::Dense(dense) => dense.little_endian_data.len(),
        InlineValue::Sparse(sparse) => sparse
            .little_endian_data
            .len()
            .saturating_add((sparse.column_offsets.len() + sparse.row_indices.len()) * 8),
        InlineValue::Char { code_units, .. } => code_units.len() * 2,
        InlineValue::String(text) => text.as_str().map_or(0, str::len),
        InlineValue::StringArray { values, .. } => values
            .iter()
            .map(|text| text.as_str().map_or(0, str::len) + 8)
            .sum(),
        _ => 0,
    };
    bytes as u64
}

enum Array {
    Bytes(Vec<u8>),
    U64(Vec<u64>),
    U16(Vec<u16>),
}

fn take_arrays(value: &mut InlineValue, arrays: &mut Vec<Array>) {
    match value {
        InlineValue::Dense(dense) => {
            arrays.push(Array::Bytes(std::mem::take(&mut dense.little_endian_data)))
        }
        InlineValue::Sparse(sparse) => arrays.extend([
            Array::U64(std::mem::take(&mut sparse.column_offsets)),
            Array::U64(std::mem::take(&mut sparse.row_indices)),
            Array::Bytes(std::mem::take(&mut sparse.little_endian_data)),
        ]),
        InlineValue::Char { code_units, .. } => arrays.push(Array::U16(std::mem::take(code_units))),
        _ => {}
    }
}

fn put_arrays(
    value: &mut InlineValue,
    arrays: &mut dyn Iterator<Item = Array>,
) -> std::io::Result<()> {
    let mut next = || {
        arrays
            .next()
            .ok_or_else(|| malformed("an array is missing"))
    };
    match value {
        InlineValue::Dense(dense) => {
            if let Array::Bytes(bytes) = next()? {
                dense.little_endian_data = bytes;
            }
        }
        InlineValue::Sparse(sparse) => {
            if let (Array::U64(offsets), Array::U64(rows), Array::Bytes(bytes)) =
                (next()?, next()?, next()?)
            {
                sparse.column_offsets = offsets;
                sparse.row_indices = rows;
                sparse.little_endian_data = bytes;
            }
        }
        InlineValue::Char { code_units, .. } => {
            if let Array::U16(units) = next()? {
                *code_units = units;
            }
        }
        _ => {}
    }
    Ok(())
}

fn read_arrays(
    value: &mut InlineValue,
    input: &mut dyn Read,
    remaining: &mut u64,
) -> std::io::Result<()> {
    match value {
        InlineValue::Dense(dense) => dense.little_endian_data = read_section(input, remaining)?,
        InlineValue::Sparse(sparse) => {
            sparse.column_offsets = read_items(input, remaining, u64::from_le_bytes)?;
            sparse.row_indices = read_items(input, remaining, u64::from_le_bytes)?;
            sparse.little_endian_data = read_section(input, remaining)?;
        }
        InlineValue::Char { code_units, .. } => {
            *code_units = read_items(input, remaining, u16::from_le_bytes)?
        }
        _ => {}
    }
    Ok(())
}

fn write_section(output: &mut dyn Write, bytes: &[u8]) -> std::io::Result<()> {
    output.write_all(&(bytes.len() as u64).to_le_bytes())?;
    output.write_all(bytes)
}

fn write_items<T: Copy, const N: usize>(
    output: &mut dyn Write,
    items: &[T],
    encode: impl Fn(T) -> [u8; N],
) -> std::io::Result<()> {
    output.write_all(&((items.len() * N) as u64).to_le_bytes())?;
    let mut block = Vec::with_capacity(8192 * N);
    for items in items.chunks(8192) {
        block.clear();
        items.iter().for_each(|item| block.extend(encode(*item)));
        output.write_all(&block)?;
    }
    Ok(())
}

fn read_section(input: &mut dyn Read, remaining: &mut u64) -> std::io::Result<Vec<u8>> {
    let mut length = [0; 8];
    input.read_exact(&mut length)?;
    let length = u64::from_le_bytes(length);
    *remaining = remaining
        .checked_sub(length)
        .ok_or_else(|| malformed("an array is longer than the stored value"))?;
    let capacity = usize::try_from(length)
        .map_err(|_| malformed("an array does not fit in this computer's address space"))?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(capacity)
        .map_err(|error| std::io::Error::new(std::io::ErrorKind::OutOfMemory, error))?;
    if input.take(length).read_to_end(&mut bytes)? != capacity {
        return Err(malformed("it ends inside an array"));
    }
    Ok(bytes)
}

fn read_items<T, const N: usize>(
    input: &mut dyn Read,
    remaining: &mut u64,
    decode: impl Fn([u8; N]) -> T,
) -> std::io::Result<Vec<T>> {
    let bytes = read_section(input, remaining)?;
    let items = bytes.chunks_exact(N);
    if !items.remainder().is_empty() {
        return Err(malformed("an array ends inside a number"));
    }
    Ok(items
        .map(|item| decode(item.try_into().expect("chunk of the exact width")))
        .collect())
}

fn malformed(reason: &str) -> std::io::Error {
    std::io::Error::new(
        std::io::ErrorKind::InvalidData,
        format!("a stored value is damaged: {reason}"),
    )
}

#[cfg(test)]
mod tests;
