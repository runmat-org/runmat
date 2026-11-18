//! Bounded decoder for inline ONNX ModelProto files. Reading the graph
//! never interprets file paths, resolves external tensors, or executes nodes.

use super::{ONNX_DOUBLE, ONNX_FLOAT};
use runmat_value::NumericStorage;
use std::collections::BTreeMap;

pub(super) const MODEL_BYTES: usize = 64 * 1024 * 1024;
const MAX_NODES: usize = 4_096;
const MAX_INITIALIZERS: usize = 8_192;
const MAX_IO: usize = 64;
const MAX_RANK: usize = 8;
const MAX_NAME: usize = 1_024;

#[derive(Debug)]
pub(super) enum ReadError {
    Invalid(&'static str),
    Unsupported(&'static str),
}

use ReadError::{Invalid, Unsupported};
type Result<T> = std::result::Result<T, ReadError>;

#[derive(Debug)]
pub(super) struct Graph<'a> {
    pub opset: i64,
    pub nodes: Vec<Node<'a>>,
    pub initializers: BTreeMap<&'a str, Initializer>,
    pub inputs: Vec<ValueInfo<'a>>,
    pub outputs: Vec<ValueInfo<'a>>,
}

#[derive(Debug)]
pub(super) struct Node<'a> {
    pub name: &'a str,
    pub op: &'a str,
    pub inputs: Vec<&'a str>,
    pub outputs: Vec<&'a str>,
    pub attributes: BTreeMap<&'a str, Attribute<'a>>,
}

#[derive(Clone, Copy, Debug)]
pub(super) enum Attribute<'a> {
    Number(f32),
    Integer(i64),
    Tensor(&'a [u8]),
}

#[derive(Debug)]
pub(super) struct Initializer {
    pub dims: Vec<usize>,
    pub data: NumericStorage,
}

#[derive(Debug)]
pub(super) struct ValueInfo<'a> {
    pub name: &'a str,
    pub dtype: u64,
    pub dims: Vec<Option<usize>>,
}

#[derive(Clone, Copy)]
enum WireValue<'a> {
    Varint(u64),
    Bytes(&'a [u8]),
    Fixed32([u8; 4]),
    Fixed64([u8; 8]),
}

impl<'a> WireValue<'a> {
    fn varint(self) -> Result<u64> {
        match self {
            Self::Varint(n) => Ok(n),
            _ => Err(Invalid("expected a protobuf integer")),
        }
    }

    fn bytes(self) -> Result<&'a [u8]> {
        match self {
            Self::Bytes(bytes) => Ok(bytes),
            _ => Err(Invalid("expected a protobuf byte field")),
        }
    }

    fn text(self) -> Result<&'a str> {
        let bytes = self.bytes()?;
        if bytes.len() > MAX_NAME || bytes.contains(&0) {
            return Err(Invalid("ONNX name is too long or contains NUL"));
        }
        std::str::from_utf8(bytes).map_err(|_| Invalid("ONNX name is not UTF-8"))
    }
}

struct Wire<'a>(&'a [u8]);

impl<'a> Wire<'a> {
    fn take(&mut self, count: usize) -> Result<&'a [u8]> {
        let (head, tail) = self
            .0
            .split_at_checked(count)
            .ok_or(Invalid("truncated protobuf field"))?;
        self.0 = tail;
        Ok(head)
    }

    fn varint(&mut self) -> Result<u64> {
        let mut value = 0u64;
        for shift in (0..=63).step_by(7) {
            let byte = self.take(1)?[0];
            if shift == 63 && byte > 1 {
                return Err(Invalid("protobuf integer overflow"));
            }
            value |= u64::from(byte & 0x7f) << shift;
            if byte < 0x80 {
                return Ok(value);
            }
        }
        Err(Invalid("unterminated protobuf integer"))
    }

    fn next(&mut self) -> Result<Option<(u64, WireValue<'a>)>> {
        if self.0.is_empty() {
            return Ok(None);
        }
        let key = self.varint()?;
        let tag = key >> 3;
        if tag == 0 || tag >= 1 << 29 {
            return Err(Invalid("invalid protobuf field number"));
        }
        let value = match key & 7 {
            0 => WireValue::Varint(self.varint()?),
            1 => WireValue::Fixed64(self.take(8)?.try_into().expect("fixed width")),
            2 => {
                let length = usize::try_from(self.varint()?)
                    .map_err(|_| Invalid("protobuf size overflow"))?;
                WireValue::Bytes(self.take(length)?)
            }
            5 => WireValue::Fixed32(self.take(4)?.try_into().expect("fixed width")),
            _ => return Err(Invalid("unsupported protobuf wire type")),
        };
        Ok(Some((tag, value)))
    }
}

fn unique<T>(field: &mut Option<T>, value: T) -> Result<()> {
    if field.is_some() {
        return Err(Invalid("duplicate ONNX singular field"));
    }
    *field = Some(value);
    Ok(())
}

fn push<T>(items: &mut Vec<T>, value: T, limit: usize) -> Result<()> {
    if items.len() == limit {
        return Err(Invalid("ONNX field count exceeds reader limit"));
    }
    items.push(value);
    Ok(())
}

fn name(text: Option<&str>) -> Result<&str> {
    text.filter(|text| !text.is_empty())
        .ok_or(Invalid("missing ONNX name"))
}

pub(super) fn model(bytes: &[u8]) -> Result<Graph<'_>> {
    if bytes.is_empty() || bytes.len() > MODEL_BYTES {
        return Err(Invalid("ONNX file is empty or exceeds the reader limit"));
    }
    let mut wire = Wire(bytes);
    let (mut ir, mut graph, mut opset) = (None, None, None);
    while let Some((tag, value)) = wire.next()? {
        match tag {
            1 => unique(&mut ir, value.varint()?)?,
            7 => unique(&mut graph, value.bytes()?)?,
            8 => unique(&mut opset, standard_opset(value.bytes()?)?)?,
            2..=6 | 14 => {}
            _ => {
                return Err(Unsupported(
                    "ONNX model uses unsupported metadata, local functions, or training graphs",
                ))
            }
        }
    }
    // Version 10 also admits RunMat's existing exporter output. Only the
    // model/graph/tensor fields explicitly listed here are interpreted.
    if !matches!(ir, Some(3..=10)) {
        return Err(Unsupported("supported ONNX IR versions are 3 through 10"));
    }
    let opset = opset.ok_or(Invalid("missing ONNX opset"))?;
    if !(6..=20).contains(&opset) {
        return Err(Unsupported("supported ONNX operator sets are 6 through 20"));
    }
    graph_proto(graph.ok_or(Invalid("missing ONNX graph"))?, opset)
}

fn standard_opset(bytes: &[u8]) -> Result<i64> {
    let mut wire = Wire(bytes);
    let (mut domain, mut version) = (None, None);
    while let Some((tag, value)) = wire.next()? {
        match tag {
            1 => unique(&mut domain, value.text()?)?,
            2 => unique(&mut version, value.varint()? as i64)?,
            _ => return Err(Unsupported("unknown ONNX opset field")),
        }
    }
    if !matches!(domain, None | Some("" | "ai.onnx")) {
        return Err(Unsupported("nonstandard ONNX domains are unsupported"));
    }
    version.ok_or(Invalid("missing ONNX opset version"))
}

fn graph_proto(bytes: &[u8], opset: i64) -> Result<Graph<'_>> {
    let mut graph = Graph {
        opset,
        nodes: Vec::new(),
        initializers: BTreeMap::new(),
        inputs: Vec::new(),
        outputs: Vec::new(),
    };
    let mut wire = Wire(bytes);
    while let Some((tag, value)) = wire.next()? {
        match tag {
            1 => push(&mut graph.nodes, node_proto(value.bytes()?)?, MAX_NODES)?,
            5 => {
                if graph.initializers.len() == MAX_INITIALIZERS {
                    return Err(Invalid("ONNX initializer count exceeds reader limit"));
                }
                let (key, tensor) = tensor_proto(value.bytes()?)?;
                if graph.initializers.insert(name(key)?, tensor).is_some() {
                    return Err(Invalid("duplicate ONNX initializer name"));
                }
            }
            11 => push(&mut graph.inputs, value_info(value.bytes()?)?, MAX_IO)?,
            12 => push(&mut graph.outputs, value_info(value.bytes()?)?, MAX_IO)?,
            2 | 10 | 13 | 16 => {}
            _ => {
                return Err(Unsupported(
                    "ONNX graph uses sparse, quantized, or unknown graph fields",
                ))
            }
        }
    }
    Ok(graph)
}

fn node_proto(bytes: &[u8]) -> Result<Node<'_>> {
    let mut wire = Wire(bytes);
    let (mut name_field, mut op, mut domain) = (None, None, None);
    let (mut inputs, mut outputs, mut attributes) = (Vec::new(), Vec::new(), BTreeMap::new());
    while let Some((tag, value)) = wire.next()? {
        match tag {
            1 => push(&mut inputs, value.text()?, MAX_IO)?,
            2 => push(&mut outputs, value.text()?, MAX_IO)?,
            3 => unique(&mut name_field, value.text()?)?,
            4 => unique(&mut op, value.text()?)?,
            5 => {
                if attributes.len() >= 32 {
                    return Err(Invalid("ONNX node attribute count exceeds reader limit"));
                }
                let (key, value) = attribute(value.bytes()?)?;
                if attributes.insert(key, value).is_some() {
                    return Err(Invalid("duplicate ONNX node attribute"));
                }
            }
            7 => unique(&mut domain, value.text()?)?,
            6 | 9 => {}
            _ => return Err(Unsupported("ONNX node uses unsupported fields")),
        }
    }
    if !matches!(domain, None | Some("" | "ai.onnx")) {
        return Err(Unsupported("nonstandard ONNX node domain"));
    }
    Ok(Node {
        name: name_field.unwrap_or(""),
        op: name(op)?,
        inputs,
        outputs,
        attributes,
    })
}

fn attribute(bytes: &[u8]) -> Result<(&str, Attribute<'_>)> {
    let mut wire = Wire(bytes);
    let (mut key, mut payload, mut kind) = (None, None, None);
    while let Some((tag, value)) = wire.next()? {
        match (tag, value) {
            (1, value) => unique(&mut key, value.text()?)?,
            (2, WireValue::Fixed32(bytes)) => {
                unique(&mut payload, Attribute::Number(f32::from_le_bytes(bytes)))?
            }
            (3, WireValue::Varint(n)) => unique(&mut payload, Attribute::Integer(n as i64))?,
            (5, WireValue::Bytes(bytes)) => unique(&mut payload, Attribute::Tensor(bytes))?,
            (20, value) => unique(&mut kind, value.varint()?)?,
            (13, _) => {}
            _ => return Err(Unsupported("unsupported ONNX node attribute encoding")),
        }
    }
    let value = payload.ok_or(Invalid("missing ONNX attribute value"))?;
    if !matches!(
        (kind, value),
        (Some(1), Attribute::Number(_))
            | (Some(2), Attribute::Integer(_))
            | (Some(4), Attribute::Tensor(_))
    ) {
        return Err(Invalid("ONNX attribute type does not match its value"));
    }
    Ok((name(key)?, value))
}

fn dimension(value: u64) -> Result<usize> {
    let extent = usize::try_from(value).map_err(|_| Invalid("ONNX dimension overflow"))?;
    if extent > isize::MAX as usize {
        return Err(Invalid(
            "ONNX dimension must be nonnegative and addressable",
        ));
    }
    Ok(extent)
}

fn value_info(bytes: &[u8]) -> Result<ValueInfo<'_>> {
    let mut wire = Wire(bytes);
    let (mut key, mut ty) = (None, None);
    while let Some((tag, value)) = wire.next()? {
        match tag {
            1 => unique(&mut key, value.text()?)?,
            2 => unique(&mut ty, value.bytes()?)?,
            3 | 4 => {}
            _ => return Err(Unsupported("unknown ONNX value metadata")),
        }
    }
    let mut wire = Wire(ty.ok_or(Invalid("ONNX graph input or output has no type"))?);
    let mut tensor = None;
    while let Some((tag, value)) = wire.next()? {
        match tag {
            1 => unique(&mut tensor, value.bytes()?)?,
            6 => {}
            _ => {
                return Err(Unsupported(
                    "only dense ONNX input and output tensor types are supported",
                ))
            }
        }
    }
    let mut wire = Wire(tensor.ok_or(Invalid("ONNX tensor type is missing"))?);
    let (mut dtype, mut shape) = (None, None);
    while let Some((tag, value)) = wire.next()? {
        match tag {
            1 => unique(&mut dtype, value.varint()?)?,
            2 => unique(&mut shape, value.bytes()?)?,
            _ => return Err(Unsupported("unknown ONNX tensor type fields")),
        }
    }
    let mut dims = Vec::new();
    let mut wire = Wire(shape.ok_or(Unsupported("ONNX tensor rank must be known"))?);
    while let Some((tag, value)) = wire.next()? {
        if tag != 1 {
            return Err(Unsupported("unknown ONNX shape fields"));
        }
        let mut wire = Wire(value.bytes()?);
        let mut extent = None;
        while let Some((tag, value)) = wire.next()? {
            match tag {
                1 => unique(&mut extent, Some(dimension(value.varint()?)?))?,
                2 => {
                    value.text()?;
                    unique(&mut extent, None)?;
                }
                3 => {}
                _ => return Err(Unsupported("unknown ONNX dimension fields")),
            }
        }
        push(&mut dims, extent.flatten(), MAX_RANK)?;
    }
    Ok(ValueInfo {
        name: name(key)?,
        dtype: dtype.ok_or(Invalid("ONNX tensor type is missing its element type"))?,
        dims,
    })
}

pub(super) fn constant_tensor(bytes: &[u8]) -> Result<Initializer> {
    tensor_proto(bytes).map(|(_, tensor)| tensor)
}

fn tensor_proto(bytes: &[u8]) -> Result<(Option<&str>, Initializer)> {
    let mut wire = Wire(bytes);
    let (mut key, mut dtype, mut raw, mut location) = (None, None, None, None);
    let (mut dims, mut singles, mut doubles): (Vec<usize>, Vec<u8>, Vec<u8>) = Default::default();
    while let Some((tag, value)) = wire.next()? {
        match (tag, value) {
            (1, WireValue::Varint(size)) => push(&mut dims, dimension(size)?, MAX_RANK)?,
            (1, WireValue::Bytes(packed)) => {
                let mut packed = Wire(packed);
                while !packed.0.is_empty() {
                    push(&mut dims, dimension(packed.varint()?)?, MAX_RANK)?;
                }
            }
            (2, value) => unique(
                &mut dtype,
                i32::try_from(value.varint()?)
                    .map_err(|_| Invalid("ONNX tensor element type overflows"))?,
            )?,
            (4, WireValue::Fixed32(value)) => singles.extend_from_slice(&value),
            (4, WireValue::Bytes(values)) if values.len().is_multiple_of(4) => {
                singles.extend_from_slice(values)
            }
            (8, value) => unique(&mut key, value.text()?)?,
            (9, value) => unique(&mut raw, value.bytes()?)?,
            (10, WireValue::Fixed64(value)) => doubles.extend_from_slice(&value),
            (10, WireValue::Bytes(values)) if values.len().is_multiple_of(8) => {
                doubles.extend_from_slice(values)
            }
            (14, value) => unique(&mut location, value.varint()?)?,
            (12 | 16, _) => {}
            (13, _) => return Err(Unsupported("external ONNX tensor data is unsupported")),
            _ => {
                return Err(Unsupported(
                    "only inline FLOAT and DOUBLE ONNX tensor data are supported",
                ))
            }
        }
    }
    if !matches!(location, None | Some(0)) {
        return Err(Unsupported("external ONNX tensor data is unsupported"));
    }
    let elements = dims
        .iter()
        .try_fold(1usize, |count, &extent| count.checked_mul(extent))
        .ok_or(Invalid("ONNX tensor shape overflows"))?;
    let valid = |payload: &[u8], width| elements.checked_mul(width) == Some(payload.len());
    let data = match dtype {
        Some(ONNX_FLOAT) if doubles.is_empty() && (raw.is_none() || singles.is_empty()) => {
            let data = raw.unwrap_or(&singles);
            if !valid(data, 4) {
                return Err(Invalid("ONNX FLOAT tensor bytes do not match its shape"));
            }
            NumericStorage::F32(
                data.chunks_exact(4)
                    .map(|entry| f32::from_le_bytes(entry.try_into().expect("fixed width")))
                    .collect(),
            )
        }
        Some(ONNX_DOUBLE) if singles.is_empty() && (raw.is_none() || doubles.is_empty()) => {
            let data = raw.unwrap_or(&doubles);
            if !valid(data, 8) {
                return Err(Invalid("ONNX DOUBLE tensor bytes do not match its shape"));
            }
            NumericStorage::F64(
                data.chunks_exact(8)
                    .map(|entry| f64::from_le_bytes(entry.try_into().expect("fixed width")))
                    .collect(),
            )
        }
        _ => {
            return Err(Unsupported(
                "unsupported ONNX initializer class or mixed encodings",
            ))
        }
    };
    Ok((key, Initializer { dims, data }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_packed_single_initializer_and_rejects_inconsistent_inline_length() {
        // dims [2], FLOAT, name "w", packed float_data [1.0, -2.0].
        let encoded = [
            0x0a, 1, 2, 0x10, 1, 0x42, 1, b'w', 0x22, 8, 0, 0, 128, 63, 0, 0, 0, 192,
        ];
        let (key, tensor) = tensor_proto(&encoded).unwrap();
        assert_eq!(key, Some("w"));
        assert_eq!(tensor.dims, [2]);
        assert_eq!(tensor.data, NumericStorage::F32(vec![1.0, -2.0]));
        let mut wrong_shape = encoded;
        wrong_shape[2] = 3;
        assert!(matches!(tensor_proto(&wrong_shape), Err(Invalid(_))));
    }

    #[test]
    fn refuses_external_locations_and_reports_truncated_model_fields() {
        let external = [0x42, 1, b'w', 0x10, 1, 0x70, 1];
        assert!(matches!(tensor_proto(&external), Err(Unsupported(_))));
        let truncated = [8, 9, 58, 4, 1, 2];
        assert!(matches!(model(&truncated), Err(Invalid(_))));
    }

    #[test]
    fn tensor_attribute_accepts_anonymous_inline_values() {
        let encoded = [
            0x0a, 5, b'v', b'a', b'l', b'u', b'e', 0x2a, 8, 0x10, 1, 0x4a, 4, 0, 0, 128, 63, 0xa0,
            1, 4,
        ];
        let ("value", Attribute::Tensor(tensor)) = attribute(&encoded).unwrap() else {
            panic!("expected inline tensor attribute");
        };
        let tensor = constant_tensor(tensor).unwrap();
        assert!(tensor.dims.is_empty());
        assert_eq!(tensor.data, NumericStorage::F32(vec![1.0]));
    }
}
