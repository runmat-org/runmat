//! Decode bounded real parameters and the literal image-flatten shape.
use runmat_value::NumericStorage;

use super::super::protobuf::{ReadError, Wire, WireValue};
use super::proto::{set, shape, Float, Node};
use ReadError::{Invalid, Unsupported};

type Result<T> = std::result::Result<T, ReadError>;
pub(super) const MAX_TENSOR_BYTES: usize = 8 * 1024 * 1024;

/// Inspect only the exact two-word, local shape argument of a saved Reshape.
/// Integer tensors do not enter the serving-value evaluator.
pub(super) fn reshape_dimensions(node: &Node<'_>, dtype: u64) -> Result<[i64; 2]> {
    let words = integer_words(node, dtype, Some(2))?;
    Ok([words[0], words[1]])
}

/// The scalar axis Const of a ConcatV2.
pub(super) fn concat_axis(node: &Node<'_>, dtype: u64) -> Result<i64> {
    Ok(integer_words(node, dtype, None)?[0])
}

/// The integer words of a local int32/int64 Const: a rank-one tensor of
/// `length` words, or a scalar when `length` is None.
fn integer_words(node: &Node<'_>, dtype: u64, length: Option<usize>) -> Result<Vec<i64>> {
    let (field, width) = match dtype {
        3 => (7, 4),  // DT_INT32, int_val
        9 => (10, 8), // DT_INT64, int64_val
        _ => {
            return Err(Unsupported(
                "TensorFlow shape and axis operands must be int32 or int64",
            ))
        }
    };
    if node.op != "Const" || !node.inputs.is_empty() {
        return Err(Unsupported(
            "TensorFlow shape and axis operands must be local, dependency-free Consts",
        ));
    }
    node.check_attributes(&["dtype", "value"])?;
    if node
        .attribute("dtype", 6)?
        .map(WireValue::varint)
        .transpose()?
        != Some(dtype)
    {
        return Err(Invalid(
            "TensorFlow shape or axis Const dtype differs from its index type",
        ));
    }
    let bytes = node
        .attribute("value", 8)?
        .ok_or(Invalid("TensorFlow shape Const lacks a TensorProto"))?
        .bytes()?;
    if bytes.len() > 256 {
        return Err(Invalid("TensorFlow shape or axis Const exceeds its bound"));
    }
    let expected = length.unwrap_or(1);
    let (mut declared, mut dimensions, mut version, mut raw) = (None, None, None, None);
    let mut words = vec![0i64; expected];
    let mut count = 0;
    let mut wire = Wire::new(bytes);
    let mut push = |unsigned: u64| -> Result<()> {
        let word = unsigned as i64;
        if count == words.len() || (width == 4 && i32::try_from(word).is_err()) {
            return Err(Invalid("invalid TensorFlow shape or axis words"));
        }
        words[count] = word;
        count += 1;
        Ok(())
    };
    while let Some((tag, value)) = wire.next()? {
        match tag {
            1 => set(&mut declared, value.varint()?)?,
            2 => set(&mut dimensions, shape(value.bytes()?)?)?,
            3 => set(&mut version, value.varint()?)?,
            4 => set(&mut raw, value.bytes()?)?,
            tag if tag == field => {
                if let WireValue::Bytes(packed) = value {
                    let mut packed = Wire::new(packed);
                    while !packed.is_empty() {
                        push(packed.varint()?)?;
                    }
                } else {
                    push(value.varint()?)?;
                }
            }
            _ => {
                return Err(Invalid(
                    "unexpected field in TensorFlow shape or axis tensor",
                ))
            }
        }
    }
    let rank_matches = match length {
        Some(length) => dimensions.as_deref() == Some(&[Some(length)][..]),
        None => dimensions.as_deref().is_none_or(|dims| dims.is_empty()),
    };
    if declared != Some(dtype) || !rank_matches || version.unwrap_or(0) != 0 {
        return Err(Invalid(match length {
            Some(_) => "TensorFlow Reshape needs an exact rank-one shape tensor of length two",
            None => "TensorFlow ConcatV2 axis must be a scalar Const",
        }));
    }
    match raw {
        Some(raw) if count == 0 && raw.len() == expected * width => {
            for (slot, word) in words.iter_mut().zip(raw.chunks_exact(width)) {
                *slot = if width == 4 {
                    i64::from(i32::from_le_bytes(word.try_into().expect("four bytes")))
                } else {
                    i64::from_le_bytes(word.try_into().expect("eight bytes"))
                };
            }
        }
        None if count == expected => {}
        _ => {
            return Err(Invalid(
                "TensorFlow shape or axis Const has the wrong number of words",
            ))
        }
    }
    Ok(words)
}

pub(super) struct Constant {
    pub dims: Vec<usize>,
    pub dtype: Float,
    pub data: NumericStorage,
}

impl Constant {
    pub(super) fn from_node(node: &Node<'_>, bytes_left: &mut usize) -> Result<Self> {
        if node.op != "Const" || !node.inputs.is_empty() {
            return Err(Invalid("TensorFlow Const must have no input edges"));
        }
        let dtype = Float::decode(
            node.attribute("dtype", 6)?
                .ok_or(Invalid("Const has no dtype"))?,
        )?;
        let bytes = node
            .attribute("value", 8)?
            .ok_or(Invalid("Const has no TensorProto"))?
            .bytes()?;
        Self::decode(bytes, dtype, bytes_left)
    }

    fn decode(bytes: &[u8], dtype: Float, bytes_left: &mut usize) -> Result<Self> {
        let (mut declared, mut dims, mut version, mut raw) = (None, None, None, None);
        let mut wire = Wire::new(bytes);
        let mut has_fields = false;
        let field = match dtype {
            Float::Single => 5,
            Float::Double => 6,
        };
        while let Some((tag, value)) = wire.next()? {
            match tag {
                1 => set(&mut declared, Float::decode(value)?)?,
                2 => set(&mut dims, shape(value.bytes()?)?)?,
                3 => set(&mut version, value.varint()?)?,
                4 => set(&mut raw, value.bytes()?)?,
                tag if tag == field => has_fields = true,
                _ => {
                    return Err(Unsupported(
                        "TensorProto contains an unsupported value field",
                    ))
                }
            }
        }
        if declared != Some(dtype) || raw.is_some() && has_fields {
            return Err(Invalid("inconsistent TensorFlow constant encoding"));
        }
        if version.unwrap_or(0) != 0 {
            return Err(Unsupported("unknown TensorProto encoding version"));
        }
        let dims = dims
            .ok_or(Invalid("TensorFlow constant has no shape"))?
            .into_iter()
            .map(|extent| {
                extent.filter(|extent| *extent > 0).ok_or(Unsupported(
                    "TensorFlow constant needs known positive extents",
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        if let Some(raw) = raw {
            return Self::from_raw(dtype, dims, raw, bytes_left);
        }
        Self::decode_words(dtype, dims, bytes, None, field, bytes_left)
    }

    pub(super) fn from_raw(
        dtype: Float,
        dims: Vec<usize>,
        raw: &[u8],
        bytes_left: &mut usize,
    ) -> Result<Self> {
        Self::decode_words(dtype, dims, &[], Some(raw), 0, bytes_left)
    }

    fn decode_words(
        dtype: Float,
        dims: Vec<usize>,
        bytes: &[u8],
        raw: Option<&[u8]>,
        field: u64,
        bytes_left: &mut usize,
    ) -> Result<Self> {
        if dims.contains(&0) {
            return Err(Unsupported(
                "TensorFlow constant needs known positive extents",
            ));
        }
        let count = dims
            .iter()
            .try_fold(1usize, |count, extent| count.checked_mul(*extent))
            .ok_or(Invalid("TensorFlow constant count overflows"))?;
        let width = dtype.width();
        let size = count
            .checked_mul(width)
            .filter(|size| *size <= (*bytes_left).min(MAX_TENSOR_BYTES))
            .ok_or(Invalid(
                "TensorFlow constants exceed the admitted byte limit",
            ))?;
        if raw.is_some_and(|data| data.len() != size) {
            return Err(Invalid(
                "TensorFlow tensor_content byte extent disagrees with shape",
            ));
        }
        let data = match dtype {
            Float::Single => {
                NumericStorage::F32(words(bytes, raw, field, count, f32::from_le_bytes)?)
            }
            Float::Double => {
                NumericStorage::F64(words(bytes, raw, field, count, f64::from_le_bytes)?)
            }
        };
        *bytes_left -= size;
        Ok(Self { dims, dtype, data })
    }
}

fn words<const N: usize, T: Copy + Default>(
    bytes: &[u8],
    raw: Option<&[u8]>,
    field: u64,
    count: usize,
    decode: impl Fn([u8; N]) -> T,
) -> Result<Vec<T>> {
    let mut output = Vec::new();
    output
        .try_reserve_exact(count)
        .map_err(|_| Invalid("cannot allocate bounded TensorFlow constant"))?;
    let mut append = |data: &[u8]| -> Result<()> {
        let chunks = data.chunks_exact(N);
        if !chunks.remainder().is_empty() || chunks.len() > count - output.len() {
            return Err(Invalid("TensorFlow constant fields disagree with shape"));
        }
        output.extend(chunks.map(|chunk| decode(chunk.try_into().expect("exact chunks"))));
        Ok(())
    };
    if let Some(raw) = raw {
        append(raw)?;
    } else {
        let mut wire = Wire::new(bytes);
        while let Some((tag, value)) = wire.next()? {
            if tag == field {
                match value {
                    WireValue::Bytes(data) => append(data)?,
                    WireValue::Fixed32(data) if N == 4 => append(&data)?,
                    WireValue::Fixed64(data) if N == 8 => append(&data)?,
                    _ => return Err(Invalid("invalid TensorFlow typed value word")),
                }
            }
        }
        // TensorFlow's version-zero typed representation fills trailing
        // elements with the last value, or zero when the list is empty.
        let fill = output.last().copied().unwrap_or_default();
        output.resize(count, fill);
    }
    Ok(output)
}
