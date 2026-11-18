//! Caffe 1.0 V2 parameter records. Admission does not interpret topology,
//! load extra files, materialize tensors, or publish a toolbox object.

use super::{MAX_IDENTIFIER_BYTES, MAX_LAYERS};
use crate::builtins::deep_learning::model::protobuf::{ReadError, Wire, WireValue};
use std::collections::BTreeMap;
use ReadError::{Invalid, Unsupported};

type Result<T> = std::result::Result<T, ReadError>;
pub(super) const MAX_CHECKPOINT_BYTES: usize = 64 * 1024 * 1024;
const MAX_BLOBS_PER_LAYER: usize = 16;
const MAX_BLOB_RANK: usize = 8;

#[derive(Debug)]
pub(super) struct Checkpoint<'a> {
    layers: BTreeMap<&'a str, LayerParameters<'a>>,
}

#[derive(Debug)]
struct LayerParameters<'a> {
    kind: &'a str,
    blobs: Vec<Blob<'a>>,
}

#[derive(Debug)]
struct Blob<'a> {
    shape: Vec<usize>,
    data: Words<'a>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Words<'a> {
    Single(&'a [u8]),
    Double(&'a [u8]),
}

impl Words<'_> {
    fn byte_count(self) -> usize {
        match self {
            Self::Single(bytes) | Self::Double(bytes) => bytes.len(),
        }
    }

    fn word_size(self) -> usize {
        match self {
            Self::Single(_) => 4,
            Self::Double(_) => 8,
        }
    }
}

pub(super) fn checkpoint(bytes: &[u8]) -> Result<Checkpoint<'_>> {
    if bytes.is_empty() || bytes.len() > MAX_CHECKPOINT_BYTES {
        return Err(Invalid(
            "Caffe checkpoint is empty or exceeds the reader limit",
        ));
    }
    let mut wire = Wire::new(bytes);
    let mut layers = BTreeMap::new();
    while let Some((tag, value)) = wire.next()? {
        match tag {
            100 => {
                if layers.len() == MAX_LAYERS {
                    return Err(Invalid("Caffe layer count exceeds the reader limit"));
                }
                let (name, parameters) = layer(value.bytes()?)?;
                if layers.insert(name, parameters).is_some() {
                    return Err(Invalid("duplicate Caffe checkpoint layer name"));
                }
            }
            2 => return Err(Unsupported("Caffe V1 checkpoint layers are unsupported")),
            // These fields belong to architecture/training metadata. The
            // public importer must get its deployment graph from prototxt.
            1 | 3 | 6 | 8 => {
                value.bytes()?;
            }
            4 => {
                if !matches!(value, WireValue::Bytes(_) | WireValue::Varint(_)) {
                    return Err(Invalid("invalid Caffe input dimension wire type"));
                }
            }
            5 | 7 => {
                value.varint()?;
            }
            _ => return Err(Unsupported("unknown Caffe NetParameter field")),
        }
    }
    if layers.is_empty() {
        return Err(Invalid("Caffe checkpoint contains no V2 layer records"));
    }
    Ok(Checkpoint { layers })
}

fn layer(bytes: &[u8]) -> Result<(&str, LayerParameters<'_>)> {
    let mut wire = Wire::new(bytes);
    let (mut name, mut kind) = (None, None);
    let mut blobs = Vec::new();
    while let Some((tag, value)) = wire.next()? {
        match tag {
            1 => unique(&mut name, identifier(value)?)?,
            2 => unique(&mut kind, identifier(value)?)?,
            7 => {
                if blobs.len() == MAX_BLOBS_PER_LAYER {
                    return Err(Invalid("Caffe blob count exceeds the reader limit"));
                }
                blobs.push(blob(value.bytes()?)?);
            }
            // Learnable records are keyed by layer name. Connection/phase
            // semantics are not taken from these copies of the layer spec.
            3 | 4 | 6 | 8 | 9 | 100.. => {
                value.bytes()?;
            }
            5 => {
                if !matches!(value, WireValue::Fixed32(_) | WireValue::Bytes(_)) {
                    return Err(Invalid("invalid Caffe loss weight wire type"));
                }
            }
            10 => {
                value.varint()?;
            }
            11 => {
                if !matches!(value, WireValue::Varint(_) | WireValue::Bytes(_)) {
                    return Err(Invalid("invalid Caffe propagate_down wire type"));
                }
            }
            _ => return Err(Unsupported("unknown Caffe LayerParameter field")),
        }
    }
    Ok((
        name.ok_or(Invalid("Caffe checkpoint layer has no name"))?,
        LayerParameters {
            kind: kind.ok_or(Invalid("Caffe checkpoint layer has no type"))?,
            blobs,
        },
    ))
}

fn blob(bytes: &[u8]) -> Result<Blob<'_>> {
    let mut wire = Wire::new(bytes);
    let (mut shape, mut data) = (None, None);
    while let Some((tag, value)) = wire.next()? {
        match tag {
            1..=4 => {
                return Err(Unsupported(
                    "legacy Caffe BlobProto dimensions are unsupported",
                ))
            }
            5 | 8 => {
                let WireValue::Bytes(bytes) = value else {
                    return Err(Unsupported("unpacked Caffe parameter data is unsupported"));
                };
                let words = if tag == 5 {
                    Words::Single(bytes)
                } else {
                    Words::Double(bytes)
                };
                unique(&mut data, words)?;
            }
            6 | 9 => {
                // Gradients are not imported as weights. Require the expected
                // wire kind without retaining the payload.
                if !matches!(
                    (tag, value),
                    (6, WireValue::Fixed32(_) | WireValue::Bytes(_))
                        | (9, WireValue::Fixed64(_) | WireValue::Bytes(_))
                ) {
                    return Err(Invalid("invalid Caffe gradient wire type"));
                }
            }
            7 => unique(&mut shape, blob_shape(value.bytes()?)?)?,
            _ => return Err(Unsupported("unknown Caffe BlobProto field")),
        }
    }
    let shape = shape.ok_or(Invalid("Caffe parameter blob has no shape"))?;
    let data = data.ok_or(Invalid("Caffe parameter blob has no data"))?;
    let bytes = shape
        .iter()
        .try_fold(data.word_size(), |size, extent| size.checked_mul(*extent))
        .ok_or(Invalid("Caffe parameter extent overflows"))?;
    if bytes != data.byte_count() {
        return Err(Invalid(
            "Caffe parameter payload does not match its shape or precision",
        ));
    }
    Ok(Blob { shape, data })
}

fn blob_shape(bytes: &[u8]) -> Result<Vec<usize>> {
    let mut wire = Wire::new(bytes);
    let mut dims = Vec::new();
    let mut push = |value: u64| {
        if dims.len() == MAX_BLOB_RANK {
            return Err(Invalid("Caffe parameter rank exceeds the reader limit"));
        }
        let value = value as i64;
        if value <= 0 {
            return Err(Invalid("Caffe parameter dimensions must be positive"));
        }
        dims.push(
            usize::try_from(value).map_err(|_| Invalid("Caffe parameter dimension overflow"))?,
        );
        Ok(())
    };
    while let Some((tag, value)) = wire.next()? {
        if tag != 1 {
            return Err(Unsupported("unknown Caffe BlobShape field"));
        }
        if let WireValue::Varint(extent) = value {
            push(extent)?;
        } else {
            let mut packed = Wire::new(value.bytes()?);
            while !packed.is_empty() {
                push(packed.varint()?)?;
            }
        }
    }
    Ok(dims)
}

fn identifier(value: WireValue<'_>) -> Result<&str> {
    let bytes = value.bytes()?;
    if bytes.is_empty() || bytes.len() > MAX_IDENTIFIER_BYTES || bytes.contains(&0) {
        return Err(Invalid("invalid Caffe layer name or type"));
    }
    std::str::from_utf8(bytes).map_err(|_| Invalid("Caffe layer name or type is not UTF-8"))
}

fn unique<T>(field: &mut Option<T>, value: T) -> Result<()> {
    if field.is_some() {
        return Err(Invalid("duplicate Caffe singular or packed field"));
    }
    *field = Some(value);
    Ok(())
}

#[cfg(test)]
#[path = "tests.rs"]
mod tests;

mod weights;
pub(super) use weights::{bind, Bound};
