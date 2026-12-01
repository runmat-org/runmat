use runmat_builtins::{TYPECAST_ERROR_INTERNAL, TYPECAST_ERROR_INVALID_INPUT};
use runmat_value::{
    Binary16, ComplexElement, ComplexTensor, ExactArrayStorage, HalfArray, LogicalArray,
    NumericDType, NumericStorage, SharedShape, Tensor, Value,
};

use crate::BuiltinResult;

use super::super::{error, target::OutputTarget};
use super::{bytes, input, shape};

pub(in super::super) fn reinterpret(source: Value, target: OutputTarget) -> BuiltinResult<Value> {
    let source_shape = input::shape(&source)?;
    input::validate_vector(&source_shape)?;
    let encoded = bytes::encode(source)?;
    let bytes_per_output = target
        .representation
        .width()
        .checked_mul(if target.complex { 2 } else { 1 })
        .ok_or_else(|| {
            error::build(
                &TYPECAST_ERROR_INVALID_INPUT,
                "output element width overflow",
            )
        })?;
    if encoded.len() % bytes_per_output != 0 {
        return Err(error::build(
            &TYPECAST_ERROR_INVALID_INPUT,
            "input byte count is not divisible by the requested output element width",
        ));
    }
    let output_shape = shape::vector(&source_shape, encoded.len() / bytes_per_output);
    let storage = bytes::decode(&encoded, target.representation);
    if target.half {
        return half_from_bits(storage, output_shape, target.complex);
    }
    materialize(storage, output_shape, target)
}

/// A half source reinterprets its binary16 bit patterns, as uint16 data does.
pub(in super::super) fn half_bits(half: &HalfArray) -> BuiltinResult<Value> {
    let shape = half.shape().to_vec();
    let (bits, complex): (Vec<u16>, bool) = match half.as_complex_slice() {
        Some(values) => (
            values
                .iter()
                .flat_map(|&ComplexElement(real, imag)| [real.to_bits(), imag.to_bits()])
                .collect(),
            true,
        ),
        None => (
            half.as_real_slice()
                .unwrap_or_default()
                .iter()
                .map(|value| value.to_bits())
                .collect(),
            false,
        ),
    };
    let target = OutputTarget {
        representation: super::super::target::Representation::Numeric(NumericDType::U16),
        complex,
        half: false,
    };
    materialize(NumericStorage::U16(bits), shape, target)
}

fn half_from_bits(
    storage: NumericStorage,
    shape: Vec<usize>,
    complex: bool,
) -> BuiltinResult<Value> {
    let NumericStorage::U16(bits) = storage else {
        unreachable!("half decoder emits u16 storage")
    };
    let internal = |cause: runmat_value::ExactHostNumericAllocationError| {
        error::build(&TYPECAST_ERROR_INTERNAL, cause)
    };
    let shape = SharedShape::new_unmanaged(shape);
    let array = if complex {
        let values = bits
            .chunks_exact(2)
            .map(|pair| ComplexElement(Binary16::from_bits(pair[0]), Binary16::from_bits(pair[1])))
            .collect();
        HalfArray::from_shared_complex(shape, ExactArrayStorage::shared_unbounded(values))
    } else {
        let values = bits.into_iter().map(Binary16::from_bits).collect();
        HalfArray::from_shared_real(shape, ExactArrayStorage::shared_unbounded(values))
    }
    .map_err(internal)?;
    crate::execution::half::issue(None, array)
}

fn materialize(
    storage: NumericStorage,
    shape: Vec<usize>,
    target: OutputTarget,
) -> BuiltinResult<Value> {
    if target.complex {
        return ComplexTensor::from_complex_storage(bytes::pair_complex(storage), shape)
            .map(Value::ComplexTensor)
            .map_err(|cause| error::build(&TYPECAST_ERROR_INTERNAL, cause));
    }
    if matches!(
        target.representation,
        super::super::target::Representation::Logical
    ) {
        let NumericStorage::U8(values) = storage else {
            unreachable!("logical decoder emits u8 storage")
        };
        return LogicalArray::new(values, shape)
            .map(Value::LogicalArray)
            .map_err(|cause| error::build(&TYPECAST_ERROR_INTERNAL, cause));
    }
    Tensor::from_numeric_storage(storage, shape)
        .map(Value::Tensor)
        .map_err(|cause| error::build(&TYPECAST_ERROR_INTERNAL, cause))
}
