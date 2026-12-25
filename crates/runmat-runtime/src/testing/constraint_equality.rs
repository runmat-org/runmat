//! Typed equality for the supported `IsEqualTo` constraint form.
//!
//! This does not implement optional comparators or tolerances. It keeps
//! numeric class and exact integer storage intact for the default comparison.

use runmat_value::{IntValue, NumericDType, NumericScalar, Tensor, Value};

enum RealNumeric<'a> {
    Double(f64),
    Integer(&'a IntValue),
    Array(&'a Tensor),
}

impl RealNumeric<'_> {
    fn class(&self) -> NumericDType {
        match self {
            Self::Double(_) => NumericDType::F64,
            Self::Integer(value) => value.numeric_dtype(),
            Self::Array(value) => value.numeric_dtype(),
        }
    }

    fn shape(&self) -> &[usize] {
        match self {
            Self::Double(_) | Self::Integer(_) => &[1, 1],
            Self::Array(value) => value.shape(),
        }
    }

    fn len(&self) -> usize {
        match self {
            Self::Double(_) | Self::Integer(_) => 1,
            Self::Array(value) => value.len(),
        }
    }

    fn value_at(&self, index: usize) -> Option<NumericScalar> {
        match self {
            Self::Double(value) if index == 0 => Some(NumericScalar::F64(*value)),
            Self::Integer(value) if index == 0 => Some(NumericScalar::from((**value).clone())),
            Self::Array(value) => value.numeric_value_at(index),
            _ => None,
        }
    }
}

fn real_numeric(value: &Value) -> Option<RealNumeric<'_>> {
    match value {
        Value::Num(value) => Some(RealNumeric::Double(*value)),
        Value::Int(value) => Some(RealNumeric::Integer(value)),
        Value::Tensor(value) => Some(RealNumeric::Array(value)),
        _ => None,
    }
}

fn same_scalar(actual: NumericScalar, expected: NumericScalar) -> bool {
    match (actual, expected) {
        (NumericScalar::F64(actual), NumericScalar::F64(expected)) => {
            actual == expected || (actual.is_nan() && expected.is_nan())
        }
        (NumericScalar::F32(actual), NumericScalar::F32(expected)) => {
            actual == expected || (actual.is_nan() && expected.is_nan())
        }
        (actual, expected) => actual == expected,
    }
}

pub(crate) fn constraint_values_equal(actual: &Value, expected: &Value) -> bool {
    if let (Some(actual), Some(expected)) = (real_numeric(actual), real_numeric(expected)) {
        return actual.class() == expected.class()
            && actual.shape() == expected.shape()
            && actual.len() == expected.len()
            && (0..actual.len()).all(|index| {
                actual
                    .value_at(index)
                    .zip(expected.value_at(index))
                    .is_some_and(|(actual, expected)| same_scalar(actual, expected))
            });
    }
    // Non-real values retain their existing typed Value equality. The wider
    // comparator, tolerance, and user-class contracts remain explicit gaps.
    actual == expected
}

#[cfg(test)]
mod tests;
