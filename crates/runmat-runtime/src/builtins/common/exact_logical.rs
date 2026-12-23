use runmat_value::{NumericScalar, Value};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ExactLogicalError {
    NotScalarNumericOrLogical,
    NotZeroOrOne,
}

pub(crate) fn decode(value: &Value) -> Result<bool, ExactLogicalError> {
    match value {
        Value::Bool(flag) => Ok(*flag),
        Value::LogicalArray(array) if array.data.len() == 1 => Ok(array.data[0] != 0),
        Value::Int(value) if value.is_zero() => Ok(false),
        Value::Int(value) if value.try_to_u64() == Some(1) => Ok(true),
        Value::Int(_) => Err(ExactLogicalError::NotZeroOrOne),
        Value::Num(value) => decode_numeric(NumericScalar::F64(*value)),
        Value::Tensor(tensor) if tensor.len() == 1 => tensor
            .numeric_value_at(0)
            .ok_or(ExactLogicalError::NotScalarNumericOrLogical)
            .and_then(decode_numeric),
        Value::LogicalArray(_) | Value::Tensor(_) => {
            Err(ExactLogicalError::NotScalarNumericOrLogical)
        }
        _ => Err(ExactLogicalError::NotScalarNumericOrLogical),
    }
}

fn decode_numeric(value: NumericScalar) -> Result<bool, ExactLogicalError> {
    match value {
        NumericScalar::F64(0.0) | NumericScalar::F32(0.0) => Ok(false),
        NumericScalar::F64(1.0) | NumericScalar::F32(1.0) => Ok(true),
        value if value.into_int_value().is_some_and(|value| value.is_zero()) => Ok(false),
        value
            if value
                .into_int_value()
                .is_some_and(|value| value.try_to_u64() == Some(1)) =>
        {
            Ok(true)
        }
        _ => Err(ExactLogicalError::NotZeroOrOne),
    }
}

#[cfg(test)]
mod tests;
