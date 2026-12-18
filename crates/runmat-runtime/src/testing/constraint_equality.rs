//! Compare qualification operands without converting exact integer storage to double.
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

/// Return the first mismatch in column-major order. A matching absolute
/// or relative tolerance suffices for each element independently.
pub(crate) fn tolerance_mismatch(
    actual: &Value,
    expected: &Value,
    absolute: Option<&Value>,
    relative: Option<&Value>,
) -> Result<Option<String>, String> {
    use crate::builtins::common::broadcast::BroadcastPlan;

    fn tolerance<'a>(
        input: Option<&'a Value>,
        shape: &[usize],
    ) -> Result<(RealNumeric<'a>, BroadcastPlan), String> {
        let values = match input {
            None => RealNumeric::Double(0.0),
            Some(value) => real_numeric(value).ok_or("Tolerance must be real numeric")?,
        };
        for index in 0..values.len() {
            if !values
                .value_at(index)
                .is_some_and(|v| v.is_finite() && !v.is_negative())
            {
                return Err("Tolerance must be finite and nonnegative".into());
            }
        }
        let plan = BroadcastPlan::new(shape, values.shape())?;
        if plan.output_shape() != shape {
            return Err("Tolerance must expand to the expected size".into());
        }
        Ok((values, plan))
    }
    let expected =
        real_numeric(expected).ok_or("Expected a real numeric value for tolerance comparison")?;
    let (abs, abs_plan) = tolerance(absolute, expected.shape())?;
    let (rel, rel_plan) = tolerance(relative, expected.shape())?;
    let Some(actual) = real_numeric(actual) else {
        return Ok(Some("Numeric classes differ".into()));
    };
    if actual.class() != expected.class() || actual.shape() != expected.shape() {
        return Ok(Some("Numeric classes or sizes differ".into()));
    }
    for ((index, _, ai), (_, _, ri)) in abs_plan.iter().zip(rel_plan.iter()) {
        let a = actual.value_at(index).ok_or("Invalid actual storage")?;
        let e = expected.value_at(index).ok_or("Invalid expected storage")?;
        if same_scalar(a, e) {
            continue;
        }
        let difference = match (a.into_int_value(), e.into_int_value()) {
            (Some(a), Some(e)) => a.to_i128().abs_diff(e.to_i128()) as f64,
            _ => (a.materialize_f64() - e.materialize_f64()).abs(),
        };
        let absolute = abs
            .value_at(ai)
            .ok_or("Invalid AbsTol storage")?
            .materialize_f64();
        let relative = rel
            .value_at(ri)
            .ok_or("Invalid RelTol storage")?
            .materialize_f64();
        let limit = absolute.max(relative * e.materialize_f64().abs());
        if !difference.is_finite() || difference > limit {
            return Ok(Some(format!(
                "Element {} differs by {difference} (limit {limit})",
                index + 1
            )));
        }
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use runmat_value::IntegerStorage;

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn numeric_constraint_equality_uses_exact_low_rank_shape() {
        for shape in [Vec::new(), vec![2]] {
            let count = shape.iter().product::<usize>();
            let input = Value::Tensor(
                Tensor::new_integer(IntegerStorage::U64(vec![u64::MAX; count]), shape.clone())
                    .unwrap(),
            );
            let row = Value::Tensor(
                Tensor::new_integer(IntegerStorage::U64(vec![u64::MAX; count]), vec![1, count])
                    .unwrap(),
            );
            assert!(constraint_values_equal(&input, &input));
            assert!(!constraint_values_equal(&input, &row));
        }
    }

    #[test]
    fn wide_integers_are_compared_without_floating_conversion() {
        let first = Value::Int(IntValue::U64(9_007_199_254_740_992));
        let next = Value::Int(IntValue::U64(9_007_199_254_740_993));
        assert!(!constraint_values_equal(&first, &next));
        assert!(constraint_values_equal(&next, &next));
        let tensor = Value::Tensor(
            Tensor::new_integer(IntegerStorage::U64(vec![9_007_199_254_740_993]), vec![1, 1])
                .unwrap(),
        );
        assert!(constraint_values_equal(&next, &tensor));
        assert!(!constraint_values_equal(&first, &tensor));
    }

    #[test]
    fn numerical_classes_and_shapes_must_match() {
        let single = Value::Tensor(Tensor::from_f32(vec![1.0], vec![1, 1]).unwrap());
        let double = Value::Num(1.0);
        assert!(!constraint_values_equal(&single, &double));
        assert!(!constraint_values_equal(
            &Value::Int(IntValue::U64(1)),
            &double
        ));
        let row = Value::Tensor(Tensor::new(vec![1.0, 2.0], vec![1, 2]).unwrap());
        let column = Value::Tensor(Tensor::new(vec![1.0, 2.0], vec![2, 1]).unwrap());
        assert!(!constraint_values_equal(&row, &column));
    }

    #[test]
    fn equal_class_nans_match_in_real_arrays() {
        let scalar = Value::Num(f64::NAN);
        let tensor = Value::Tensor(Tensor::new(vec![f64::NAN], vec![1, 1]).unwrap());
        assert!(constraint_values_equal(&scalar, &tensor));
        let row = |a, b| Value::Tensor(Tensor::new(vec![a, b], vec![1, 2]).unwrap());
        let expected = row(0.0, -8.0);
        let compare = |a, b| {
            tolerance_mismatch(
                &row(a, b),
                &expected,
                Some(&row(0.25, 0.0)),
                Some(&Value::Num(0.125)),
            )
            .unwrap()
        };
        assert_eq!(compare(0.25, -9.0), None);
        assert!(compare(0.25001, -8.0).unwrap().contains("Element 1"));
        assert!(compare(0.0, -9.001).unwrap().contains("Element 2"));
    }
}
