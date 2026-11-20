use std::cmp::Ordering;

use runmat_value::{IntValue, NumericScalar};

pub(crate) fn assign(
    value: NumericScalar,
    edges: &[NumericScalar],
    included_right: bool,
) -> Option<usize> {
    super::interval::assign(value, edges, included_right, compare)
}

pub(crate) fn compare(left: NumericScalar, right: NumericScalar) -> Option<Ordering> {
    match (integer(left), integer(right)) {
        (Some(left), Some(right)) => Some(left.cmp(&right)),
        (Some(left), None) => compare_integer_float(left, right.materialize_f64()),
        (None, Some(right)) => {
            compare_integer_float(right, left.materialize_f64()).map(Ordering::reverse)
        }
        (None, None) => left.materialize_f64().partial_cmp(&right.materialize_f64()),
    }
}

fn integer(value: NumericScalar) -> Option<i128> {
    value.into_int_value().map(|value| match value {
        IntValue::I8(value) => i128::from(value),
        IntValue::I16(value) => i128::from(value),
        IntValue::I32(value) => i128::from(value),
        IntValue::I64(value) => i128::from(value),
        IntValue::U8(value) => i128::from(value),
        IntValue::U16(value) => i128::from(value),
        IntValue::U32(value) => i128::from(value),
        IntValue::U64(value) => i128::from(value),
    })
}

fn compare_integer_float(integer: i128, float: f64) -> Option<Ordering> {
    if float.is_nan() {
        return None;
    }
    if float == f64::INFINITY {
        return Some(Ordering::Less);
    }
    if float == f64::NEG_INFINITY {
        return Some(Ordering::Greater);
    }
    let truncated = float.trunc() as i128;
    match integer.cmp(&truncated) {
        Ordering::Equal if float.fract() > 0.0 => Some(Ordering::Less),
        Ordering::Equal if float.fract() < 0.0 => Some(Ordering::Greater),
        ordering => Some(ordering),
    }
}
