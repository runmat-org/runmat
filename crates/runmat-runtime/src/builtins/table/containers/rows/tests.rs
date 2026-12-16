use super::*;
use runmat_value::{IntValue, IntegerStorage};

#[test]
fn row_value_preserves_exact_integer_scalar() {
    let large = 9_007_199_254_740_993_u64;
    let value = Value::Tensor(
        Tensor::new_integer(IntegerStorage::U64(vec![large, u64::MAX]), vec![2, 1]).unwrap(),
    );

    assert_eq!(
        row_value(&value, 0).unwrap(),
        Value::Int(IntValue::U64(large))
    );
    assert_eq!(
        row_value(&value, 1).unwrap(),
        Value::Int(IntValue::U64(u64::MAX))
    );
}
