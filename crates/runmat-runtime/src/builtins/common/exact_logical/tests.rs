use super::*;
use runmat_value::{IntValue, IntegerStorage, Tensor};

#[test]
fn accepts_only_exact_scalar_zero_and_one() {
    for value in [
        Value::Bool(true),
        Value::Int(IntValue::I8(1)),
        Value::Int(IntValue::U64(1)),
        Value::Num(1.0),
    ] {
        assert_eq!(decode(&value), Ok(true));
    }
    assert_eq!(decode(&Value::Int(IntValue::I64(0))), Ok(false));
    assert_eq!(
        decode(&Value::Int(IntValue::U64(u64::MAX))),
        Err(ExactLogicalError::NotZeroOrOne)
    );
    let array = Tensor::new_integer(IntegerStorage::U8(vec![0, 1]), vec![1, 2]).unwrap();
    assert_eq!(
        decode(&Value::Tensor(array)),
        Err(ExactLogicalError::NotScalarNumericOrLogical)
    );
}
