use futures::executor::block_on;
use runmat_value::IntValue;

use super::*;

#[test]
fn reduction_identities_and_combination_preserve_exact_classes() {
    let prototype = Value::Int(IntValue::U64(u64::MAX));
    assert_eq!(
        block_on(identity(OperatorKind::Add, &prototype)).expect("integer zero"),
        Value::Int(IntValue::U64(0))
    );
    assert_eq!(
        block_on(identity(OperatorKind::ElementwiseMultiply, &prototype)).expect("integer one"),
        Value::Int(IntValue::U64(1))
    );
    assert_eq!(
        block_on(combine(
            OperatorKind::Add,
            Value::Int(IntValue::U64(u64::MAX)),
            Value::Int(IntValue::U64(1)),
        ))
        .expect("saturating integer reduction"),
        Value::Int(IntValue::U64(u64::MAX))
    );
    assert_eq!(
        block_on(combine(
            OperatorKind::Subtract,
            Value::Num(10.0),
            Value::Num(-3.0),
        ))
        .expect("ordered subtraction contribution"),
        Value::Num(7.0)
    );
}

#[test]
fn logical_reduction_identity_matches_the_accumulator_shape() {
    let prototype = Value::LogicalArray(
        LogicalArray::new(vec![0, 1, 0, 1], vec![2, 2]).expect("logical prototype"),
    );
    let identity =
        block_on(identity(OperatorKind::ElementwiseAnd, &prototype)).expect("logical identity");
    assert!(matches!(
        identity.value(),
        Value::LogicalArray(value)
            if value.shape == vec![2, 2] && value.data.as_slice() == [1, 1, 1, 1]
    ));
}
