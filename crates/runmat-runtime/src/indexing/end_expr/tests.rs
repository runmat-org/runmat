use super::{resolve_end_expr_value, value_to_f64, EndExpr};
use runmat_value::{IntValue, IntegerStorage, Tensor, Value};

#[test]
fn value_to_f64_reads_all_typed_integer_tensor_classes_without_f64_mirrors() {
    macro_rules! assert_typed_scalar {
        ($storage:expr, $expected:expr) => {{
            let tensor = Tensor::new_integer($storage, vec![1, 1]).expect("scalar tensor");
            assert_eq!(value_to_f64(&Value::Tensor(tensor)).unwrap(), $expected);
        }};
    }

    assert_typed_scalar!(IntegerStorage::I8(vec![-8]), -8.0);
    assert_typed_scalar!(IntegerStorage::I16(vec![-16]), -16.0);
    assert_typed_scalar!(IntegerStorage::I32(vec![-32]), -32.0);
    assert_typed_scalar!(IntegerStorage::I64(vec![-64]), -64.0);
    assert_typed_scalar!(IntegerStorage::U8(vec![8]), 8.0);
    assert_typed_scalar!(IntegerStorage::U16(vec![16]), 16.0);
    assert_typed_scalar!(IntegerStorage::U32(vec![32]), 32.0);
    assert_typed_scalar!(IntegerStorage::U64(vec![64]), 64.0);
}

#[test]
fn value_to_f64_rejects_wide_integer_values_that_would_round_indices() {
    for value in [
        IntValue::I64(i64::MAX),
        IntValue::U64((1_u64 << 53) + 1),
        IntValue::U64(u64::MAX),
    ] {
        assert!(value_to_f64(&Value::Int(value)).is_err());
    }

    let tensor = Tensor::new_integer(IntegerStorage::U64(vec![(1_u64 << 53) + 1]), vec![1, 1])
        .expect("scalar tensor");
    assert!(value_to_f64(&Value::Tensor(tensor)).is_err());
}

#[test]
fn shared_end_expression_evaluator_uses_base_extent_and_executor_locals() {
    let expression = EndExpr::Sub(Box::new(EndExpr::End), Box::new(EndExpr::Var(2)));
    let value = futures::executor::block_on(resolve_end_expr_value(8, &expression, |local| {
        (local == 2).then_some(Value::Int(IntValue::U8(3)))
    }))
    .unwrap();
    assert_eq!(value, 5.0);
}
