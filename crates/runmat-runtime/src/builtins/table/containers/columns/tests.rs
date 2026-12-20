use super::*;
use runmat_value::{IntegerStorage, NumericStorage};

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn split_complex_columns_preserves_rank_boundaries_and_column_order() {
    let scalar = ComplexTensor::new(vec![(7.0, 2.0)], Vec::new()).unwrap();
    assert!(split_value_columns(Value::ComplexTensor(scalar))
        .unwrap()
        .is_empty());

    let row = ComplexTensor::new(vec![(7.0, 2.0), (3.0, 4.0)], vec![2]).unwrap();
    let columns = split_value_columns(Value::ComplexTensor(row)).unwrap();
    assert_eq!(columns.len(), 2);
    for (column, expected) in columns.iter().zip([(7.0, 2.0), (3.0, 4.0)]) {
        let Value::ComplexTensor(tensor) = column else {
            panic!("complex column")
        };
        assert_eq!(tensor.shape(), [1, 1]);
        assert_eq!(tensor.materialize_f64(), vec![expected]);
    }
}

#[test]
fn split_value_columns_preserves_native_single_storage() {
    let columns = split_value_columns(Value::Tensor(
        Tensor::from_f32(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]).unwrap(),
    ))
    .unwrap();

    let Value::Tensor(first) = columns[0].clone() else {
        panic!("expected first tensor column");
    };
    let Value::Tensor(second) = columns[1].clone() else {
        panic!("expected second tensor column");
    };
    assert_eq!(
        first.into_numeric_storage().unwrap(),
        NumericStorage::F32(vec![1.0, 2.0])
    );
    assert_eq!(
        second.into_numeric_storage().unwrap(),
        NumericStorage::F32(vec![3.0, 4.0])
    );
}

#[test]
fn split_value_columns_preserves_exact_integer_storage() {
    let large = 9_007_199_254_740_993_u64;
    let columns = split_value_columns(Value::Tensor(
        Tensor::new_integer(IntegerStorage::U64(vec![large, u64::MAX, 7, 0]), vec![2, 2]).unwrap(),
    ))
    .unwrap();

    assert_eq!(columns.len(), 2);
    let Value::Tensor(first) = &columns[0] else {
        panic!("expected first tensor column");
    };
    let Value::Tensor(second) = &columns[1] else {
        panic!("expected second tensor column");
    };
    assert_eq!(
        first.integer_storage(),
        Some(&IntegerStorage::U64(vec![large, u64::MAX]))
    );
    assert_eq!(
        second.integer_storage(),
        Some(&IntegerStorage::U64(vec![7, 0]))
    );
}

#[test]
fn split_value_columns_preserves_exact_complex_integer_storage() {
    let large = 9_007_199_254_740_993_i64;
    let columns = split_value_columns(Value::ComplexTensor(
        ComplexTensor::new_integer(
            runmat_value::IntegerComplexStorage::new(
                IntegerStorage::I64(vec![large, i64::MIN, 7, 0]),
                IntegerStorage::I64(vec![0, 5, i64::MIN, large]),
            )
            .unwrap(),
            vec![2, 2],
        )
        .unwrap(),
    ))
    .unwrap();

    assert_eq!(columns.len(), 2);
    let Value::ComplexTensor(first) = &columns[0] else {
        panic!("expected first complex tensor column");
    };
    let Value::ComplexTensor(second) = &columns[1] else {
        panic!("expected second complex tensor column");
    };
    assert_eq!(
        first.integer_storage().cloned(),
        Some(
            runmat_value::IntegerComplexStorage::new(
                IntegerStorage::I64(vec![large, i64::MIN]),
                IntegerStorage::I64(vec![0, 5]),
            )
            .unwrap(),
        )
    );
    assert_eq!(
        second.integer_storage().cloned(),
        Some(
            runmat_value::IntegerComplexStorage::new(
                IntegerStorage::I64(vec![7, 0]),
                IntegerStorage::I64(vec![i64::MIN, large]),
            )
            .unwrap(),
        )
    );
}
