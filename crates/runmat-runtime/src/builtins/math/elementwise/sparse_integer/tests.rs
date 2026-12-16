use super::*;

fn typed_sparse(storage: IntegerStorage) -> SparseTensor {
    SparseTensor::new_integer(2, 2, vec![0, 1, 2], vec![0, 1], storage).unwrap()
}

#[test]
fn same_class_sparse_union_preserves_uint64_exact_values() {
    let lhs = typed_sparse(IntegerStorage::U64(vec![9_007_199_254_740_993, u64::MAX]));
    let rhs = SparseTensor::new_integer(
        2,
        2,
        vec![0, 1, 2],
        vec![1, 0],
        IntegerStorage::U64(vec![7, 1]),
    )
    .unwrap();
    let Some(result) = try_typed_sparse_integer_binary(
        &Value::SparseTensor(lhs),
        &Value::SparseTensor(rhs),
        SparseBinaryOp::Add,
        "plus",
    ) else {
        panic!("typed sparse route");
    };
    let Value::SparseTensor(result) = result.unwrap() else {
        panic!("typed sparse output");
    };
    assert_eq!(result.shape(), vec![2, 2]);
    assert_eq!(
        result.integer_storage(),
        Some(&IntegerStorage::U64(vec![
            9_007_199_254_740_993,
            7,
            1,
            u64::MAX
        ]))
    );
}

#[test]
fn typed_sparse_times_typed_dense_keeps_sparse_exact_storage() {
    let sparse = typed_sparse(IntegerStorage::I64(vec![i64::MIN, i64::MAX]));
    let dense = Tensor::new_integer(IntegerStorage::I64(vec![1, 3, -2, 2]), vec![2, 2]).unwrap();
    let Some(result) = try_typed_sparse_integer_binary(
        &Value::SparseTensor(sparse),
        &Value::Tensor(dense),
        SparseBinaryOp::Mul,
        "times",
    ) else {
        panic!("typed sparse route");
    };
    let Value::SparseTensor(result) = result.unwrap() else {
        panic!("typed sparse output");
    };
    assert_eq!(
        result.integer_storage(),
        Some(&IntegerStorage::I64(vec![i64::MIN, i64::MAX]))
    );
}

#[test]
fn typed_sparse_add_nonzero_scalar_materializes_exact_dense_tensor() {
    let sparse = typed_sparse(IntegerStorage::U64(vec![9_007_199_254_740_993, u64::MAX]));
    let Some(result) = try_typed_sparse_integer_binary(
        &Value::SparseTensor(sparse),
        &Value::Int(IntValue::U64(1)),
        SparseBinaryOp::Add,
        "plus",
    ) else {
        panic!("typed sparse route");
    };
    let Value::Tensor(result) = result.unwrap() else {
        panic!("dense exact output");
    };
    assert_eq!(result.shape(), &[2, 2]);
    assert_eq!(
        result.integer_storage(),
        Some(&IntegerStorage::U64(vec![
            9_007_199_254_740_994,
            1,
            1,
            u64::MAX
        ]))
    );
}

#[test]
fn typed_sparse_mixed_classes_reject_before_f64_conversion() {
    let sparse = typed_sparse(IntegerStorage::U64(vec![1, 2]));
    let err = try_typed_sparse_integer_binary(
        &Value::SparseTensor(sparse),
        &Value::Int(IntValue::U32(1)),
        SparseBinaryOp::Add,
        "plus",
    )
    .expect("typed sparse route")
    .expect_err("mixed integer classes");
    assert_eq!(
        err.identifier(),
        Some("RunMat:plus:SparseUnsupportedOperand")
    );
}
