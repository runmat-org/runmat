use super::*;

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn sparse_times_dense_preserves_rank_one_column_broadcast_and_scalar_rank() {
    let sparse = Value::SparseTensor(sparse_a());
    let row = Value::Tensor(Tensor::new(vec![2.0, 3.0], vec![2]).unwrap());
    let product =
        expect_sparse(sparse_binary(&sparse, &row, SparseBinaryOp::Mul, "times").unwrap());
    assert_eq!(product.materialize_f64(), vec![20.0, 60.0, 60.0]);

    let scalar = Value::Tensor(Tensor::new(vec![4.0], Vec::new()).unwrap());
    let product =
        expect_sparse(sparse_binary(&sparse, &scalar, SparseBinaryOp::Mul, "times").unwrap());
    assert_eq!(product.materialize_f64(), vec![40.0, 120.0, 80.0]);
}

fn sparse_a() -> SparseTensor {
    SparseTensor::new(3, 2, vec![0, 2, 3], vec![0, 2, 1], vec![10.0, 30.0, 20.0]).expect("sparse a")
}

fn sparse_b() -> SparseTensor {
    SparseTensor::new(3, 2, vec![0, 1, 3], vec![2, 0, 1], vec![5.0, 7.0, -20.0]).expect("sparse b")
}

fn dense_3x2() -> Tensor {
    Tensor::new(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![3, 2]).expect("dense")
}

fn expect_sparse(value: Value) -> SparseTensor {
    match value {
        Value::SparseTensor(sparse) => sparse,
        other => panic!("expected sparse result, got {other:?}"),
    }
}

fn expect_tensor(value: Value) -> Tensor {
    match value {
        Value::Tensor(tensor) => tensor,
        other => panic!("expected dense tensor result, got {other:?}"),
    }
}

fn expect_complex(value: Value) -> ComplexTensor {
    match value {
        Value::ComplexTensor(tensor) => tensor,
        other => panic!("expected complex tensor result, got {other:?}"),
    }
}

#[test]
fn native_single_sparse_arithmetic_preserves_single_dominance() {
    let single = SparseTensor::new_f32(2, 2, vec![0, 1, 2], vec![0, 1], vec![1.0 / 3.0, 2.0])
        .expect("single sparse");
    let double =
        SparseTensor::new(2, 2, vec![0, 1, 2], vec![0, 1], vec![0.5, 4.0]).expect("double");

    let sum = expect_sparse(
        sparse_binary(
            &Value::SparseTensor(single.clone()),
            &Value::SparseTensor(double),
            SparseBinaryOp::Add,
            "plus",
        )
        .expect("mixed sparse sum"),
    );
    assert_eq!(sum.numeric_dtype(), Some(NumericDType::F32));
    assert_eq!(
        sum.as_f32_slice(),
        Some(&[((1.0f32 / 3.0) as f64 + 0.5) as f32, 6.0][..])
    );

    let dense_single = Tensor::from_f32(vec![3.0, 4.0, 5.0, 6.0], vec![2, 2]).unwrap();
    let product = expect_sparse(
        sparse_binary(
            &Value::SparseTensor(
                SparseTensor::new(2, 2, vec![0, 1, 2], vec![0, 1], vec![2.0, 3.0]).unwrap(),
            ),
            &Value::Tensor(dense_single),
            SparseBinaryOp::Mul,
            "times",
        )
        .expect("sparse dense product"),
    );
    assert_eq!(product.numeric_dtype(), Some(NumericDType::F32));
    assert_eq!(product.as_f32_slice(), Some(&[6.0, 18.0][..]));

    let single_zero = Tensor::from_f32(vec![0.0], vec![1, 1]).unwrap();
    let promoted_identity = expect_sparse(
        sparse_binary(
            &Value::SparseTensor(
                SparseTensor::new(2, 2, vec![0, 1, 2], vec![0, 1], vec![2.0, 3.0]).unwrap(),
            ),
            &Value::Tensor(single_zero),
            SparseBinaryOp::Add,
            "plus",
        )
        .expect("sparse single-zero sum"),
    );
    assert_eq!(promoted_identity.numeric_dtype(), Some(NumericDType::F32));
    assert_eq!(promoted_identity.as_f32_slice(), Some(&[2.0, 3.0][..]));

    let dense_sum = expect_tensor(
        sparse_binary(
            &Value::SparseTensor(single.clone()),
            &Value::Num(1.0),
            SparseBinaryOp::Add,
            "plus",
        )
        .expect("single sparse scalar sum"),
    );
    assert_eq!(dense_sum.numeric_dtype(), NumericDType::F32);
    assert_eq!(
        dense_sum.as_f32_slice(),
        Some(&[1.0f32 / 3.0 + 1.0, 1.0, 1.0, 3.0][..])
    );

    let zero = expect_sparse(
        sparse_binary(
            &Value::SparseTensor(single),
            &Value::Num(0.0),
            SparseBinaryOp::Mul,
            "times",
        )
        .expect("single sparse zero product"),
    );
    assert_eq!(zero.numeric_dtype(), Some(NumericDType::F32));
    assert_eq!(zero.as_f32_slice(), Some(&[][..]));
}

#[test]
fn sparse_complex_arithmetic_preserves_single_dominance() {
    let sparse = SparseTensor::new(2, 1, vec![0, 1], vec![0], vec![2.0]).expect("double sparse");
    let complex =
        ComplexTensor::from_f32(vec![(1.0, 0.5), (2.0, -1.0)], vec![2, 1]).expect("single");
    let output = expect_complex(
        sparse_binary(
            &Value::SparseTensor(sparse),
            &Value::ComplexTensor(complex),
            SparseBinaryOp::Add,
            "plus",
        )
        .expect("sparse complex sum"),
    );
    assert_eq!(output.numeric_dtype(), NumericDType::F32);
    assert_eq!(
        output.as_f32_slice().map(|values| values
            .iter()
            .copied()
            .map(<(f32, f32)>::from)
            .collect::<Vec<_>>()),
        Some(vec![(3.0, 0.5), (2.0, -1.0)])
    );
}

fn double_values(tensor: &Tensor) -> &[f64] {
    tensor
        .as_f64_slice()
        .expect("sparse floating arithmetic returns a double tensor")
}

#[test]
fn sparse_sparse_addition_preserves_sparse_union() {
    let result = expect_sparse(
        sparse_binary(
            &Value::SparseTensor(sparse_a()),
            &Value::SparseTensor(sparse_b()),
            SparseBinaryOp::Add,
            "plus",
        )
        .expect("sparse plus"),
    );
    assert_eq!(result.shape(), vec![3, 2]);
    assert_eq!(result.get(0, 0), Some(10.0));
    assert_eq!(result.get(2, 0), Some(35.0));
    assert_eq!(result.get(0, 1), Some(7.0));
    assert_eq!(result.get(1, 1).unwrap_or(0.0), 0.0);
}

#[test]
fn sparse_dense_addition_returns_dense_result() {
    let result = expect_tensor(
        sparse_binary(
            &Value::SparseTensor(sparse_a()),
            &Value::Tensor(dense_3x2()),
            SparseBinaryOp::Add,
            "plus",
        )
        .expect("sparse plus dense"),
    );
    assert_eq!(result.shape(), [3, 2]);
    assert_eq!(double_values(&result), [11.0, 2.0, 33.0, 4.0, 25.0, 6.0]);
}

#[test]
fn dense_sparse_subtraction_returns_dense_result() {
    let result = expect_tensor(
        sparse_binary(
            &Value::Tensor(dense_3x2()),
            &Value::SparseTensor(sparse_a()),
            SparseBinaryOp::Sub,
            "minus",
        )
        .expect("dense minus sparse"),
    );
    assert_eq!(result.shape(), [3, 2]);
    assert_eq!(double_values(&result), [-9.0, 2.0, -27.0, 4.0, -15.0, 6.0]);
}

#[test]
fn sparse_scalar_multiply_preserves_sparse_pattern() {
    let result = expect_sparse(
        sparse_binary(
            &Value::SparseTensor(sparse_a()),
            &Value::Num(2.0),
            SparseBinaryOp::Mul,
            "times",
        )
        .expect("sparse scale"),
    );
    assert_eq!(result.shape(), vec![3, 2]);
    assert_eq!(result.materialize_f64(), vec![20.0, 60.0, 40.0]);
}

#[test]
fn sparse_dense_times_preserves_sparse_pattern() {
    let result = expect_sparse(
        sparse_binary(
            &Value::Tensor(dense_3x2()),
            &Value::SparseTensor(sparse_a()),
            SparseBinaryOp::Mul,
            "times",
        )
        .expect("dense times sparse"),
    );
    assert_eq!(result.shape(), vec![3, 2]);
    assert_eq!(result.get(0, 0), Some(10.0));
    assert_eq!(result.get(2, 0), Some(90.0));
    assert_eq!(result.get(1, 1), Some(100.0));
}

#[test]
fn sparse_dense_times_materializes_nonfinite_implicit_zero_results() {
    let dense = Tensor::new(vec![1.0, f64::NAN, 3.0, 4.0, 5.0, 6.0], vec![3, 2]).expect("dense");
    let result = expect_tensor(
        sparse_binary(
            &Value::SparseTensor(sparse_a()),
            &Value::Tensor(dense),
            SparseBinaryOp::Mul,
            "times",
        )
        .expect("sparse times dense with nan"),
    );
    assert_eq!(result.shape(), [3, 2]);
    let values = double_values(&result);
    assert_eq!(values[0], 10.0);
    assert!(values[1].is_nan());
    assert_eq!(values[2], 90.0);
    assert_eq!(values[4], 100.0);
}

#[test]
fn map_sparse_real_values_preserves_or_materializes_from_zero_semantics() {
    let sparse = sparse_a();
    let scaled = expect_sparse(
        map_sparse_real_values(&sparse, "test", |value| Ok(value * 2.0))
            .expect("zero-preserving map"),
    );
    assert_eq!(scaled.shape(), vec![3, 2]);
    assert_eq!(scaled.materialize_f64(), vec![20.0, 60.0, 40.0]);

    let complemented = expect_tensor(
        map_sparse_real_values(&sparse, "test", |value| Ok(1.0 - value))
            .expect("zero-changing map"),
    );
    assert_eq!(complemented.shape(), [3, 2]);
    assert_eq!(
        double_values(&complemented),
        [-9.0, 1.0, -29.0, 1.0, -19.0, 1.0]
    );
}

#[test]
fn sparse_sparse_times_keeps_nan_from_stored_value_times_implicit_zero() {
    let lhs = SparseTensor::new(2, 1, vec![0, 1], vec![0], vec![f64::NAN]).unwrap();
    let rhs = SparseTensor::new(2, 1, vec![0, 1], vec![1], vec![5.0]).unwrap();
    let result = expect_sparse(
        sparse_binary(
            &Value::SparseTensor(lhs),
            &Value::SparseTensor(rhs),
            SparseBinaryOp::Mul,
            "times",
        )
        .expect("sparse nan times implicit zero"),
    );
    assert_eq!(result.shape(), vec![2, 1]);
    assert!(result.get(0, 0).expect("stored nan").is_nan());
    assert_eq!(result.get(1, 0).unwrap_or(0.0), 0.0);
}

#[test]
fn sparse_scalar_times_nonfinite_materializes_implicit_zero_results() {
    let result = expect_tensor(
        sparse_binary(
            &Value::SparseTensor(sparse_a()),
            &Value::Num(f64::INFINITY),
            SparseBinaryOp::Mul,
            "times",
        )
        .expect("sparse times inf"),
    );
    assert_eq!(result.shape(), [3, 2]);
    let values = double_values(&result);
    assert!(values[1].is_nan());
    assert!(values[3].is_nan());
    assert!(values[5].is_nan());
    assert!(values[0].is_infinite());
}

#[test]
fn sparse_sparse_one_by_one_broadcasts_as_sparse() {
    let scalar = SparseTensor::new(1, 1, vec![0, 1], vec![0], vec![2.0]).unwrap();
    let result = expect_sparse(
        sparse_binary(
            &Value::SparseTensor(scalar),
            &Value::SparseTensor(sparse_a()),
            SparseBinaryOp::Add,
            "plus",
        )
        .expect("sparse scalar plus sparse"),
    );
    assert_eq!(result.shape(), vec![3, 2]);
    assert_eq!(result.nnz(), 6);
    assert_eq!(result.get(0, 0), Some(12.0));
    assert_eq!(result.get(1, 0), Some(2.0));
    assert_eq!(result.get(2, 0), Some(32.0));
}

#[test]
fn sparse_sparse_zero_scalar_broadcast_preserves_large_sparse_without_full_scan() {
    let large = SparseTensor::new(
        MAX_SPARSE_FULL_RESULT_ELEMENTS + 1,
        1,
        vec![0, 1],
        vec![0],
        vec![5.0],
    )
    .unwrap();
    let zero = SparseTensor::zeros(1, 1);
    let result = expect_sparse(
        sparse_binary(
            &Value::SparseTensor(zero),
            &Value::SparseTensor(large.clone()),
            SparseBinaryOp::Add,
            "plus",
        )
        .expect("zero sparse scalar plus large sparse"),
    );
    assert_eq!(result, large);
}

#[test]
fn sparse_sparse_scalar_times_large_sparse_scales_stored_entries_only() {
    let large = SparseTensor::new(
        MAX_SPARSE_FULL_RESULT_ELEMENTS + 1,
        1,
        vec![0, 1],
        vec![0],
        vec![5.0],
    )
    .unwrap();
    let scalar = SparseTensor::new(1, 1, vec![0, 1], vec![0], vec![3.0]).unwrap();
    let result = expect_sparse(
        sparse_binary(
            &Value::SparseTensor(scalar),
            &Value::SparseTensor(large),
            SparseBinaryOp::Mul,
            "times",
        )
        .expect("sparse scalar times large sparse"),
    );
    assert_eq!(result.shape(), vec![MAX_SPARSE_FULL_RESULT_ELEMENTS + 1, 1]);
    assert_eq!(result.nnz(), 1);
    assert_eq!(result.get(0, 0), Some(15.0));
}

#[test]
fn sparse_plus_char_array_promotes_chars_to_numeric_dense() {
    let chars = CharArray::from_code_units(
        [0x0041, 0xD800, 0x0042, 0xDC00, 0x0043, 0xFFFF]
            .map(runmat_value::Utf16CodeUnit::from_raw)
            .to_vec(),
        3,
        2,
    )
    .unwrap();
    let result = expect_tensor(
        sparse_binary(
            &Value::SparseTensor(sparse_a()),
            &Value::CharArray(chars),
            SparseBinaryOp::Add,
            "plus",
        )
        .expect("sparse plus char"),
    );
    let values = double_values(&result);
    assert_eq!(result.shape(), &[3, 2]);
    assert_eq!(values, vec![75.0, 66.0, 97.0, 55296.0, 56340.0, 65535.0]);
}

#[test]
fn sparse_plus_complex_returns_full_complex_result() {
    let complex = ComplexTensor::new(vec![(1.0, 2.0)], vec![1, 1]).unwrap();
    let result = expect_complex(
        sparse_binary(
            &Value::SparseTensor(sparse_a()),
            &Value::ComplexTensor(complex),
            SparseBinaryOp::Add,
            "plus",
        )
        .expect("sparse plus complex"),
    );
    assert_eq!(result.shape(), [3, 2]);
    assert_eq!(result.materialize_f64()[0], (11.0, 2.0));
    assert_eq!(result.materialize_f64()[1], (1.0, 2.0));
}

#[test]
fn sparse_times_logical_preserves_sparse_pattern() {
    let logical = LogicalArray::new(vec![1, 0, 1, 0, 1, 1], vec![3, 2]).unwrap();
    let result = expect_sparse(
        sparse_binary(
            &Value::SparseTensor(sparse_a()),
            &Value::LogicalArray(logical),
            SparseBinaryOp::Mul,
            "times",
        )
        .expect("sparse times logical"),
    );
    assert_eq!(result.shape(), vec![3, 2]);
    assert_eq!(result.get(0, 0), Some(10.0));
    assert_eq!(result.get(2, 0), Some(30.0));
    assert_eq!(result.get(1, 1), Some(20.0));
}

#[test]
fn sparse_zero_scalar_orders_preserve_sparse_storage() {
    let plus_zero = expect_sparse(
        sparse_binary(
            &Value::SparseTensor(sparse_a()),
            &Value::Num(0.0),
            SparseBinaryOp::Add,
            "plus",
        )
        .expect("sparse plus zero"),
    );
    assert_eq!(plus_zero, sparse_a());

    let zero_minus = expect_sparse(
        sparse_binary(
            &Value::Num(0.0),
            &Value::SparseTensor(sparse_a()),
            SparseBinaryOp::Sub,
            "minus",
        )
        .expect("zero minus sparse"),
    );
    assert_eq!(zero_minus.materialize_f64(), vec![-10.0, -30.0, -20.0]);

    let times_zero = expect_sparse(
        sparse_binary(
            &Value::SparseTensor(sparse_a()),
            &Value::Num(0.0),
            SparseBinaryOp::Mul,
            "times",
        )
        .expect("sparse times zero"),
    );
    assert_eq!(times_zero.shape(), vec![3, 2]);
    assert_eq!(times_zero.nnz(), 0);
}

#[test]
fn sparse_broadcast_overflow_returns_stable_limit_error_before_plan_len() {
    let output_shape = checked_broadcast_shape(
        &[usize::MAX, 1],
        &[1, usize::MAX],
        "plus",
        "sparse operands",
    )
    .expect("broadcast shape");
    let err = checked_sparse_result_len(&output_shape, "plus")
        .expect_err("overflowing broadcast should fail before planning");
    assert_eq!(
        err.identifier.as_deref(),
        Some("RunMat:plus:SparseDensifyTooLarge")
    );
}

#[test]
fn sparse_sparse_subtraction_drops_cancellations() {
    let result = expect_sparse(
        sparse_binary(
            &Value::SparseTensor(sparse_a()),
            &Value::SparseTensor(sparse_a()),
            SparseBinaryOp::Sub,
            "minus",
        )
        .expect("sparse minus itself"),
    );
    assert_eq!(result.shape(), vec![3, 2]);
    assert_eq!(result.nnz(), 0);
}

#[test]
fn sparse_empty_arithmetic_preserves_empty_shape() {
    let empty = SparseTensor::zeros(0, 3);
    let result = expect_sparse(
        sparse_binary(
            &Value::SparseTensor(empty),
            &Value::SparseTensor(SparseTensor::zeros(0, 3)),
            SparseBinaryOp::Add,
            "plus",
        )
        .expect("empty sparse plus"),
    );
    assert_eq!(result.shape(), vec![0, 3]);
    assert_eq!(result.col_ptrs, vec![0, 0, 0, 0]);
}

#[test]
fn sparse_shape_mismatch_uses_stable_sparse_identifier() {
    let err = sparse_binary(
        &Value::SparseTensor(sparse_a()),
        &Value::Tensor(Tensor::new(vec![1.0, 2.0], vec![2, 1]).unwrap()),
        SparseBinaryOp::Add,
        "plus",
    )
    .expect_err("shape mismatch should fail");
    assert_eq!(
        err.identifier.as_deref(),
        Some("RunMat:plus:SparseSizeMismatch")
    );
}

#[test]
fn sparse_densifying_scalar_result_has_stable_limit_error() {
    let sparse = SparseTensor::zeros(MAX_SPARSE_FULL_RESULT_ELEMENTS + 1, 1);
    let err = sparse_binary(
        &Value::SparseTensor(sparse),
        &Value::Num(1.0),
        SparseBinaryOp::Add,
        "plus",
    )
    .expect_err("large densification should fail");
    assert_eq!(
        err.identifier.as_deref(),
        Some("RunMat:plus:SparseDensifyTooLarge")
    );
}

#[test]
fn sparse_times_complex_scalar_stays_sparse() {
    let complex = ComplexTensor::new(vec![(1.0, -1.0)], vec![1, 1]).unwrap();
    let result = expect_sparse(
        sparse_binary(
            &Value::ComplexTensor(complex),
            &Value::SparseTensor(sparse_a()),
            SparseBinaryOp::Mul,
            "times",
        )
        .expect("complex times sparse"),
    );
    assert_eq!(result.shape(), [3, 2]);
    assert_eq!(result.nnz(), sparse_a().nnz());
    assert_eq!(result.complex_at(0, 0), Some((10.0, -10.0)));
}

#[test]
fn complex_sparse_operands_match_full_arithmetic() {
    let lhs = SparseTensor::new_complex(
        2,
        2,
        vec![0, 1, 2],
        vec![0, 1],
        vec![(0.0, 1.0), (2.0, 0.0)],
    )
    .unwrap();
    let rhs = SparseTensor::new(2, 2, vec![0, 2, 3], vec![0, 1, 1], vec![1.0, 3.0, 2.0]).unwrap();
    let run = |a: &SparseTensor, b: &SparseTensor, op| {
        let (a, b) = (
            Value::SparseTensor(a.clone()),
            Value::SparseTensor(b.clone()),
        );
        let result = expect_sparse(sparse_binary(&a, &b, op, "test").unwrap());
        (0..4)
            .map(|index| {
                let (row, col) = (index % 2, index / 2);
                let value = if result.is_complex() {
                    result.complex_at(row, col)
                } else {
                    result.get(row, col).map(|value| (value, 0.0))
                };
                value.unwrap_or((0.0, 0.0))
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(
        run(&lhs, &rhs, SparseBinaryOp::Add),
        [(1.0, 1.0), (3.0, 0.0), (0.0, 0.0), (4.0, 0.0)]
    );
    assert_eq!(
        run(&rhs, &lhs, SparseBinaryOp::Sub),
        [(1.0, -1.0), (3.0, 0.0), (0.0, 0.0), (0.0, 0.0)]
    );
    assert_eq!(
        run(&lhs, &lhs, SparseBinaryOp::Mul),
        [(-1.0, 0.0), (0.0, 0.0), (0.0, 0.0), (4.0, 0.0)]
    );
    let product = Value::SparseTensor(lhs.clone());
    let squared =
        expect_sparse(sparse_binary(&product, &product, SparseBinaryOp::Mul, "times").unwrap());
    assert!(!squared.is_complex());
}

#[test]
fn complex_sparse_plus_full_is_full_and_scaling_is_sparse() {
    let sparse = Value::SparseTensor(
        SparseTensor::new_complex(2, 1, vec![0, 1], vec![1], vec![(0.0, 2.0)]).unwrap(),
    );
    let full = Value::Tensor(Tensor::new(vec![5.0, 6.0], vec![2, 1]).unwrap());
    let sum = expect_complex(sparse_binary(&full, &sparse, SparseBinaryOp::Sub, "minus").unwrap());
    assert_eq!(sum.materialize_f64()[..], [(5.0, 0.0), (6.0, -2.0)]);
    let scaled = expect_sparse(
        sparse_binary(&sparse, &Value::Num(-1.0), SparseBinaryOp::Mul, "times").unwrap(),
    );
    assert_eq!(scaled.complex_at(1, 0), Some((0.0, -2.0)));
}

#[test]
fn complex_sparse_plus_sparse_zero_scalar_keeps_large_sparse_storage() {
    let size = 1_000_000;
    let mut col_ptrs = vec![0; size + 1];
    col_ptrs[size] = 1;
    let sparse =
        SparseTensor::new_complex(size, size, col_ptrs, vec![7], vec![(1.0, 2.0)]).unwrap();
    let sparse = Value::SparseTensor(sparse);
    let zero = Value::SparseTensor(SparseTensor::new(1, 1, vec![0, 0], vec![], vec![]).unwrap());
    let kept = expect_sparse(sparse_binary(&sparse, &zero, SparseBinaryOp::Add, "plus").unwrap());
    assert_eq!(kept.complex_at(7, size - 1), Some((1.0, 2.0)));
    let negated =
        expect_sparse(sparse_binary(&zero, &sparse, SparseBinaryOp::Sub, "minus").unwrap());
    assert_eq!(negated.complex_at(7, size - 1), Some((-1.0, -2.0)));
}

#[test]
fn complex_sparse_times_infinite_scalar_gives_nan_at_implicit_zeros() {
    let sparse = Value::SparseTensor(
        SparseTensor::new_complex(2, 1, vec![0, 1], vec![1], vec![(0.0, 2.0)]).unwrap(),
    );
    let result = expect_sparse(
        sparse_binary(
            &sparse,
            &Value::Num(f64::INFINITY),
            SparseBinaryOp::Mul,
            "times",
        )
        .unwrap(),
    );
    assert_eq!(result.nnz(), 2);
    assert!(result.complex_at(0, 0).unwrap().0.is_nan());
    assert_eq!(result.complex_at(1, 0).unwrap().1, f64::INFINITY);
}

#[test]
fn sparse_times_complex_gives_the_same_nan_pattern_in_both_orders() {
    let sparse = Value::SparseTensor(
        SparseTensor::new(2, 1, vec![0, 1], vec![0], vec![f64::INFINITY]).unwrap(),
    );
    let full =
        Value::ComplexTensor(ComplexTensor::new(vec![(2.0, 0.0), (1.0, 1.0)], vec![2, 1]).unwrap());
    for (lhs, rhs) in [(&sparse, &full), (&full, &sparse)] {
        let product = expect_sparse(sparse_binary(lhs, rhs, SparseBinaryOp::Mul, "times").unwrap());
        let (re, im) = product.complex_at(0, 0).unwrap();
        assert!(re.is_infinite() && im.is_nan());
        assert_eq!(product.complex_at(1, 0).unwrap_or((0.0, 0.0)), (0.0, 0.0));
    }
}
