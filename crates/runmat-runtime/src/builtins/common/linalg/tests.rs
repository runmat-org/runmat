use super::*;
use runmat_value::IntegerStorage;

#[test]
fn parse_tolerance_arg_reads_typed_integer_tensor_storage() {
    let tol =
        Tensor::new_integer(IntegerStorage::U16(vec![2]), vec![1, 1]).expect("typed tolerance");
    assert_eq!(
        parse_tolerance_arg(
            "rank",
            crate::call::FunctionArgumentView::from_slice(&[Value::Tensor(tol)])
        )
        .expect("tolerance"),
        Some(2.0)
    );
}

#[test]
fn parse_tolerance_arg_rejects_negative_typed_integer_storage() {
    let tol =
        Tensor::new_integer(IntegerStorage::I16(vec![-1]), vec![1, 1]).expect("typed tolerance");
    let err = parse_tolerance_arg(
        "pinv",
        crate::call::FunctionArgumentView::from_slice(&[Value::Tensor(tol)]),
    )
    .expect_err("negative typed tolerance must reject");
    assert!(err.contains("tolerance must be >= 0"), "{err}");
}

#[test]
fn scalar_mul_real_reads_typed_integer_storage_exactly() {
    let tensor =
        Tensor::new_integer(IntegerStorage::U16(vec![2, 3, 5]), vec![3, 1]).expect("typed tensor");

    let out = scalar_mul_real(&tensor, 4.0);

    assert_eq!(out.materialize_f64(), vec![8.0, 12.0, 20.0]);
    assert!(out.integer_storage().is_none());
}

#[test]
fn scalar_mul_complex_reads_typed_integer_storage_exactly() {
    let tensor =
        Tensor::new_integer(IntegerStorage::I16(vec![-2, 3]), vec![2, 1]).expect("typed tensor");

    let out = scalar_mul_complex(&tensor, 2.0, -0.5);

    assert_eq!(out.materialize_f64(), vec![(-4.0, 1.0), (6.0, -1.5)]);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn scalar_multiplication_keeps_full_real_shape_and_complex_matrix_projection() {
    let real = Tensor::new(vec![2.0, 3.0], vec![2]).expect("rank-one real tensor");
    let real_out = scalar_mul_real(&real, 2.0);
    assert_eq!(real_out.shape(), [2]);
    assert_eq!(real_out.materialize_f64(), vec![4.0, 6.0]);

    let promoted = scalar_mul_complex(&real, 2.0, -1.0);
    assert_eq!(promoted.shape(), [2]);
    assert_eq!(promoted.materialize_f64(), vec![(4.0, -2.0), (6.0, -3.0)]);

    let complex = ComplexTensor::new(vec![(2.0, -1.0), (3.0, 1.0)], vec![1, 2, 1])
        .expect("complex tensor with trailing singleton axis");
    let complex_out = scalar_mul_complex_tensor(&complex, 2.0, 0.0);
    assert_eq!(complex_out.shape(), [1, 2]);
    assert_eq!(complex_out.materialize_f64(), vec![(4.0, -2.0), (6.0, 2.0)]);
}

#[test]
fn matmul_real_reads_typed_integer_storage_exactly() {
    let lhs = Tensor::new_integer(IntegerStorage::U16(vec![1, 2, 3, 4]), vec![2, 2]).expect("lhs");
    let rhs = Tensor::new_integer(IntegerStorage::I16(vec![5, 6, 7, 8]), vec![2, 2]).expect("rhs");

    let out = matmul_real(&lhs, &rhs).expect("matmul");

    assert_eq!(out.materialize_f64(), vec![23.0, 34.0, 31.0, 46.0]);
    assert!(out.integer_storage().is_none());
}

#[test]
fn matmul_mixed_real_complex_reads_typed_integer_storage_exactly() {
    let real =
        Tensor::new_integer(IntegerStorage::I16(vec![1, 2, 3, 4]), vec![2, 2]).expect("real");
    let complex = ComplexTensor::new(
        vec![(1.0, 1.0), (2.0, 0.0), (0.0, 1.0), (3.0, -1.0)],
        vec![2, 2],
    )
    .expect("complex");

    let left = matmul_real_complex(&real, &complex).expect("real complex");
    let right = matmul_complex_real(&complex, &real).expect("complex real");

    assert_eq!(
        left.materialize_f64(),
        vec![(7.0, 1.0), (10.0, 2.0), (9.0, -2.0), (12.0, -2.0)]
    );
    assert_eq!(
        right.materialize_f64(),
        vec![(1.0, 3.0), (8.0, -2.0), (3.0, 7.0), (18.0, -4.0)]
    );
}
