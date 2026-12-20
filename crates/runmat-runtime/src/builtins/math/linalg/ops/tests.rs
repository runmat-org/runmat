use super::*;
use futures::executor::block_on;
use runmat_value::{NumericDType, SparseTensor, Value};

fn sparse_result(value: Value) -> SparseTensor {
    let Value::SparseTensor(sparse) = value else {
        panic!("expected sparse transpose result")
    };
    sparse
}

#[test]
fn sparse_complex_transpose_family_preserves_class_and_conjugation() {
    for dtype in [NumericDType::F32, NumericDType::F64] {
        let source = match dtype {
            NumericDType::F32 => SparseTensor::new_complex_f32(
                3,
                2,
                vec![0, 2, 3],
                vec![0, 2, 1],
                vec![(1.0, 2.0), (3.0, -4.0), (5.0, 6.0)],
            ),
            NumericDType::F64 => SparseTensor::new_complex(
                3,
                2,
                vec![0, 2, 3],
                vec![0, 2, 1],
                vec![(1.0, 2.0), (3.0, -4.0), (5.0, 6.0)],
            ),
            _ => unreachable!(),
        }
        .expect("complex sparse input");
        let transpose = sparse_result(
            block_on(transpose::transpose_builtin(
                crate::builtins::common::test_support::builtin_arguments(vec![
                    Value::SparseTensor(source.clone()),
                ]),
            ))
            .expect("transpose"),
        );
        let page = sparse_result(
            block_on(pagetranspose::pagetranspose_builtin(
                crate::builtins::common::test_support::builtin_arguments(vec![
                    Value::SparseTensor(source.clone()),
                ]),
            ))
            .expect("pagetranspose"),
        );
        let conjugate = block_on(ctranspose::ctranspose_builtin(
            crate::builtins::common::test_support::builtin_arguments(vec![Value::SparseTensor(
                source,
            )]),
        ))
        .expect("ctranspose");
        let conjugate = sparse_result(conjugate.value().clone());
        for result in [&transpose, &page, &conjugate] {
            assert_eq!(result.numeric_dtype(), Some(dtype));
            assert_eq!(result.shape(), vec![2, 3]);
            assert_eq!(result.col_ptrs, vec![0, 1, 2, 3]);
            assert_eq!(result.row_indices, vec![0, 1, 0]);
        }
        assert_eq!(transpose.complex_at(0, 0), Some((1.0, 2.0)));
        assert_eq!(transpose.complex_at(1, 1), Some((5.0, 6.0)));
        assert_eq!(transpose.complex_at(0, 2), Some((3.0, -4.0)));
        assert_eq!(page.complex_at(0, 2), Some((3.0, -4.0)));
        assert_eq!(conjugate.complex_at(0, 0), Some((1.0, -2.0)));
        assert_eq!(conjugate.complex_at(1, 1), Some((5.0, -6.0)));
        assert_eq!(conjugate.complex_at(0, 2), Some((3.0, 4.0)));
    }
}

#[test]
fn transpose_sparse_tensor_rebuilds_csc_storage() {
    let sparse = SparseTensor::new(3, 2, vec![0, 2, 3], vec![0, 2, 1], vec![10.0, 30.0, 20.0])
        .expect("sparse");

    let transposed = transpose_sparse_tensor(sparse, false).expect("transpose");

    assert_eq!(transposed.rows, 2);
    assert_eq!(transposed.cols, 3);
    assert_eq!(transposed.col_ptrs, vec![0, 1, 2, 3]);
    assert_eq!(transposed.row_indices, vec![0, 1, 0]);
    assert_eq!(transposed.materialize_f64(), vec![10.0, 20.0, 30.0]);
}

#[test]
fn transpose_sparse_tensor_preserves_native_single_storage() {
    let sparse = SparseTensor::new_f32(3, 2, vec![0, 2, 3], vec![0, 2, 1], vec![1.25, 3.5, 2.0])
        .expect("single sparse");
    let transposed = transpose_sparse_tensor(sparse, false).expect("transpose");
    assert_eq!(
        transposed.numeric_dtype(),
        Some(runmat_value::NumericDType::F32)
    );
    assert_eq!(transposed.shape(), vec![2, 3]);
    assert_eq!(transposed.as_f32_slice(), Some(&[1.25, 2.0, 3.5][..]));
}

#[test]
fn transpose_sparse_tensor_preserves_logical_pattern_storage() {
    let sparse = SparseTensor::new_logical(3, 2, vec![0, 2, 3], vec![0, 2, 1]).expect("logical");
    let transposed = transpose_sparse_tensor(sparse, false).expect("transpose");
    assert!(transposed.is_logical());
    assert_eq!(transposed.shape(), vec![2, 3]);
    assert_eq!(transposed.col_ptrs, vec![0, 1, 2, 3]);
    assert_eq!(transposed.row_indices, vec![0, 1, 0]);
}

#[test]
fn transpose_sparse_tensor_preserves_exact_uint64_values() {
    let sparse = SparseTensor::new_integer(
        3,
        2,
        vec![0, 2, 3],
        vec![0, 2, 1],
        runmat_value::IntegerStorage::U64(vec![u64::MAX, 7, 9]),
    )
    .expect("typed sparse");

    let transposed = transpose_sparse_tensor(sparse, false).expect("transpose");

    assert_eq!(transposed.rows, 2);
    assert_eq!(transposed.cols, 3);
    assert_eq!(
        transposed.integer_storage(),
        Some(&runmat_value::IntegerStorage::U64(vec![u64::MAX, 9, 7]))
    );
}
