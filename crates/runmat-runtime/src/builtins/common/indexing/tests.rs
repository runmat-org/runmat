use super::{matrix_get_col, matrix_get_row, matrix_set_element, perform_indexing};
use crate::builtins::common::{gpu_helpers, test_support};
use futures::executor::block_on;
use runmat_value::{
    CellArray, ComplexTensor, IntValue, IntegerComplexStorage, IntegerStorage, LogicalArray,
    NumericStorage, SparseTensor, StringArray, SymbolicArray, SymbolicExpr, Tensor, Value,
};

fn sparse_scalar_value(value: Value) -> f64 {
    match value {
        Value::SparseTensor(sparse) if sparse.shape() == vec![1, 1] => {
            sparse.get(0, 0).unwrap_or(0.0)
        }
        other => panic!("expected sparse scalar value, got {other:?}"),
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn low_rank_two_subscript_indexing_preserves_scalar_normalization_and_exact_values() {
    for (shape, values, row) in [
        (vec![], vec![u64::MAX], 1.0),
        (vec![2], vec![9_007_199_254_740_993, u64::MAX], 2.0),
    ] {
        let real = Value::Tensor(
            Tensor::new_integer(IntegerStorage::U64(values.clone()), shape.clone()).unwrap(),
        );
        assert_eq!(
            block_on(perform_indexing(&real, &[row, 1.0])).unwrap(),
            Value::Int(IntValue::U64(u64::MAX))
        );
        let complex = Value::ComplexTensor(
            ComplexTensor::new_integer(
                IntegerComplexStorage::new(
                    IntegerStorage::U64(values.clone()),
                    IntegerStorage::U64(vec![1; values.len()]),
                )
                .unwrap(),
                shape,
            )
            .unwrap(),
        );
        let Value::ComplexTensor(output) =
            block_on(perform_indexing(&complex, &[row, 1.0])).unwrap()
        else {
            panic!("complex integer selection preserves native component storage")
        };
        assert_eq!(output.shape(), &[1, 1]);
        assert_eq!(
            output.integer_storage(),
            Some(
                &IntegerComplexStorage::new(
                    IntegerStorage::U64(vec![u64::MAX]),
                    IntegerStorage::U64(vec![1]),
                )
                .unwrap()
            )
        );
        for input in [&real, &complex] {
            let error = block_on(perform_indexing(input, &[1.0, 2.0])).unwrap_err();
            assert_eq!(error.identifier(), Some("RunMat:IndexOutOfBounds"));
        }
    }
}

#[test]
fn cell_index_rejects_fractional_before_cast() {
    let cell = CellArray::new(
        vec![
            Value::Num(1.0),
            Value::Num(2.0),
            Value::Num(3.0),
            Value::Num(4.0),
        ],
        1,
        4,
    )
    .expect("cell");
    let err = block_on(perform_indexing(&Value::Cell(cell), &[3.7]))
        .expect_err("fractional cell index should fail");
    assert_eq!(err.identifier(), Some("RunMat:CellIndexOutOfBounds"));
}

#[test]
fn host_indexing_rejects_fractional_and_out_of_range_selectors_before_cast() {
    let values = [
        Value::Tensor(Tensor::new(vec![1.0, 2.0], vec![1, 2]).expect("tensor")),
        Value::LogicalArray(LogicalArray::new(vec![1, 0], vec![1, 2]).expect("logical")),
        Value::ComplexTensor(
            ComplexTensor::new(vec![(1.0, 0.0), (2.0, 0.0)], vec![1, 2]).expect("complex tensor"),
        ),
        Value::StringArray(
            StringArray::new(vec!["a".into(), "b".into()], vec![1, 2]).expect("string array"),
        ),
    ];

    let out_of_range = usize::MAX as f64 + 1.0;
    for value in values {
        for selector in [1.5, out_of_range] {
            let err = block_on(perform_indexing(&value, &[selector]))
                .expect_err("invalid selector must fail before cast");
            assert_eq!(err.identifier(), Some("RunMat:IndexOutOfBounds"));
        }
    }

    let cell = CellArray::new(vec![Value::Num(1.0)], 1, 1).expect("cell");
    let err = block_on(perform_indexing(&Value::Cell(cell), &[out_of_range]))
        .expect_err("out-of-range cell selector must fail before cast");
    assert_eq!(err.identifier(), Some("RunMat:CellIndexOutOfBounds"));
}

#[test]
fn sparse_indexing_reads_stored_unstored_and_linear_values() {
    let sparse = SparseTensor::new(
        3,
        3,
        vec![0, 2, 2, 3],
        vec![0, 2, 1],
        vec![10.0, 30.0, 23.0],
    )
    .unwrap();

    assert_eq!(
        sparse_scalar_value(
            block_on(perform_indexing(
                &Value::SparseTensor(sparse.clone()),
                &[1.0, 1.0]
            ))
            .unwrap()
        ),
        10.0
    );
    assert_eq!(
        sparse_scalar_value(
            block_on(perform_indexing(
                &Value::SparseTensor(sparse.clone()),
                &[2.0, 1.0]
            ))
            .unwrap()
        ),
        0.0
    );
    assert_eq!(
        sparse_scalar_value(
            block_on(perform_indexing(&Value::SparseTensor(sparse), &[8.0])).unwrap()
        ),
        23.0
    );
}

#[test]
fn sparse_integer_scalar_indexing_preserves_exact_class_and_zero() {
    let cases = vec![
        IntegerStorage::I8(vec![i8::MIN]),
        IntegerStorage::I16(vec![i16::MIN]),
        IntegerStorage::I32(vec![i32::MIN]),
        IntegerStorage::I64(vec![i64::MIN]),
        IntegerStorage::U8(vec![u8::MAX]),
        IntegerStorage::U16(vec![u16::MAX]),
        IntegerStorage::U32(vec![u32::MAX]),
        IntegerStorage::U64(vec![u64::MAX]),
    ];

    for storage in cases {
        let sparse = SparseTensor::new_integer(2, 2, vec![0, 1, 1], vec![0], storage.clone())
            .expect("typed sparse");
        for indices in [&[1.0][..], &[1.0, 1.0][..], &[2.0, 2.0][..]] {
            let result = block_on(perform_indexing(
                &Value::SparseTensor(sparse.clone()),
                indices,
            ))
            .expect("sparse scalar index");
            let Value::SparseTensor(result) = result else {
                panic!("expected sparse scalar result");
            };
            assert_eq!(
                result.integer_storage().map(IntegerStorage::class_name),
                Some(storage.class_name())
            );
            let expected = if indices == [1.0] || indices == [1.0, 1.0] {
                storage.clone()
            } else {
                storage.zeros_like(0)
            };
            assert_eq!(result.integer_storage(), Some(&expected));
        }
    }
}

#[test]
fn dense_integer_scalar_indexing_preserves_the_exact_value() {
    let tensor = Tensor::new_integer(
        IntegerStorage::U64(vec![9_223_372_036_854_775_809, u64::MAX]),
        vec![1, 2],
    )
    .expect("tensor");

    assert_eq!(
        block_on(perform_indexing(&Value::Tensor(tensor), &[2.0])).expect("scalar index"),
        Value::Int(IntValue::U64(u64::MAX))
    );
}

#[test]
fn typed_complex_integer_scalar_indexing_preserves_exact_components() {
    let tensor = ComplexTensor::new_integer(
        IntegerComplexStorage::new(
            IntegerStorage::U64(vec![9_223_372_036_854_775_809, u64::MAX]),
            IntegerStorage::U64(vec![7, 8]),
        )
        .expect("storage"),
        vec![1, 2],
    )
    .expect("tensor");

    let result =
        block_on(perform_indexing(&Value::ComplexTensor(tensor), &[2.0])).expect("scalar index");
    let Value::ComplexTensor(result) = result else {
        panic!("typed complex integer scalar must retain exact storage");
    };
    assert_eq!(
        result.integer_storage().cloned(),
        Some(
            IntegerComplexStorage::new(
                IntegerStorage::U64(vec![u64::MAX]),
                IntegerStorage::U64(vec![8]),
            )
            .expect("expected storage")
        )
    );
}

#[test]
fn common_tensor_index_helpers_preserve_exact_integer_storage() {
    let large = 9_007_199_254_740_993_u64;
    let mut tensor =
        Tensor::new_integer(IntegerStorage::U64(vec![large, u64::MAX, 3, 4]), vec![2, 2])
            .expect("tensor");

    assert_eq!(
        matrix_get_row(&tensor, 2).unwrap().integer_storage(),
        Some(&IntegerStorage::U64(vec![u64::MAX, 4]))
    );
    assert_eq!(
        matrix_get_col(&tensor, 1).unwrap().integer_storage(),
        Some(&IntegerStorage::U64(vec![large, u64::MAX]))
    );

    matrix_set_element(&mut tensor, 1, 2, -4.2).unwrap();
    assert_eq!(
        tensor.integer_storage(),
        Some(&IntegerStorage::U64(vec![large, u64::MAX, 0, 4]))
    );
}

#[test]
fn dense_single_scalar_row_and_column_indexing_preserve_class() {
    let tensor = Tensor::from_f32(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]).unwrap();
    let scalar =
        block_on(perform_indexing(&Value::Tensor(tensor.clone()), &[2.0])).expect("single scalar");
    let Value::Tensor(scalar) = scalar else {
        panic!("single scalar must retain tensor class");
    };
    assert_eq!(
        scalar.into_numeric_storage().unwrap(),
        NumericStorage::F32(vec![2.0])
    );
    assert_eq!(
        matrix_get_row(&tensor, 2)
            .unwrap()
            .into_numeric_storage()
            .unwrap(),
        NumericStorage::F32(vec![2.0, 4.0])
    );
    assert_eq!(
        matrix_get_col(&tensor, 2)
            .unwrap()
            .into_numeric_storage()
            .unwrap(),
        NumericStorage::F32(vec![3.0, 4.0])
    );
}

#[test]
fn dense_integer_row_and_column_indexing_preserve_every_class() {
    let cases = vec![
        IntegerStorage::I8(vec![1, 2, 3, 4]),
        IntegerStorage::I16(vec![1, 2, 3, 4]),
        IntegerStorage::I32(vec![1, 2, 3, 4]),
        IntegerStorage::I64(vec![1, 2, 3, i64::MAX]),
        IntegerStorage::U8(vec![1, 2, 3, 4]),
        IntegerStorage::U16(vec![1, 2, 3, 4]),
        IntegerStorage::U32(vec![1, 2, 3, 4]),
        IntegerStorage::U64(vec![1, 2, 3, u64::MAX]),
    ];
    for storage in cases {
        let tensor = Tensor::new_integer(storage.clone(), vec![2, 2]).unwrap();
        let expected_row = storage
            .from_same_class_values(vec![
                storage.value_at(1).unwrap(),
                storage.value_at(3).unwrap(),
            ])
            .unwrap();
        let expected_col = storage
            .from_same_class_values(vec![
                storage.value_at(2).unwrap(),
                storage.value_at(3).unwrap(),
            ])
            .unwrap();
        assert_eq!(
            matrix_get_row(&tensor, 2).unwrap().integer_storage(),
            Some(&expected_row)
        );
        assert_eq!(
            matrix_get_col(&tensor, 2).unwrap().integer_storage(),
            Some(&expected_col)
        );
    }
}

#[test]
fn gpu_integer_scalar_indexing_preserves_every_exact_class() {
    test_support::with_test_provider(|provider| {
        let cases = vec![
            (IntegerStorage::I8(vec![0, i8::MIN]), IntValue::I8(i8::MIN)),
            (
                IntegerStorage::I16(vec![0, i16::MIN]),
                IntValue::I16(i16::MIN),
            ),
            (
                IntegerStorage::I32(vec![0, i32::MIN]),
                IntValue::I32(i32::MIN),
            ),
            (
                IntegerStorage::I64(vec![0, i64::MIN]),
                IntValue::I64(i64::MIN),
            ),
            (IntegerStorage::U8(vec![0, u8::MAX]), IntValue::U8(u8::MAX)),
            (
                IntegerStorage::U16(vec![0, u16::MAX]),
                IntValue::U16(u16::MAX),
            ),
            (
                IntegerStorage::U32(vec![0, u32::MAX]),
                IntValue::U32(u32::MAX),
            ),
            (
                IntegerStorage::U64(vec![0, u64::MAX]),
                IntValue::U64(u64::MAX),
            ),
        ];
        for (storage, expected) in cases {
            let tensor = Tensor::new_integer(storage, vec![1, 2]).unwrap();
            let handle = gpu_helpers::upload_tensor(provider, &tensor).expect("upload");
            assert_eq!(
                block_on(perform_indexing(&Value::GpuTensor(handle), &[2.0])).expect("gpu scalar"),
                Value::Int(expected)
            );
        }
    });
}

#[test]
fn logical_indexing_reads_linear_and_row_column_scalars() {
    let logical = LogicalArray::new(vec![1, 0, 0, 1], vec![2, 2]).expect("logical");

    assert_eq!(
        block_on(perform_indexing(
            &Value::LogicalArray(logical.clone()),
            &[1.0]
        ))
        .unwrap(),
        Value::Bool(true)
    );
    assert_eq!(
        block_on(perform_indexing(
            &Value::LogicalArray(logical.clone()),
            &[2.0, 1.0]
        ))
        .unwrap(),
        Value::Bool(false)
    );
    assert_eq!(
        block_on(perform_indexing(&Value::LogicalArray(logical), &[2.0, 2.0])).unwrap(),
        Value::Bool(true)
    );
}

#[test]
fn cell_subscript_rejects_nan_before_cast() {
    let cell = CellArray::new(vec![Value::Num(1.0)], 1, 1).expect("cell");
    let err = block_on(perform_indexing(&Value::Cell(cell), &[f64::NAN, 1.0]))
        .expect_err("NaN cell subscript should fail");
    assert_eq!(err.identifier(), Some("RunMat:CellSubscriptOutOfBounds"));
}

#[test]
fn cell_linear_index_uses_column_major_semantics_for_2d_cells() {
    let cell = CellArray::new(
        vec![
            Value::String("r1c1".to_string().into()),
            Value::String("r1c2".to_string().into()),
            Value::String("r2c1".to_string().into()),
            Value::String("r2c2".to_string().into()),
        ],
        2,
        2,
    )
    .expect("cell");
    let value = block_on(perform_indexing(&Value::Cell(cell), &[2.0])).expect("cell read");
    assert_eq!(value, Value::String("r2c1".to_string().into()));
}

#[test]
fn symbolic_one_dimensional_row_vector_allows_two_dimensional_indexing() {
    let array = SymbolicArray::new(
        vec![
            SymbolicExpr::variable("x"),
            SymbolicExpr::variable("y"),
            SymbolicExpr::variable("z"),
        ],
        vec![3],
    )
    .expect("symbolic array");

    let value = block_on(perform_indexing(&Value::SymbolicArray(array), &[1.0, 2.0]))
        .expect("symbolic indexing");

    assert!(matches!(value, Value::Symbolic(expr) if expr.to_string() == "y"));
}
