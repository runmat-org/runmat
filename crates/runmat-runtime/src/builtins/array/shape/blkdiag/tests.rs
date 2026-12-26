use super::*;
use futures::executor::block_on;
use runmat_value::IntValue;

use crate::builtins::common::test_support;

fn call(args: Vec<Value>) -> BuiltinResult<Value> {
    let args = crate::execution::RootedValues::new(args)
        .map_err(crate::execution::ExecutionServiceError::into_runtime_error)?;
    block_on(blkdiag_builtin(None, args.into()))
}

#[test]
fn logical_result_upload_preserves_producer_intent_and_column_order() {
    test_support::with_test_provider(|provider| {
        let logical = runmat_value::LogicalArray::new(vec![1, 0, 0, 1, 1, 0], vec![2, 3]).unwrap();
        let output = upload_gpu_result(provider, Value::LogicalArray(logical)).unwrap();
        let Value::GpuTensor(handle) = &output else {
            panic!("resident output")
        };
        assert!(handle.view().is_logical());
        assert_eq!(handle.shape(), &[2, 3]);
        assert_eq!(
            handle.physical().storage(),
            runmat_accelerate_api::GpuTensorStorage::Real
        );
        let host = test_support::gather(output).unwrap();
        assert_eq!(host.materialize_f64(), vec![1.0, 0.0, 0.0, 1.0, 1.0, 0.0]);
    });
}

#[test]
fn empty_call_returns_empty_double_matrix() {
    match call(Vec::new()).unwrap() {
        Value::Tensor(tensor) => {
            assert_eq!(tensor.shape(), &[0, 0]);
            assert!(tensor.materialize_f64().is_empty());
        }
        other => panic!("expected tensor, got {other:?}"),
    }
}

#[test]
fn blkdiag_descriptor_declares_integer_forms_and_extensions() {
    let builtin =
        runmat_builtins::builtin_catalog_entry_by_name("blkdiag").expect("catalogued blkdiag");
    assert_eq!(builtin.extensions, &BLKDIAG_EXTENSIONS);
    assert_eq!(builtin.integer_capabilities.len(), 3);
    assert_eq!(
        builtin.integer_capabilities[0].form,
        BLKDIAG_INTEGER_CAPABILITIES[0].form
    );
    assert_eq!(
        builtin.integer_capabilities[1].form,
        BLKDIAG_INTEGER_CAPABILITIES[1].form
    );
    assert_eq!(
        builtin.integer_capabilities[2].form,
        BLKDIAG_INTEGER_CAPABILITIES[2].form
    );
}

#[test]
fn blkdiag_preserves_all_exact_real_integer_classes() {
    let storages = [
        IntegerStorage::I8(vec![-2, 7]),
        IntegerStorage::I16(vec![-300, 400]),
        IntegerStorage::I32(vec![i32::MIN, i32::MAX]),
        IntegerStorage::I64(vec![i64::MIN, i64::MAX]),
        IntegerStorage::U8(vec![0, u8::MAX]),
        IntegerStorage::U16(vec![0, u16::MAX]),
        IntegerStorage::U32(vec![0, u32::MAX]),
        IntegerStorage::U64(vec![9_007_199_254_740_993, u64::MAX]),
    ];

    for storage in storages {
        let values = storage.exact_values();
        let column = Tensor::new_integer(storage.clone(), vec![2, 1]).expect("column");
        let scalar = Value::Int(storage.value_at(1).expect("scalar"));
        let Value::Tensor(output) = call(vec![Value::Tensor(column), scalar]).expect("blkdiag")
        else {
            panic!("expected real integer blkdiag output");
        };
        assert_eq!(output.shape(), &[3, 2]);
        assert_eq!(
            output.integer_storage(),
            Some(
                &storage
                    .from_exact_values_like(vec![
                        values[0].clone(),
                        values[1].clone(),
                        storage.zeros_like(1).value_at(0).unwrap(),
                        storage.zeros_like(1).value_at(0).unwrap(),
                        storage.zeros_like(1).value_at(0).unwrap(),
                        values[1].clone(),
                    ])
                    .expect("expected block diagonal")
            )
        );
    }
}

#[test]
fn blkdiag_integer_and_logical_blocks_preserve_exact_integer_storage() {
    let wide = 9_007_199_254_740_993_u64;
    let integer = Tensor::new_integer(IntegerStorage::U64(vec![wide]), vec![1, 1]).unwrap();
    let logical = LogicalArray::new(vec![1, 0], vec![1, 2]).unwrap();

    let Value::Tensor(output) =
        call(vec![Value::LogicalArray(logical), Value::Tensor(integer)]).expect("blkdiag")
    else {
        panic!("expected integer tensor");
    };
    assert_eq!(
        output.integer_storage(),
        Some(&IntegerStorage::U64(vec![1, 0, 0, 0, 0, wide]))
    );
}

#[test]
fn blkdiag_first_integer_class_dominates_mixed_dense_blocks() {
    let single = Tensor::from_f32(vec![-200.5], vec![1, 1]).expect("single block");
    let logical = LogicalArray::new(vec![1], vec![1, 1]).expect("logical block");
    let Value::Tensor(output) = call(vec![
        Value::Num(300.0),
        Value::Tensor(single),
        Value::Int(IntValue::I8(5)),
        Value::Int(IntValue::U16(500)),
        Value::LogicalArray(logical),
    ])
    .expect("mixed integer-dominant blkdiag") else {
        panic!("expected integer tensor");
    };
    assert_eq!(output.numeric_dtype(), NumericDType::I8);
    assert_eq!(output.shape(), &[5, 5]);
    assert_eq!(
        output.integer_storage(),
        Some(&IntegerStorage::I8(vec![
            127, 0, 0, 0, 0, 0, -128, 0, 0, 0, 0, 0, 5, 0, 0, 0, 0, 0, 127, 0, 0, 0, 0, 0, 1,
        ]))
    );

    let Value::Tensor(unsigned) = call(vec![
        Value::Int(IntValue::U16(5)),
        Value::Int(IntValue::I8(-3)),
    ])
    .expect("unsigned dominant blkdiag") else {
        panic!("expected integer tensor");
    };
    assert_eq!(
        unsigned.integer_storage(),
        Some(&IntegerStorage::U16(vec![5, 0, 0, 0]))
    );
}

#[test]
fn blkdiag_sparse_and_complex_integer_extensions_are_mode_gated() {
    let sparse = || {
        SparseTensor::new_integer(1, 1, vec![0, 1], vec![0], IntegerStorage::U16(vec![7]))
            .expect("sparse integer")
    };
    let complex = || {
        ComplexTensor::new_integer(
            IntegerComplexStorage::new(IntegerStorage::U16(vec![7]), IntegerStorage::U16(vec![2]))
                .expect("paired storage"),
            vec![1, 1],
        )
        .expect("complex integer")
    };
    {
        let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
        let error = call(vec![Value::SparseTensor(sparse())])
            .expect_err("strict mode rejects sparse integer");
        assert_eq!(
            error.identifier(),
            BLKDIAG_SPARSE_INTEGER_EXTENSION.error_identifier
        );
        let error = call(vec![Value::ComplexTensor(complex())])
            .expect_err("strict mode rejects complex integer");
        assert_eq!(
            error.identifier(),
            BLKDIAG_COMPLEX_INTEGER_EXTENSION.error_identifier
        );
    }
    {
        let _runmat = crate::compatibility::push_runmat_extensions_enabled(true);
        assert!(matches!(
            call(vec![Value::SparseTensor(sparse())]).expect("RunMat sparse extension"),
            Value::SparseTensor(_)
        ));
        assert!(matches!(
            call(vec![Value::ComplexTensor(complex())]).expect("RunMat complex extension"),
            Value::ComplexTensor(_)
        ));
    }
}

#[test]
fn blkdiag_preserves_all_exact_sparse_integer_classes() {
    let _runmat = crate::compatibility::push_runmat_extensions_enabled(true);
    let storages = [
        IntegerStorage::I8(vec![i8::MIN, i8::MAX]),
        IntegerStorage::I16(vec![i16::MIN, i16::MAX]),
        IntegerStorage::I32(vec![i32::MIN, i32::MAX]),
        IntegerStorage::I64(vec![i64::MIN, i64::MAX]),
        IntegerStorage::U8(vec![0, u8::MAX]),
        IntegerStorage::U16(vec![0, u16::MAX]),
        IntegerStorage::U32(vec![0, u32::MAX]),
        IntegerStorage::U64(vec![9_007_199_254_740_993, u64::MAX]),
    ];

    for storage in storages {
        let source = storage.exact_values();
        let nonzero: Vec<_> = source
            .iter()
            .filter(|value| !value.is_zero())
            .cloned()
            .collect();
        let sparse = SparseTensor::new_integer(
            2,
            1,
            vec![0, nonzero.len()],
            source
                .iter()
                .enumerate()
                .filter_map(|(row, value)| (!value.is_zero()).then_some(row))
                .collect::<Vec<_>>(),
            storage
                .from_exact_values_like(nonzero.clone())
                .expect("typed sparse storage"),
        )
        .expect("typed sparse matrix");

        let Value::SparseTensor(output) = call(vec![
            Value::SparseTensor(sparse),
            Value::Int(source[1].clone()),
        ])
        .expect("blkdiag") else {
            panic!("expected typed sparse integer blkdiag output");
        };

        let mut expected_values = nonzero;
        expected_values.push(source[1].clone());
        assert_eq!(output.rows, 3);
        assert_eq!(output.cols, 2);
        assert_eq!(
            output.col_ptrs,
            vec![0, expected_values.len() - 1, expected_values.len()]
        );
        assert_eq!(
            output.integer_storage(),
            Some(
                &storage
                    .from_exact_values_like(expected_values)
                    .expect("expected sparse integer storage")
            )
        );
    }
}

#[test]
fn blkdiag_preserves_exact_sparse_storage_with_typed_dense_blocks() {
    let _runmat = crate::compatibility::push_runmat_extensions_enabled(true);
    let sparse = SparseTensor::new_integer(
        2,
        1,
        vec![0, 1],
        vec![0],
        IntegerStorage::U64(vec![9_007_199_254_740_993]),
    )
    .expect("typed sparse matrix");
    let dense = Tensor::new_integer(IntegerStorage::U64(vec![0, u64::MAX]), vec![1, 2])
        .expect("typed dense matrix");

    let Value::SparseTensor(output) =
        call(vec![Value::SparseTensor(sparse), Value::Tensor(dense)]).expect("blkdiag")
    else {
        panic!("expected typed sparse integer blkdiag output");
    };

    assert_eq!(output.rows, 3);
    assert_eq!(output.cols, 3);
    assert_eq!(output.col_ptrs, vec![0, 1, 1, 2]);
    assert_eq!(output.row_indices, vec![0, 2]);
    assert_eq!(
        output.integer_storage(),
        Some(&IntegerStorage::U64(vec![9_007_199_254_740_993, u64::MAX]))
    );
}

#[test]
fn dense_blocks_use_column_major_offsets() {
    let a = Tensor::new(vec![1.0, 3.0, 2.0, 4.0], vec![2, 2]).unwrap();
    let b = Tensor::new(vec![5.0, 6.0], vec![1, 2]).unwrap();
    match call(vec![Value::Tensor(a), Value::Tensor(b)]).unwrap() {
        Value::Tensor(out) => {
            assert_eq!(out.shape(), &[3, 4]);
            assert_eq!(
                out.materialize_f64(),
                vec![1.0, 3.0, 0.0, 2.0, 4.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 6.0]
            );
        }
        other => panic!("expected tensor, got {other:?}"),
    }
}

#[test]
fn vectors_and_scalars_are_blocks() {
    let row = Tensor::new(vec![2.0, 3.0, 4.0], vec![1, 3]).unwrap();
    match call(vec![
        Value::Int(IntValue::I32(1)),
        Value::Tensor(row),
        Value::Num(5.0),
    ])
    .unwrap()
    {
        Value::Tensor(out) => {
            assert_eq!(out.shape(), &[3, 5]);
            assert_eq!(out.materialize_f64()[0], 1.0);
            assert_eq!(out.materialize_f64()[1 + 3 * 3], 4.0);
            assert_eq!(out.materialize_f64()[2 + 4 * 3], 5.0);
        }
        other => panic!("expected tensor, got {other:?}"),
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn rank_one_dense_input_is_a_row_block() {
    let vector = Tensor::new(vec![2.0, 3.0], vec![2]).unwrap();
    let result = call(vec![Value::Tensor(vector), Value::Num(4.0)]).unwrap();
    let Value::Tensor(out) = result else {
        panic!("expected dense tensor");
    };
    assert_eq!(out.shape(), &[2, 3]);
    assert_eq!(out.materialize_f64(), vec![2.0, 0.0, 3.0, 0.0, 0.0, 4.0]);
}

#[test]
fn all_logical_inputs_return_logical_array() {
    let logical = LogicalArray::new(vec![1, 0], vec![2, 1]).unwrap();
    match call(vec![Value::Bool(true), Value::LogicalArray(logical)]).unwrap() {
        Value::LogicalArray(out) => {
            assert_eq!(out.shape, vec![3, 2]);
            assert_eq!(out.data, vec![1, 0, 0, 0, 1, 0]);
        }
        other => panic!("expected logical array, got {other:?}"),
    }
}

#[test]
fn single_dense_blocks_preserve_dtype() {
    let a = Tensor::new_with_dtype(vec![1.5, 2.5], vec![2, 1], NumericDType::F32).unwrap();
    let b = Tensor::new_with_dtype(vec![3.25], vec![1, 1], NumericDType::F32).unwrap();
    match call(vec![Value::Tensor(a), Value::Tensor(b)]).unwrap() {
        Value::Tensor(out) => {
            assert_eq!(out.shape(), &[3, 2]);
            assert_eq!(out.numeric_dtype(), NumericDType::F32);
            assert_eq!(out.materialize_f64()[0], 1.5);
            assert_eq!(out.materialize_f64()[1], 2.5);
            assert_eq!(out.materialize_f64()[5], 3.25);
        }
        other => panic!("expected tensor, got {other:?}"),
    }
}

#[test]
fn complex_inputs_promote_real_blocks() {
    let complex = ComplexTensor::new(vec![(1.0, 2.0), (3.0, -4.0)], vec![2, 1]).unwrap();
    match call(vec![Value::Num(9.0), Value::ComplexTensor(complex)]).unwrap() {
        Value::ComplexTensor(out) => {
            assert_eq!(out.shape(), &[3, 2]);
            assert_eq!(out.materialize_f64()[0], (9.0, 0.0));
            assert_eq!(out.materialize_f64()[4], (1.0, 2.0));
            assert_eq!(out.materialize_f64()[5], (3.0, -4.0));
        }
        other => panic!("expected complex tensor, got {other:?}"),
    }
}

#[test]
fn complex_single_inputs_preserve_native_storage_and_promote_real_blocks() {
    let real = Tensor::new(vec![9.0], vec![1, 1]).unwrap();
    let complex = ComplexTensor::from_f32(vec![(1.0, 2.0), (3.0, -4.0)], vec![2, 1]).unwrap();
    match call(vec![Value::Tensor(real), Value::ComplexTensor(complex)]).unwrap() {
        Value::ComplexTensor(out) => {
            assert_eq!(out.shape(), &[3, 2]);
            assert_eq!(out.numeric_dtype(), NumericDType::F32);
            assert_eq!(
                out.as_f32_slice().map(|values| values
                    .iter()
                    .copied()
                    .map(<(f32, f32)>::from)
                    .collect::<Vec<_>>()),
                Some(vec![
                    (9.0, 0.0),
                    (0.0, 0.0),
                    (0.0, 0.0),
                    (0.0, 0.0),
                    (1.0, 2.0),
                    (3.0, -4.0),
                ])
            );
        }
        other => panic!("expected complex tensor, got {other:?}"),
    }
}

#[test]
fn sparse_input_produces_sparse_block_diagonal() {
    let sparse = SparseTensor::new(2, 2, vec![0, 1, 2], vec![1, 0], vec![4.0, 5.0]).unwrap();
    let dense = Tensor::new(vec![0.0, 6.0], vec![2, 1]).unwrap();
    match call(vec![Value::SparseTensor(sparse), Value::Tensor(dense)]).unwrap() {
        Value::SparseTensor(out) => {
            assert_eq!(out.rows, 4);
            assert_eq!(out.cols, 3);
            assert_eq!(out.col_ptrs, vec![0, 1, 2, 3]);
            assert_eq!(out.row_indices, vec![1, 0, 3]);
            assert_eq!(out.materialize_f64(), vec![4.0, 5.0, 6.0]);
        }
        other => panic!("expected sparse tensor, got {other:?}"),
    }
}

#[test]
fn sparse_block_diagonal_preserves_single_dominance() {
    let sparse =
        SparseTensor::new_f32(2, 1, vec![0, 1], vec![1], vec![4.25]).expect("single sparse");
    let dense = Tensor::new(vec![2.5], vec![1, 1]).expect("double dense");
    let Value::SparseTensor(output) =
        call(vec![Value::SparseTensor(sparse), Value::Tensor(dense)]).expect("blkdiag")
    else {
        panic!("expected sparse output");
    };
    assert_eq!(output.numeric_dtype(), Some(NumericDType::F32));
    assert_eq!(output.shape(), vec![3, 2]);
    assert_eq!(output.col_ptrs, vec![0, 1, 2]);
    assert_eq!(output.row_indices, vec![1, 2]);
    assert_eq!(output.as_f32_slice(), Some(&[4.25, 2.5][..]));
}

#[test]
fn sparse_block_diagonal_preserves_all_logical_class() {
    let sparse = SparseTensor::new_logical(2, 1, vec![0, 1], vec![1]).expect("logical sparse");
    let dense = LogicalArray::new(vec![1, 0], vec![1, 2]).expect("logical dense");
    let Value::SparseTensor(output) = call(vec![
        Value::SparseTensor(sparse),
        Value::LogicalArray(dense),
    ])
    .expect("blkdiag") else {
        panic!("expected sparse output");
    };
    assert!(output.is_logical());
    assert_eq!(output.shape(), vec![3, 3]);
    assert_eq!(output.col_ptrs, vec![0, 1, 2, 2]);
    assert_eq!(output.row_indices, vec![1, 2]);
}

#[test]
fn sparse_with_real_complex_stays_sparse() {
    let sparse = SparseTensor::new(2, 1, vec![0, 1], vec![1], vec![4.0]).unwrap();
    match call(vec![Value::SparseTensor(sparse), Value::Complex(5.0, 0.0)]).unwrap() {
        Value::SparseTensor(out) => {
            assert_eq!(out.rows, 3);
            assert_eq!(out.cols, 2);
            assert_eq!(out.col_ptrs, vec![0, 1, 2]);
            assert_eq!(out.row_indices, vec![1, 2]);
            assert_eq!(out.materialize_f64(), vec![4.0, 5.0]);
        }
        other => panic!("expected sparse tensor, got {other:?}"),
    }
}

#[test]
fn sparse_with_nonreal_complex_promotes_to_dense_complex() {
    let sparse = SparseTensor::new(1, 1, vec![0, 1], vec![0], vec![2.0]).unwrap();
    match call(vec![Value::SparseTensor(sparse), Value::Complex(5.0, 1.0)]).unwrap() {
        Value::ComplexTensor(out) => {
            assert_eq!(out.shape(), &[2, 2]);
            assert_eq!(
                out.materialize_f64(),
                vec![(2.0, 0.0), (0.0, 0.0), (0.0, 0.0), (5.0, 1.0)]
            );
        }
        other => panic!("expected complex tensor, got {other:?}"),
    }
}

#[test]
fn sparse_with_mostly_zero_dense_blocks_records_only_nonzeros() {
    let sparse = SparseTensor::new(1, 1, vec![0, 1], vec![0], vec![2.0]).unwrap();
    let mut data = vec![0.0; 512];
    data[511] = 9.0;
    let dense = Tensor::new(data, vec![512, 1]).unwrap();
    match call(vec![Value::SparseTensor(sparse), Value::Tensor(dense)]).unwrap() {
        Value::SparseTensor(out) => {
            assert_eq!(out.rows, 513);
            assert_eq!(out.cols, 2);
            assert_eq!(out.col_ptrs, vec![0, 1, 2]);
            assert_eq!(out.row_indices, vec![0, 512]);
            assert_eq!(out.materialize_f64(), vec![2.0, 9.0]);
        }
        other => panic!("expected sparse tensor, got {other:?}"),
    }
}

#[test]
fn sparse_zero_width_blocks_contribute_rows_only() {
    let sparse = SparseTensor::new(2, 0, vec![0], vec![], vec![]).unwrap();
    match call(vec![Value::SparseTensor(sparse), Value::Num(7.0)]).unwrap() {
        Value::SparseTensor(out) => {
            assert_eq!(out.rows, 3);
            assert_eq!(out.cols, 1);
            assert_eq!(out.col_ptrs, vec![0, 1]);
            assert_eq!(out.row_indices, vec![2]);
            assert_eq!(out.materialize_f64(), vec![7.0]);
        }
        other => panic!("expected sparse tensor, got {other:?}"),
    }
}

#[test]
fn scalar_shaped_arrays_are_one_by_one_blocks() {
    let tensor = Tensor::new(vec![7.0], vec![]).unwrap();
    let logical = LogicalArray::new(vec![1], vec![]).unwrap();
    let complex = ComplexTensor::new(vec![(2.0, -3.0)], vec![]).unwrap();
    match call(vec![
        Value::Tensor(tensor),
        Value::LogicalArray(logical),
        Value::ComplexTensor(complex),
    ])
    .unwrap()
    {
        Value::ComplexTensor(out) => {
            assert_eq!(out.shape(), &[3, 3]);
            assert_eq!(out.materialize_f64()[0], (7.0, 0.0));
            assert_eq!(out.materialize_f64()[4], (1.0, 0.0));
            assert_eq!(out.materialize_f64()[8], (2.0, -3.0));
        }
        other => panic!("expected complex tensor, got {other:?}"),
    }
}

#[test]
fn char_blocks_are_space_padded() {
    let a = CharArray::from_unicode_scalars("ab".chars().collect(), 1, 2).unwrap();
    let b = CharArray::from_unicode_scalars("cd".chars().collect(), 2, 1).unwrap();
    match call(vec![Value::CharArray(a), Value::CharArray(b)]).unwrap() {
        Value::CharArray(out) => {
            assert_eq!(out.rows, 3);
            assert_eq!(out.cols, 3);
            let text = runmat_value::decode_utf16_code_units(out.data())
                .expect("valid UTF-16 fixture text");
            assert_eq!(text, "ab   c  d");
        }
        other => panic!("expected char array, got {other:?}"),
    }
}

#[test]
fn unsupported_and_high_dimensional_inputs_error() {
    let err = call(vec![Value::string("x")]).unwrap_err();
    assert_eq!(err.identifier(), BLKDIAG_ERROR_INVALID_INPUT.identifier);

    let tensor = Tensor::new(vec![0.0; 8], vec![2, 2, 2]).unwrap();
    let err = call(vec![Value::Tensor(tensor)]).unwrap_err();
    assert_eq!(err.identifier(), BLKDIAG_ERROR_INVALID_INPUT.identifier);
}

#[test]
fn gpu_numeric_inputs_roundtrip_to_gpu() {
    test_support::with_test_provider(|provider| {
        let a = Tensor::new(vec![1.0, 2.0], vec![2, 1]).unwrap();
        let b = Tensor::new(vec![3.0, 4.0], vec![1, 2]).unwrap();
        let ha = provider
            .upload(&HostTensorView {
                data: &a.materialize_f64(),
                shape: a.shape(),
            })
            .unwrap();
        let hb = provider
            .upload(&HostTensorView {
                data: &b.materialize_f64(),
                shape: b.shape(),
            })
            .unwrap();
        let value = call(vec![Value::GpuTensor(ha), Value::GpuTensor(hb)]).unwrap();
        assert!(matches!(value, Value::GpuTensor(_)));
        let gathered = test_support::gather(value).unwrap();
        assert_eq!(gathered.shape(), &[3, 3]);
        assert_eq!(
            gathered.materialize_f64(),
            vec![1.0, 2.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 4.0]
        );
    });
}

#[test]
fn gpu_integer_input_roundtrips_exact_dominant_class() {
    use runmat_accelerate_api::{HostIntegerDataView, HostIntegerTensorView};

    test_support::with_test_provider(|provider| {
        let handle = provider
            .upload_integer(&HostIntegerTensorView {
                data: HostIntegerDataView::U64(&[9_007_199_254_740_993]),
                shape: &[1, 1],
            })
            .expect("upload wide integer");
        let value = call(vec![Value::Num(-1.0), Value::GpuTensor(handle)]).expect("blkdiag");
        let Value::GpuTensor(handle) = value else {
            panic!("expected resident integer result");
        };
        assert_eq!(
            runmat_accelerate_api::handle_integer_type(&handle),
            Some(runmat_accelerate_api::IntegerElementType::U64)
        );
        let gathered = test_support::gather(Value::GpuTensor(handle)).expect("gather");
        assert_eq!(
            gathered.integer_storage(),
            Some(&IntegerStorage::U64(vec![0, 0, 0, 9_007_199_254_740_993,]))
        );
    });
}

#[test]
fn gpu_single_dense_result_preserves_precision_metadata() {
    test_support::with_test_provider(|provider| {
        let a = Tensor::new_with_dtype(vec![1.25], vec![1, 1], NumericDType::F32).unwrap();
        let b = Tensor::new_with_dtype(vec![2.5], vec![1, 1], NumericDType::F32).unwrap();
        let ha = gpu_helpers::upload_tensor(provider, &a).unwrap();
        let hb = gpu_helpers::upload_tensor(provider, &b).unwrap();
        let value = call(vec![Value::GpuTensor(ha), Value::GpuTensor(hb)]).unwrap();
        let Value::GpuTensor(handle) = value else {
            panic!("expected gpu tensor");
        };
        assert_eq!(
            runmat_accelerate_api::handle_precision(&handle),
            Some(runmat_accelerate_api::ProviderPrecision::F32)
        );
        let gathered =
            block_on(gpu_helpers::gather_value_async(&Value::GpuTensor(handle))).expect("gather");
        let Value::Tensor(out) = gathered else {
            panic!("expected gathered tensor");
        };
        assert_eq!(out.numeric_dtype(), NumericDType::F32);
        assert_eq!(out.shape(), &[2, 2]);
    });
}

#[test]
fn mixed_gpu_and_host_inputs_reupload() {
    test_support::with_test_provider(|provider| {
        let tensor = Tensor::new(vec![1.0], vec![1, 1]).unwrap();
        let handle = provider
            .upload(&HostTensorView {
                data: &tensor.materialize_f64(),
                shape: tensor.shape(),
            })
            .unwrap();
        let value = call(vec![Value::GpuTensor(handle), Value::Num(2.0)]).unwrap();
        assert!(matches!(value, Value::GpuTensor(_)));
        let gathered = test_support::gather(value).unwrap();
        assert_eq!(gathered.shape(), &[2, 2]);
        assert_eq!(gathered.materialize_f64(), vec![1.0, 0.0, 0.0, 2.0]);
    });
}

#[test]
fn gpu_logical_inputs_preserve_logical_metadata() {
    test_support::with_test_provider(|provider| {
        let handle = provider
            .upload_logical(&runmat_accelerate_api::HostLogicalTensorView {
                data: &[1, 0],
                shape: &[2, 1],
            })
            .unwrap();
        let value = call(vec![
            Value::Bool(true),
            gpu_helpers::logical_gpu_value(handle).expect("adopt logical producer"),
        ])
        .unwrap();
        let Value::GpuTensor(handle) = value else {
            panic!("expected gpu tensor");
        };
        assert!(runmat_accelerate_api::handle_is_logical(&handle));
        let gathered = test_support::gather(Value::GpuTensor(handle)).unwrap();
        assert_eq!(gathered.shape(), &[3, 2]);
        assert_eq!(
            gathered.materialize_f64(),
            vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        );
    });
}

#[test]
fn gpu_complex_inputs_preserve_complex_metadata() {
    test_support::with_test_provider(|provider| {
        let complex = ComplexTensor::new(vec![(1.0, 2.0), (3.0, -4.0)], vec![2, 1]).unwrap();
        let handle = gpu_helpers::upload_complex_tensor(provider, &complex).unwrap();
        let value = call(vec![Value::Num(9.0), Value::GpuTensor(handle)]).unwrap();
        let Value::GpuTensor(handle) = value else {
            panic!("expected gpu tensor");
        };
        assert_eq!(
            runmat_accelerate_api::handle_storage(&handle),
            runmat_accelerate_api::GpuTensorStorage::ComplexInterleaved
        );
        let gathered = block_on(
            crate::builtins::math::fft::common::gather_gpu_complex_tensor(&handle, "blkdiag"),
        )
        .unwrap();
        assert_eq!(gathered.shape(), &[3, 2]);
        assert_eq!(gathered.materialize_f64()[0], (9.0, 0.0));
        assert_eq!(gathered.materialize_f64()[4], (1.0, 2.0));
        assert_eq!(gathered.materialize_f64()[5], (3.0, -4.0));
    });
}

#[test]
fn blkdiag_keeps_imaginary_parts_of_complex_sparse_blocks() {
    let complex = Value::SparseTensor(
        SparseTensor::new_complex(1, 1, vec![0, 1], vec![0], vec![(0.0, 1.0)]).unwrap(),
    );
    let real =
        Value::SparseTensor(SparseTensor::new(1, 1, vec![0, 1], vec![0], vec![2.0]).unwrap());
    let Value::SparseTensor(sparse) = call(vec![complex.clone(), real]).expect("blkdiag") else {
        panic!("expected sparse result");
    };
    assert_eq!((sparse.rows, sparse.cols, sparse.nnz()), (2, 2, 2));
    assert_eq!(sparse.complex_at(0, 0), Some((0.0, 1.0)));
    assert_eq!(sparse.complex_at(1, 1), Some((2.0, 0.0)));

    let full = Value::ComplexTensor(ComplexTensor::new(vec![(0.0, 3.0)], vec![1, 1]).unwrap());
    let Value::ComplexTensor(full) = call(vec![complex, full]).expect("blkdiag") else {
        panic!("expected full complex result");
    };
    assert_eq!(
        full.materialize_f64()[..],
        [(0.0, 1.0), (0.0, 0.0), (0.0, 0.0), (0.0, 3.0)]
    );
}
