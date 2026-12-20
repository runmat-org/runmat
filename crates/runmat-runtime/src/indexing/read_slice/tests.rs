use super::{
    gather_string_slice, read_complex_slice_from_plan, read_gpu_slice_from_plan, read_sparse_slice,
    read_sparse_slice_from_plan, read_string_slice, read_tensor_slice_from_plan,
    try_tensor_slice_2d_fast_path,
};
use crate::indexing::plan::IndexPlan;
use crate::indexing::selectors::SliceSelector;
use futures::executor::block_on;
use runmat_value::{
    ComplexTensor, IntValue, IntegerComplexStorage, IntegerStorage, NumericDType, NumericScalar,
    SparseTensor, StringArray, Tensor, Value,
};

#[test]
fn sparse_linear_numeric_vector_selection_uses_source_orientation() {
    let column =
        SparseTensor::new(4, 1, vec![0, 2], vec![1, 2], vec![5.0, 6.0]).expect("column source");
    let row = SparseTensor::new(1, 4, vec![0, 0, 1, 2, 2], vec![0, 0], vec![5.0, 6.0])
        .expect("row source");
    for (source, index_shape, expected) in [
        (&column, vec![1, 2], vec![2, 1]),
        (&row, vec![2, 1], vec![1, 2]),
    ] {
        let selector = Value::Tensor(Tensor::new(vec![2.0, 3.0], index_shape).unwrap());
        let Value::SparseTensor(output) =
            block_on(read_sparse_slice(source, 1, 0, 0, &[selector])).unwrap()
        else {
            panic!("sparse vector result");
        };
        assert_eq!(output.shape(), expected);
        assert_eq!(output.nnz(), 2);
    }
}

#[test]
fn tensor_slice_plan_preserves_exact_uint64_storage() {
    let tensor = Tensor::new_integer(IntegerStorage::U64(vec![1, u64::MAX, 3, 4]), vec![2, 2])
        .expect("tensor");
    let plan = IndexPlan::new(vec![0, 2, 1, 3], vec![2, 2], vec![2, 2], 2, vec![2, 2]);
    let result = read_tensor_slice_from_plan(&tensor, &plan).expect("slice");

    let Value::Tensor(output) = result else {
        panic!("expected tensor");
    };
    assert_eq!(
        output.integer_storage(),
        Some(&IntegerStorage::U64(vec![1, 3, u64::MAX, 4]))
    );
}

#[test]
fn sparse_slice_plan_preserves_exact_uint64_storage_and_empty_class() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let sparse = SparseTensor::new_integer(
        2,
        2,
        vec![0, 1, 2],
        vec![0, 1],
        IntegerStorage::U64(vec![1, u64::MAX]),
    )
    .expect("sparse");
    let plan = IndexPlan::new(vec![0, 3, 1, 2], vec![2, 2], vec![2, 2], 2, vec![2, 2]);
    let result = read_sparse_slice_from_plan(&sparse, &plan).expect("slice");
    let Value::SparseTensor(output) = result else {
        panic!("expected sparse output");
    };
    assert_eq!(output.shape(), vec![2, 2]);
    assert_eq!(output.col_ptrs, vec![0, 2, 2]);
    assert_eq!(output.row_indices, vec![0, 1]);
    assert_eq!(
        output.integer_storage(),
        Some(&IntegerStorage::U64(vec![1, u64::MAX]))
    );

    let empty_plan = IndexPlan::new(Vec::new(), vec![0, 1], vec![0], 1, vec![2, 2]);
    let empty = read_sparse_slice_from_plan(&sparse, &empty_plan).expect("empty slice");
    let Value::SparseTensor(empty) = empty else {
        panic!("expected sparse output");
    };
    assert_eq!(empty.shape(), vec![0, 1]);
    assert_eq!(empty.integer_storage(), Some(&IntegerStorage::U64(vec![])));
}

#[test]
fn sparse_slice_plan_preserves_native_single_storage_and_empty_class() {
    let sparse = SparseTensor::new_f32(2, 2, vec![0, 1, 2], vec![0, 1], vec![1.25, 3.5])
        .expect("single sparse");
    let plan = IndexPlan::new(vec![0, 3, 1, 2], vec![2, 2], vec![2, 2], 2, vec![2, 2]);
    let result = read_sparse_slice_from_plan(&sparse, &plan).expect("slice");
    let Value::SparseTensor(output) = result else {
        panic!("expected sparse output");
    };
    assert_eq!(
        output.numeric_dtype(),
        Some(runmat_value::NumericDType::F32)
    );
    assert_eq!(output.col_ptrs, vec![0, 2, 2]);
    assert_eq!(output.row_indices, vec![0, 1]);
    assert_eq!(output.as_f32_slice(), Some(&[1.25, 3.5][..]));

    let empty_plan = IndexPlan::new(Vec::new(), vec![0, 1], vec![0], 1, vec![2, 2]);
    let empty = read_sparse_slice_from_plan(&sparse, &empty_plan).expect("empty slice");
    let Value::SparseTensor(empty) = empty else {
        panic!("expected sparse output");
    };
    assert_eq!(empty.numeric_dtype(), Some(runmat_value::NumericDType::F32));
    assert_eq!(empty.shape(), vec![0, 1]);
    assert_eq!(empty.as_f32_slice(), Some(&[][..]));
}

#[test]
fn sparse_slice_plan_preserves_logical_pattern_and_empty_class() {
    let sparse =
        SparseTensor::new_logical(2, 2, vec![0, 1, 2], vec![0, 1]).expect("logical sparse");
    let plan = IndexPlan::new(vec![0, 3, 1, 2], vec![2, 2], vec![2, 2], 2, vec![2, 2]);
    let result = read_sparse_slice_from_plan(&sparse, &plan).expect("slice");
    let Value::SparseTensor(output) = result else {
        panic!("expected sparse output");
    };
    assert!(output.is_logical());
    assert_eq!(output.col_ptrs, vec![0, 2, 2]);
    assert_eq!(output.row_indices, vec![0, 1]);

    let empty_plan = IndexPlan::new(Vec::new(), vec![0, 1], vec![0], 1, vec![2, 2]);
    let empty = read_sparse_slice_from_plan(&sparse, &empty_plan).expect("empty slice");
    let Value::SparseTensor(empty) = empty else {
        panic!("expected sparse output");
    };
    assert!(empty.is_logical());
    assert_eq!(empty.shape(), vec![0, 1]);
    assert_eq!(empty.nnz(), 0);
}

#[test]
fn sparse_slice_plan_preserves_complex_storage_and_empty_class() {
    let sparse = SparseTensor::new_complex(
        2,
        2,
        vec![0, 1, 2],
        vec![0, 1],
        vec![(1.0, 2.0), (3.0, -4.0)],
    )
    .expect("complex sparse");
    let plan = IndexPlan::new(vec![0, 3, 1, 2], vec![2, 2], vec![2, 2], 2, vec![2, 2]);
    let Value::SparseTensor(output) = read_sparse_slice_from_plan(&sparse, &plan).expect("slice")
    else {
        panic!("expected sparse output");
    };
    assert!(output.is_complex());
    assert_eq!(
        output.materialize_complex_f64().expect("complex values"),
        vec![(1.0, 2.0), (3.0, -4.0)]
    );

    let empty_plan = IndexPlan::new(Vec::new(), vec![0, 1], vec![0], 1, vec![2, 2]);
    let Value::SparseTensor(empty) =
        read_sparse_slice_from_plan(&sparse, &empty_plan).expect("empty slice")
    else {
        panic!("expected sparse output");
    };
    assert!(empty.is_complex());
    assert_eq!(empty.shape(), vec![0, 1]);
    assert_eq!(empty.nnz(), 0);
}

#[test]
fn sparse_slice_plan_preserves_complex_single_storage() {
    let sparse = SparseTensor::new_complex_f32(
        2,
        2,
        vec![0, 1, 2],
        vec![0, 1],
        vec![(1.0, 2.0), (3.0, -4.0)],
    )
    .expect("complex single sparse");
    let plan = IndexPlan::new(vec![0, 3, 1, 2], vec![2, 2], vec![2, 2], 2, vec![2, 2]);
    let Value::SparseTensor(output) = read_sparse_slice_from_plan(&sparse, &plan).expect("slice")
    else {
        panic!("expected sparse output");
    };
    assert!(output.is_complex());
    assert_eq!(output.numeric_dtype(), Some(NumericDType::F32));

    let empty_plan = IndexPlan::new(Vec::new(), vec![0, 1], vec![0], 1, vec![2, 2]);
    let Value::SparseTensor(empty) =
        read_sparse_slice_from_plan(&sparse, &empty_plan).expect("empty slice")
    else {
        panic!("expected sparse output");
    };
    assert!(empty.is_complex());
    assert_eq!(empty.numeric_dtype(), Some(NumericDType::F32));
    assert_eq!(empty.shape(), vec![0, 1]);
}

#[test]
fn tensor_slice_fast_path_returns_exact_integer_scalar() {
    let tensor =
        Tensor::new_integer(IntegerStorage::I64(vec![i64::MAX]), vec![1, 1]).expect("tensor");
    let result = try_tensor_slice_2d_fast_path(
        &tensor,
        2,
        &[SliceSelector::Colon, SliceSelector::Scalar(1)],
    )
    .expect("fast path")
    .expect("fast path result");
    assert_eq!(result, Value::Int(IntValue::I64(i64::MAX)));
}

#[test]
fn gpu_integer_slice_preserves_class_for_empty_and_nonempty_plans() {
    runmat_accelerate_api::set_thread_provider(None);
    runmat_accelerate_api::clear_provider();
    runmat_accelerate::simple_provider::register_inprocess_provider();
    let provider = runmat_accelerate_api::provider().expect("test provider");
    let _thread_provider = runmat_accelerate_api::ThreadProviderGuard::set(Some(provider));

    {
        let source = provider
            .upload_integer(&runmat_accelerate_api::HostIntegerTensorView {
                data: runmat_accelerate_api::HostIntegerDataView::U64(&[0, 1_u64 << 63, u64::MAX]),
                shape: &[1, 3],
            })
            .expect("upload integer gpu source");

        let nonempty = IndexPlan::new(vec![2, 1], vec![1, 2], vec![2], 1, vec![1, 3]);
        let Value::GpuTensor(gathered) =
            read_gpu_slice_from_plan(&source, &nonempty).expect("gpu integer gather")
        else {
            panic!("expected gpu tensor");
        };
        assert_eq!(
            runmat_accelerate_api::handle_integer_type(&gathered),
            Some(runmat_accelerate_api::IntegerElementType::U64)
        );
        let host = block_on(provider.download_integer(&gathered)).expect("download gathered");
        assert_eq!(host.shape, vec![1, 2]);
        assert_eq!(
            host.data,
            runmat_accelerate_api::HostIntegerDataOwned::U64(vec![u64::MAX, 1_u64 << 63])
        );

        let empty = IndexPlan::new(Vec::new(), vec![1, 0], vec![0], 1, vec![1, 3]);
        let Value::GpuTensor(empty_handle) =
            read_gpu_slice_from_plan(&source, &empty).expect("empty gpu integer slice")
        else {
            panic!("expected gpu tensor");
        };
        assert_eq!(
            runmat_accelerate_api::handle_integer_type(&empty_handle),
            Some(runmat_accelerate_api::IntegerElementType::U64)
        );
        let host = block_on(provider.download_integer(&empty_handle)).expect("download empty");
        assert_eq!(host.shape, vec![1, 0]);
        assert_eq!(
            host.data,
            runmat_accelerate_api::HostIntegerDataOwned::U64(Vec::new())
        );
    }
}

#[test]
fn string_slice_linear_tensor_indices_preserve_selector_shape() {
    let sa = StringArray::new(
        vec![
            "a".to_string(),
            "b".to_string(),
            "c".to_string(),
            "d".to_string(),
        ],
        vec![2, 2],
    )
    .expect("string array");
    let selector = Value::Tensor(Tensor::new(vec![1.0, 3.0], vec![1, 2]).expect("selector tensor"));
    let result = block_on(read_string_slice(&sa, 1, 0, 0, &[selector])).expect("slice");
    match result {
        Value::StringArray(out) => {
            assert_eq!(out.shape, vec![1, 2]);
            assert_eq!(out.data(), vec!["a".to_string(), "c".to_string()]);
        }
        other => panic!("expected string array result, got {other:?}"),
    }
}

#[test]
fn string_slice_colon_then_scalar_selects_column() {
    let sa = StringArray::new(
        vec![
            "a".to_string(),
            "b".to_string(),
            "c".to_string(),
            "d".to_string(),
        ],
        vec![2, 2],
    )
    .expect("string array");
    let result = block_on(read_string_slice(&sa, 2, 0b01, 0, &[Value::Num(2.0)])).expect("slice");
    match result {
        Value::StringArray(out) => {
            assert_eq!(out.shape, vec![2, 1]);
            assert_eq!(out.data(), vec!["c".to_string(), "d".to_string()]);
        }
        other => panic!("expected string array result, got {other:?}"),
    }
}

#[test]
fn tensor_slice_plan_preserves_native_single_storage() {
    let tensor = Tensor::from_f32(vec![1.25, 2.5, 3.75], vec![1, 3]).expect("single tensor");
    let plan = IndexPlan::new(vec![2, 0], vec![1, 2], vec![2], 1, vec![1, 3]);
    let Value::Tensor(out) = read_tensor_slice_from_plan(&tensor, &plan).expect("single slice")
    else {
        panic!("expected native-single tensor result");
    };
    assert_eq!(out.numeric_dtype(), runmat_value::NumericDType::F32);
    assert_eq!(out.shape(), [1, 2]);
    assert_eq!(out.numeric_value_at(0), Some(NumericScalar::F32(3.75)));
    assert_eq!(out.numeric_value_at(1), Some(NumericScalar::F32(1.25)));
}

#[test]
fn tensor_slice_scalar_preserves_native_single_tensor_class() {
    let tensor = Tensor::from_f32(vec![1.25, 2.5], vec![1, 2]).expect("single tensor");
    let plan = IndexPlan::new(vec![1], vec![1, 1], vec![1], 1, vec![1, 2]);
    let Value::Tensor(out) =
        read_tensor_slice_from_plan(&tensor, &plan).expect("single scalar slice")
    else {
        panic!("expected native-single scalar tensor");
    };
    assert_eq!(out.numeric_dtype(), runmat_value::NumericDType::F32);
    assert_eq!(out.numeric_value_at(0), Some(NumericScalar::F32(2.5)));
}

#[test]
fn tensor_slice_plan_shape_mismatch_reports_identifier() {
    let tensor = Tensor::new(vec![10.0, 20.0], vec![1, 2]).expect("tensor");
    let plan = IndexPlan::new(vec![0, 1], vec![1, 1], vec![2], 1, vec![1, 2]);
    let err =
        read_tensor_slice_from_plan(&tensor, &plan).expect_err("shape-mismatch plan should fail");
    assert_eq!(err.identifier(), Some("RunMat:ShapeMismatch"));
}

#[test]
fn string_slice_plan_shape_mismatch_reports_identifier() {
    let sa = StringArray::new(
        vec![
            "a".to_string(),
            "b".to_string(),
            "c".to_string(),
            "d".to_string(),
        ],
        vec![2, 2],
    )
    .expect("string array");
    let plan = IndexPlan::new(vec![0, 1], vec![1, 1], vec![2], 1, vec![2, 2]);
    let err = gather_string_slice(&sa, &plan).expect_err("shape-mismatch plan should fail");
    assert_eq!(err.identifier(), Some("RunMat:ShapeMismatch"));
}

#[test]
fn complex_slice_plan_shape_mismatch_reports_identifier() {
    let ct = ComplexTensor::new(vec![(1.0, 0.0), (2.0, 0.0)], vec![1, 2]).expect("complex");
    let plan = IndexPlan::new(vec![0, 1], vec![1, 1], vec![2], 1, vec![1, 2]);
    let err =
        read_complex_slice_from_plan(&ct, &plan).expect_err("shape-mismatch plan should fail");
    assert_eq!(err.identifier(), Some("RunMat:ShapeMismatch"));
}

#[test]
fn integer_complex_slice_preserves_exact_reordered_and_empty_components() {
    let complex = ComplexTensor::new_integer(
        IntegerComplexStorage::new(
            IntegerStorage::U64(vec![1, 9_223_372_036_854_775_809, u64::MAX]),
            IntegerStorage::U64(vec![7, 8, 9]),
        )
        .unwrap(),
        vec![1, 3],
    )
    .unwrap();
    let reordered = IndexPlan::new(vec![2, 0], vec![1, 2], vec![2], 1, vec![1, 3]);
    let Value::ComplexTensor(result) =
        read_complex_slice_from_plan(&complex, &reordered).expect("typed complex slice")
    else {
        panic!("typed complex selection must remain a complex tensor");
    };
    assert_eq!(result.shape(), [1, 2]);
    assert_eq!(
        result.integer_storage().cloned(),
        Some(
            IntegerComplexStorage::new(
                IntegerStorage::U64(vec![u64::MAX, 1]),
                IntegerStorage::U64(vec![9, 7]),
            )
            .unwrap()
        )
    );

    let scalar = IndexPlan::new(vec![1], vec![1, 1], vec![1], 1, vec![1, 3]);
    let Value::ComplexTensor(result) =
        read_complex_slice_from_plan(&complex, &scalar).expect("typed scalar selection")
    else {
        panic!("typed complex scalar must retain exact complex storage");
    };
    assert_eq!(
        result.integer_storage().cloned(),
        Some(
            IntegerComplexStorage::new(
                IntegerStorage::U64(vec![9_223_372_036_854_775_809]),
                IntegerStorage::U64(vec![8]),
            )
            .unwrap()
        )
    );

    let empty = IndexPlan::new(Vec::new(), vec![0, 1], vec![0], 1, vec![1, 3]);
    let Value::ComplexTensor(result) =
        read_complex_slice_from_plan(&complex, &empty).expect("empty typed selection")
    else {
        panic!("empty typed complex selection must retain its class");
    };
    assert_eq!(
        result.integer_storage().cloned(),
        Some(
            IntegerComplexStorage::new(
                IntegerStorage::U64(Vec::new()),
                IntegerStorage::U64(Vec::new())
            )
            .unwrap()
        )
    );
}

#[test]
fn slice_acceleration_error_mapping_reports_identifier() {
    let err =
        crate::indexing::resident::failure("slice", anyhow::anyhow!("provider failed").into());
    assert_eq!(err.identifier(), Some("RunMat:AccelerationOperationFailed"));
}
