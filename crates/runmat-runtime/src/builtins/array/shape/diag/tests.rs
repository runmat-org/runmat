use super::*;
use crate::builtins::common::test_support;
use futures::executor::block_on;
use runmat_accelerate_api::HostTensorView;
use runmat_value::{IntValue, IntegerComplexStorage};

fn run_diag(value: Value, rest: Vec<Value>) -> BuiltinResult<Value> {
    block_on(diag_builtin(
        value,
        crate::builtins::common::test_support::builtin_arguments(rest),
    ))
}

fn size_vector(rows: usize, cols: usize) -> Value {
    Value::Tensor(Tensor::new(vec![rows as f64, cols as f64], vec![1, 2]).unwrap())
}

#[test]
fn diag_offset_parser_preserves_signed_values_and_rejects_unrepresentable_uint64() {
    assert_eq!(
        scalar_to_isize(&Value::Int(IntValue::I64(-1))).expect("signed offset"),
        -1
    );
    let typed_offset =
        Tensor::new_integer(IntegerStorage::I64(vec![-1]), vec![1, 1]).expect("typed offset");
    assert_eq!(
        scalar_to_isize(&Value::Tensor(typed_offset)).expect("typed tensor offset"),
        -1
    );
    let err = scalar_to_isize(&Value::Int(IntValue::U64(u64::MAX)))
        .expect_err("unrepresentable typed offset must not saturate");
    assert_eq!(err.identifier(), MESSAGE_ID_INVALID_OFFSET.identifier);
    let typed_err =
        Tensor::new_integer(IntegerStorage::U64(vec![u64::MAX]), vec![1, 1]).expect("typed offset");
    let err = scalar_to_isize(&Value::Tensor(typed_err))
        .expect_err("unrepresentable typed tensor offset must not saturate");
    assert_eq!(err.identifier(), MESSAGE_ID_INVALID_OFFSET.identifier);
}

#[test]
fn diag_offset_candidate_reads_typed_integer_storage_without_mirror() {
    let typed_offset =
        Tensor::new_integer(IntegerStorage::I16(vec![-2]), vec![1, 1]).expect("typed offset");

    let offset = block_on(try_parse_offset(&Value::Tensor(typed_offset)))
        .expect("offset parse")
        .expect("typed integer scalar should be an offset candidate");
    assert_eq!(offset, -2);
}

#[test]
fn diag_vector_mode_returns_column_vector() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let value = Value::Tensor(Tensor::new(vec![10.0, 20.0, 30.0], vec![1, 3]).unwrap());
    let out = run_diag(value, vec![Value::from("vector")]).expect("diag");
    let Value::Tensor(tensor) = out else {
        panic!("expected tensor output");
    };
    assert_eq!(tensor.shape(), &[3, 1]);
    assert_eq!(tensor.materialize_f64(), vec![10.0, 20.0, 30.0]);
    let empty = Value::Tensor(Tensor::new(Vec::new(), vec![0, 1]).unwrap());
    let Value::Tensor(out) = run_diag(empty.clone(), Vec::new()).unwrap() else {
        panic!("empty diagonal matrix")
    };
    assert_eq!(out.shape(), &[0, 0]);
    let Value::Tensor(out) = run_diag(empty, vec![Value::from("vector")]).unwrap() else {
        panic!("empty vector mode")
    };
    assert_eq!(out.shape(), &[0, 1]);
}

#[test]
fn diag_vector_size_override_rectangular() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let value = Value::Tensor(Tensor::new(vec![1.0, 2.0], vec![1, 2]).unwrap());
    let out = run_diag(value, vec![size_vector(2, 4)]).expect("diag");
    let Value::Tensor(tensor) = out else {
        panic!("expected tensor output");
    };
    assert_eq!(tensor.shape(), &[2, 4]);
    assert_eq!(
        tensor.materialize_f64(),
        vec![1.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0]
    );
}

#[test]
fn diag_vector_offset_and_size_override() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let value = Value::Tensor(Tensor::new(vec![1.0, 2.0], vec![1, 2]).unwrap());
    let out = run_diag(value, vec![Value::Num(1.0), size_vector(3, 4)]).expect("diag");
    let Value::Tensor(tensor) = out else {
        panic!("expected tensor output");
    };
    assert_eq!(tensor.shape(), &[3, 4]);
    assert_eq!(
        tensor.materialize_f64(),
        vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0]
    );
}

#[test]
fn diag_extracts_subdiagonal() {
    let matrix = Tensor::new(
        vec![1.0, 4.0, 7.0, 2.0, 5.0, 8.0, 3.0, 6.0, 9.0],
        vec![3, 3],
    )
    .unwrap();
    let out = run_diag(Value::Tensor(matrix), vec![Value::Num(-1.0)]).expect("diag");
    let Value::Tensor(tensor) = out else {
        panic!("expected tensor output");
    };
    assert_eq!(tensor.shape(), &[2, 1]);
    assert_eq!(tensor.materialize_f64(), vec![4.0, 8.0]);
}

#[test]
fn diag_preserves_all_exact_integer_classes_for_construction_and_extraction() {
    let storages = [
        IntegerStorage::I8(vec![-2, 7, 9]),
        IntegerStorage::I16(vec![-300, 400, 900]),
        IntegerStorage::I32(vec![i32::MIN, 0, i32::MAX]),
        IntegerStorage::I64(vec![i64::MIN, 0, i64::MAX]),
        IntegerStorage::U8(vec![0, 7, u8::MAX]),
        IntegerStorage::U16(vec![0, 700, u16::MAX]),
        IntegerStorage::U32(vec![0, 9_007_199, u32::MAX]),
        IntegerStorage::U64(vec![0, 9_007_199_254_740_993, u64::MAX]),
    ];

    for storage in storages {
        let values = storage.exact_values();
        let zero = storage.zeros_like(1).value_at(0).expect("integer zero");
        let expected = storage
            .from_exact_values_like(vec![
                values[0].clone(),
                zero.clone(),
                zero.clone(),
                zero.clone(),
                values[1].clone(),
                zero.clone(),
                zero.clone(),
                zero,
                values[2].clone(),
            ])
            .expect("expected diagonal storage");
        let input = Tensor::new_integer(storage.clone(), vec![1, 3]).expect("integer vector");
        let Value::Tensor(matrix) = run_diag(Value::Tensor(input), Vec::new()).expect("diag")
        else {
            panic!("expected exact integer matrix");
        };
        assert_eq!(matrix.shape(), &[3, 3]);
        assert_eq!(matrix.integer_storage(), Some(&expected));

        let Value::Tensor(extracted) =
            run_diag(Value::Tensor(matrix), Vec::new()).expect("diag extract")
        else {
            panic!("expected exact integer vector");
        };
        assert_eq!(extracted.shape(), &[3, 1]);
        assert_eq!(extracted.integer_storage(), Some(&storage));
    }

    let Value::Tensor(scalar) =
        run_diag(Value::Int(IntValue::U64(u64::MAX)), Vec::new()).expect("scalar diag")
    else {
        panic!("expected exact scalar matrix");
    };
    assert_eq!(
        scalar.integer_storage(),
        Some(&IntegerStorage::U64(vec![u64::MAX]))
    );
}

#[test]
fn diag_preserves_native_single_for_construction_and_extraction() {
    let input = Tensor::from_numeric_storage(NumericStorage::F32(vec![1.25, -2.5]), vec![1, 2])
        .expect("single vector");
    let Value::Tensor(matrix) = run_diag(Value::Tensor(input), Vec::new()).expect("diag") else {
        panic!("expected single matrix");
    };
    assert_eq!(matrix.shape(), &[2, 2]);
    assert_eq!(
        matrix
            .clone()
            .into_numeric_storage()
            .expect("matrix storage"),
        NumericStorage::F32(vec![1.25, 0.0, 0.0, -2.5])
    );

    let Value::Tensor(vector) = run_diag(Value::Tensor(matrix), Vec::new()).expect("diag extract")
    else {
        panic!("expected single vector");
    };
    assert_eq!(vector.shape(), &[2, 1]);
    assert_eq!(
        vector.into_numeric_storage().expect("vector storage"),
        NumericStorage::F32(vec![1.25, -2.5])
    );
}

#[test]
fn diag_char_rectangular_and_extract() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let chars = Value::CharArray(CharArray::new_row("ab"));
    let out = run_diag(chars, vec![size_vector(2, 4)]).expect("diag");
    let Value::CharArray(matrix) = out else {
        panic!("expected char output");
    };
    assert_eq!(matrix.rows, 2);
    assert_eq!(matrix.cols, 4);
    assert_eq!(
        matrix.data(),
        runmat_value::encode_utf16_code_units("a    b  ")
    );

    let extracted = run_diag(Value::CharArray(matrix), Vec::new()).expect("diag extract");
    let Value::CharArray(vector) = extracted else {
        panic!("expected char output");
    };
    assert_eq!(vector.rows, 2);
    assert_eq!(vector.cols, 1);
    assert_eq!(vector.data(), runmat_value::encode_utf16_code_units("ab"));
}

#[test]
fn diag_supports_trailing_singleton_dims() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let matrix = Tensor::new(vec![1.0, 0.0, 0.0, 2.0], vec![2, 2, 1, 1]).unwrap();
    let out = run_diag(Value::Tensor(matrix), Vec::new()).expect("diag");
    let Value::Tensor(tensor) = out else {
        panic!("expected tensor output");
    };
    assert_eq!(tensor.shape(), &[2, 1]);
    assert_eq!(tensor.materialize_f64(), vec![1.0, 2.0]);
}

#[test]
fn diag_rejects_non_singleton_trailing_dims() {
    let matrix = Tensor::new(vec![1.0; 8], vec![2, 2, 2]).unwrap();
    let err = run_diag(Value::Tensor(matrix), Vec::new()).expect_err("expected error");
    assert!(
        err.message()
            .contains("only vectors and matrices are supported"),
        "unexpected error: {}",
        err.message()
    );
}

#[test]
fn diag_logical_output_override() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let value = Value::Tensor(Tensor::new(vec![1.0, 0.0, 3.0], vec![1, 3]).unwrap());
    let out = run_diag(value, vec![Value::from("logical")]).expect("diag");
    let Value::LogicalArray(array) = out else {
        panic!("expected logical output");
    };
    assert_eq!(array.shape, vec![3, 3]);
    assert_eq!(array.data, vec![1, 0, 0, 0, 0, 0, 0, 0, 1]);
}

#[test]
fn diag_logical_output_reads_wide_uint64_storage_exactly() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let value =
        Tensor::new_integer(IntegerStorage::U64(vec![u64::MAX, 0, 7]), vec![1, 3]).expect("tensor");

    let out = run_diag(Value::Tensor(value), vec![Value::from("logical")]).expect("diag");
    let Value::LogicalArray(array) = out else {
        panic!("expected logical output");
    };
    assert_eq!(array.shape, vec![3, 3]);
    assert_eq!(array.data, vec![1, 0, 0, 0, 0, 0, 0, 0, 1]);
}

#[test]
fn diag_logical_output_reads_typed_complex_integer_storage_exactly() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let storage = IntegerComplexStorage::new(
        IntegerStorage::I16(vec![0, -3, 0, 0]),
        IntegerStorage::I16(vec![0, 0, 0, 5]),
    )
    .expect("complex integer storage");
    let value = ComplexTensor::new_integer(storage, vec![2, 2]).expect("complex tensor");

    let out = run_diag(Value::ComplexTensor(value), vec![Value::from("logical")]).expect("diag");
    let Value::LogicalArray(array) = out else {
        panic!("expected logical output");
    };
    assert_eq!(array.shape, vec![2, 1]);
    assert_eq!(array.data, vec![0, 1]);
}

#[test]
fn diag_integer_class_overrides_cover_all_classes() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let cases = [
        ("int8", IntegerStorage::I8(vec![2, 0, 0, -3])),
        ("int16", IntegerStorage::I16(vec![2, 0, 0, -3])),
        ("int32", IntegerStorage::I32(vec![2, 0, 0, -3])),
        ("int64", IntegerStorage::I64(vec![2, 0, 0, -3])),
        ("uint8", IntegerStorage::U8(vec![2, 0, 0, 0])),
        ("uint16", IntegerStorage::U16(vec![2, 0, 0, 0])),
        ("uint32", IntegerStorage::U32(vec![2, 0, 0, 0])),
        ("uint64", IntegerStorage::U64(vec![2, 0, 0, 0])),
    ];

    for (class_name, expected) in cases {
        let value = Value::Tensor(Tensor::new(vec![1.5, -2.5], vec![1, 2]).unwrap());
        let out = run_diag(value, vec![Value::from(class_name)]).expect("diag");
        let Value::Tensor(tensor) = out else {
            panic!("expected tensor output for {class_name}");
        };
        assert_eq!(tensor.shape(), &[2, 2]);
        assert_eq!(tensor.integer_storage(), Some(&expected), "{class_name}");
    }
}

#[test]
fn diag_integer_class_override_reads_typed_storage_exactly() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let value = Tensor::new_integer(
        IntegerStorage::U64(vec![u64::MAX, 9_223_372_036_854_775_808]),
        vec![1, 2],
    )
    .expect("tensor");

    let out = run_diag(Value::Tensor(value), vec![Value::from("int64")]).expect("diag");
    let Value::Tensor(tensor) = out else {
        panic!("expected tensor output");
    };
    assert_eq!(tensor.shape(), &[2, 2]);
    assert_eq!(
        tensor.integer_storage(),
        Some(&IntegerStorage::I64(vec![i64::MAX, 0, 0, i64::MAX]))
    );
}

#[test]
fn diag_integer_class_override_casts_complex_storage() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let value = Value::ComplexTensor(
        ComplexTensor::new(vec![(1.5, -2.5), (300.0, 4.5)], vec![1, 2]).unwrap(),
    );

    let out = run_diag(value, vec![Value::from("uint8")]).expect("diag");
    let Value::ComplexTensor(tensor) = out else {
        panic!("expected complex tensor output");
    };
    assert_eq!(tensor.shape(), &[2, 2]);
    let storage = tensor.integer_storage().expect("complex integer storage");
    assert_eq!(storage.real(), &IntegerStorage::U8(vec![2, 0, 0, u8::MAX]));
    assert_eq!(storage.imag(), &IntegerStorage::U8(vec![0, 0, 0, 5]));
}

#[test]
fn diag_double_override_from_logical_input() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let logical = LogicalArray::new(vec![1, 0], vec![1, 2]).unwrap();
    let out = run_diag(Value::LogicalArray(logical), vec![Value::from("double")]).expect("diag");
    let Value::Tensor(tensor) = out else {
        panic!("expected tensor output");
    };
    assert_eq!(tensor.shape(), &[2, 2]);
    assert_eq!(tensor.materialize_f64(), vec![1.0, 0.0, 0.0, 0.0]);
}

#[test]
fn diag_double_override_changes_typed_and_complex_storage_to_double() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let integer =
        Tensor::new_integer(IntegerStorage::U64(vec![u64::MAX]), vec![1, 1]).expect("integer");
    let Value::Tensor(integer_output) =
        run_diag(Value::Tensor(integer), vec![Value::from("double")]).expect("double")
    else {
        panic!("expected real double tensor");
    };
    assert_eq!(integer_output.numeric_dtype(), NumericDType::F64);
    assert!(integer_output.integer_storage().is_none());

    let complex = ComplexTensor::from_f32(vec![(1.0, 2.0)], vec![1, 1]).unwrap();
    let Value::ComplexTensor(complex_output) =
        run_diag(Value::ComplexTensor(complex), vec![Value::from("double")])
            .expect("complex double")
    else {
        panic!("expected complex double tensor");
    };
    assert_eq!(complex_output.numeric_dtype(), NumericDType::F64);
}

#[test]
fn diag_like_scalar_and_typed_prototypes_preserve_requested_class() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let value = || Value::Tensor(Tensor::new(vec![2.0, 3.0], vec![1, 2]).unwrap());
    let Value::Tensor(scalar_like) = run_diag(
        value(),
        vec![Value::from("like"), Value::Int(IntValue::U16(0))],
    )
    .expect("scalar integer like") else {
        panic!("expected uint16 tensor");
    };
    assert_eq!(
        scalar_like.integer_storage(),
        Some(&IntegerStorage::U16(vec![2, 0, 0, 3]))
    );

    let prototype = Tensor::new_integer(IntegerStorage::I8(vec![0]), vec![1, 1]).unwrap();
    let Value::Tensor(typed_like) =
        run_diag(value(), vec![Value::from("like"), Value::Tensor(prototype)])
            .expect("typed tensor like")
    else {
        panic!("expected int8 tensor");
    };
    assert_eq!(
        typed_like.integer_storage(),
        Some(&IntegerStorage::I8(vec![2, 0, 0, 3]))
    );
}

#[test]
fn diag_integer_to_complex_like_requires_exact_float_representation() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let wide =
        Tensor::new_integer(IntegerStorage::U64(vec![9_007_199_254_740_993]), vec![1, 1]).unwrap();
    let error = run_diag(
        Value::Tensor(wide),
        vec![Value::from("like"), Value::Complex(0.0, 1.0)],
    )
    .expect_err("inexact integer-to-complex double conversion rejects");
    assert_eq!(error.identifier(), DIAG_ERROR_INVALID_INPUT.identifier);
    assert!(error.message().contains("exactly representable as double"));

    let single_proto = ComplexTensor::from_f32(vec![(0.0, 0.0)], vec![1, 1]).unwrap();
    let exact_f64_but_not_f32 =
        Tensor::new_integer(IntegerStorage::U32(vec![16_777_217]), vec![1, 1]).unwrap();
    let error = run_diag(
        Value::Tensor(exact_f64_but_not_f32),
        vec![Value::from("like"), Value::ComplexTensor(single_proto)],
    )
    .expect_err("inexact integer-to-complex single conversion rejects");
    assert!(error.message().contains("exactly representable as single"));
}

#[test]
fn diag_like_logical_output() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let value = Value::Tensor(Tensor::new(vec![2.0, 0.0], vec![1, 2]).unwrap());
    let out = run_diag(value, vec![Value::from("like"), Value::Bool(true)]).expect("diag");
    let Value::LogicalArray(array) = out else {
        panic!("expected logical output");
    };
    assert_eq!(array.shape, vec![2, 2]);
    assert_eq!(array.data, vec![1, 0, 0, 0]);
}

#[test]
fn diag_like_logical_reads_typed_integer_storage_exactly() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let value = Tensor::new_integer(
        IntegerStorage::U64(vec![0, 9_007_199_254_740_993]),
        vec![1, 2],
    )
    .expect("tensor");

    let out = run_diag(
        Value::Tensor(value),
        vec![Value::from("like"), Value::Bool(true)],
    )
    .expect("diag");
    let Value::LogicalArray(array) = out else {
        panic!("expected logical output");
    };
    assert_eq!(array.shape, vec![2, 2]);
    assert_eq!(array.data, vec![0, 0, 0, 1]);
}

#[test]
fn diag_like_complex_output() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let value = Value::Tensor(Tensor::new(vec![2.0, 0.0], vec![1, 2]).unwrap());
    let out = run_diag(value, vec![Value::from("like"), Value::Complex(1.0, 2.0)]).expect("diag");
    let Value::ComplexTensor(tensor) = out else {
        panic!("expected complex tensor output");
    };
    assert_eq!(tensor.shape(), &[2, 2]);
    assert_eq!(
        tensor.materialize_f64(),
        vec![(2.0, 0.0), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0)]
    );
}

#[test]
fn diag_like_complex_reads_typed_integer_storage_exactly() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let tensor = Tensor::new_integer(IntegerStorage::I64(vec![-3, 5]), vec![1, 2]).expect("tensor");
    let out = run_diag(
        Value::Tensor(tensor),
        vec![Value::from("like"), Value::Complex(1.0, 2.0)],
    )
    .expect("diag");
    let Value::ComplexTensor(tensor) = out else {
        panic!("expected complex tensor output");
    };
    assert_eq!(tensor.shape(), &[2, 2]);
    assert_eq!(
        tensor.materialize_f64(),
        vec![(-3.0, 0.0), (0.0, 0.0), (0.0, 0.0), (5.0, 0.0)]
    );
}

#[test]
fn diag_resident_like_uses_prototype_owner_device_storage_and_precision() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    test_support::with_test_provider(|provider| {
        let proto_tensor = Tensor::new(vec![0.0], vec![1, 1]).unwrap();
        let view = HostTensorView {
            data: &proto_tensor.materialize_f64(),
            shape: proto_tensor.shape(),
        };
        let proto = provider.upload(&view).expect("upload");

        let value = Value::Tensor(Tensor::new(vec![1.0, 2.0], vec![1, 2]).unwrap());
        let output = run_diag(
            value,
            vec![Value::from("like"), Value::GpuTensor(proto.clone())],
        )
        .expect("resident like");
        let Value::GpuTensor(output) = output else {
            panic!("expected resident result");
        };
        assert_eq!(output.device_id(), proto.device_id());
        assert_eq!(
            runmat_accelerate_api::handle_storage(&output),
            GpuTensorStorage::Real
        );
        assert_eq!(
            runmat_accelerate_api::handle_precision(&output),
            Some(provider.precision())
        );
        assert!(runmat_accelerate_api::same_provider_instance(
            runmat_accelerate_api::provider_for_handle(&output).unwrap(),
            provider
        ));
        let gathered = test_support::gather(Value::GpuTensor(output.clone())).unwrap();
        assert_eq!(gathered.materialize_f64(), vec![1.0, 0.0, 0.0, 2.0]);

        drop(proto);

        drop(output);
    });
}

#[test]
fn diag_resident_fallback_preserves_paired_uint64_without_like() {
    test_support::with_test_provider(|provider| {
        let wide = (1u64 << 53) + 1;
        let host = ComplexTensor::new_integer(
            runmat_value::IntegerComplexStorage::new(
                IntegerStorage::U64(vec![wide, u64::MAX]),
                IntegerStorage::U64(vec![u64::MAX, wide]),
            )
            .unwrap(),
            vec![2, 1],
        )
        .unwrap();
        let input = gpu_helpers::upload_complex_tensor(provider, &host).unwrap();
        let value = run_diag(Value::GpuTensor(input.clone()), Vec::new()).unwrap();
        let Value::GpuTensor(output) = &value else {
            panic!("resident paired diagonal")
        };
        assert!(!output.shares_allocation_with(&input));
        assert_eq!(
            output.physical().element_type(),
            runmat_accelerate_api::NumericElementType::U64
        );
        let Value::ComplexTensor(result) =
            block_on(gpu_helpers::gather_value_async(&value)).unwrap()
        else {
            panic!("paired host output")
        };
        assert_eq!(result.shape(), &[2, 2]);
        let storage = result.integer_storage().unwrap();
        assert_eq!(
            storage.real(),
            &IntegerStorage::U64(vec![wide, 0, 0, u64::MAX])
        );
        assert_eq!(
            storage.imag(),
            &IntegerStorage::U64(vec![u64::MAX, 0, 0, wide])
        );
        let Value::ComplexTensor(original) =
            block_on(gpu_helpers::gather_value_async(&Value::GpuTensor(input))).unwrap()
        else {
            panic!("paired original")
        };
        assert_eq!(original.integer_storage(), host.integer_storage());
    });
}

#[test]
fn diag_resident_like_preserves_exact_paired_complex_integer_storage() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    test_support::with_test_provider(|provider| {
        let wide = (1_u64 << 53) + 1;
        let prototype = ComplexTensor::new_integer(
            IntegerComplexStorage::new(IntegerStorage::U64(vec![0]), IntegerStorage::U64(vec![0]))
                .expect("paired prototype storage"),
            vec![1, 1],
        )
        .expect("paired prototype");
        let prototype = gpu_helpers::upload_complex_tensor(provider, &prototype)
            .expect("upload paired prototype");
        let input = ComplexTensor::new_integer(
            IntegerComplexStorage::new(
                IntegerStorage::U64(vec![wide, u64::MAX]),
                IntegerStorage::U64(vec![u64::MAX, wide]),
            )
            .expect("paired input storage"),
            vec![1, 2],
        )
        .expect("paired input");
        let output = run_diag(
            Value::ComplexTensor(input),
            vec![Value::from("like"), Value::GpuTensor(prototype.clone())],
        )
        .expect("resident paired diag");
        let Value::GpuTensor(output) = output else {
            panic!("expected resident paired result");
        };
        assert_eq!(
            runmat_accelerate_api::handle_storage(&output),
            GpuTensorStorage::ComplexInterleaved
        );
        assert_eq!(
            runmat_accelerate_api::handle_integer_type(&output),
            Some(runmat_accelerate_api::IntegerElementType::U64)
        );
        let gathered = futures::executor::block_on(gpu_helpers::gather_value_async(
            &Value::GpuTensor(output.clone()),
        ))
        .expect("gather paired diag");
        let Value::ComplexTensor(gathered) = gathered else {
            panic!("expected paired diag tensor");
        };
        let storage = gathered.integer_storage().expect("paired storage");
        assert_eq!(
            storage.real(),
            &IntegerStorage::U64(vec![wide, 0, 0, u64::MAX])
        );
        assert_eq!(
            storage.imag(),
            &IntegerStorage::U64(vec![u64::MAX, 0, 0, wide])
        );

        drop(prototype);

        drop(output);
    });
}

#[test]
fn diag_resident_logical_like_preserves_logical_metadata() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    test_support::with_test_provider(|provider| {
        let proto = provider
            .upload_logical(&runmat_accelerate_api::HostLogicalTensorView {
                data: &[0],
                shape: &[1, 1],
            })
            .expect("logical upload");

        let value = Value::Tensor(Tensor::new(vec![1.0, 0.0], vec![1, 2]).unwrap());
        let output = run_diag(
            value,
            vec![Value::from("like"), Value::GpuTensor(proto.clone())],
        )
        .expect("logical resident like");
        let Value::GpuTensor(output) = output else {
            panic!("expected resident logical result");
        };
        assert!(runmat_accelerate_api::handle_is_logical(&output));
        assert_eq!(output.device_id(), proto.device_id());
        assert!(runmat_accelerate_api::same_provider_instance(
            runmat_accelerate_api::provider_for_handle(&output).unwrap(),
            provider
        ));

        drop(proto);

        drop(output);
    });
}

#[test]
fn diag_gpu_native_vector_paths_stay_resident() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    test_support::with_test_provider(|provider| {
        let vector = Tensor::new(vec![1.0, 2.0], vec![1, 2]).unwrap();
        let handle = provider
            .upload(&HostTensorView {
                data: &vector.materialize_f64(),
                shape: vector.shape(),
            })
            .expect("upload");

        let square = run_diag(Value::GpuTensor(handle.clone()), Vec::new()).expect("diag");
        assert!(
            matches!(square, Value::GpuTensor(_)),
            "native diag(gpuArray(vector)) should remain resident"
        );
        let gathered = test_support::gather(square).expect("gather square");
        assert_eq!(gathered.shape(), &[2, 2]);
        assert_eq!(gathered.materialize_f64(), vec![1.0, 0.0, 0.0, 2.0]);

        let rectangular = run_diag(
            Value::GpuTensor(handle),
            vec![Value::Num(1.0), size_vector(3, 4)],
        )
        .expect("diag rectangular");
        assert!(
            matches!(rectangular, Value::GpuTensor(_)),
            "rectangular diag(gpuArray(vector), k, sz) should remain resident"
        );
        let gathered = test_support::gather(rectangular).expect("gather rectangular");
        assert_eq!(gathered.shape(), &[3, 4]);
        assert_eq!(
            gathered.materialize_f64(),
            vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0]
        );
    });
}

#[test]
fn diag_resident_f32_double_override_returns_true_f64_storage() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    test_support::with_test_provider(|provider| {
        let input = Tensor::from_f32(vec![1.0, 2.0], vec![1, 2]).unwrap();
        let input_handle = gpu_helpers::upload_tensor(provider, &input).unwrap();
        let output = run_diag(
            Value::GpuTensor(input_handle.clone()),
            vec![Value::from("double")],
        )
        .expect("resident double override");
        let Value::GpuTensor(output) = output else {
            panic!("expected resident double result");
        };
        assert_eq!(
            runmat_accelerate_api::handle_precision(&output),
            Some(ProviderPrecision::F64)
        );
        assert!(runmat_accelerate_api::handle_integer_type(&output).is_none());
        assert!(!runmat_accelerate_api::handle_is_logical(&output));
        let gathered = test_support::gather(Value::GpuTensor(output.clone())).unwrap();
        assert_eq!(gathered.numeric_dtype(), NumericDType::F64);

        drop(input_handle);

        drop(output);
    });
}

#[test]
fn diag_gpu_matrix_extract_and_logical_metadata_stay_resident() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    test_support::with_test_provider(|provider| {
        let matrix = Tensor::new(
            vec![1.0, 4.0, 7.0, 2.0, 5.0, 8.0, 3.0, 6.0, 9.0],
            vec![3, 3],
        )
        .unwrap();
        let handle = provider
            .upload(&HostTensorView {
                data: &matrix.materialize_f64(),
                shape: matrix.shape(),
            })
            .expect("upload matrix");
        let extracted =
            run_diag(Value::GpuTensor(handle), vec![Value::Num(-1.0)]).expect("diag extract");
        assert!(
            matches!(extracted, Value::GpuTensor(_)),
            "diag(gpuArray(matrix), k) should remain resident"
        );
        let gathered = test_support::gather(extracted).expect("gather extracted");
        assert_eq!(gathered.shape(), &[2, 1]);
        assert_eq!(gathered.materialize_f64(), vec![4.0, 8.0]);

        let logical_handle = provider
            .upload_logical(&runmat_accelerate_api::HostLogicalTensorView {
                data: &[1, 0],
                shape: &[1, 2],
            })
            .unwrap();
        // This reference provider encodes logical payloads in native F64;
        // the logical class is independent of its physical encoding.
        assert_eq!(
            runmat_accelerate_api::handle_precision(&logical_handle),
            Some(ProviderPrecision::F64)
        );
        let logical_out = run_diag(
            Value::GpuTensor(logical_handle),
            vec![Value::from("logical")],
        )
        .expect("logical diag");
        let Value::GpuTensor(logical_result) = logical_out else {
            panic!("expected logical gpu tensor output");
        };
        assert!(runmat_accelerate_api::handle_is_logical(&logical_result));
        assert_eq!(
            runmat_accelerate_api::handle_precision(&logical_result),
            Some(ProviderPrecision::F64)
        );
        let gathered =
            test_support::gather(Value::GpuTensor(logical_result)).expect("gather logical");
        assert_eq!(gathered.shape(), &[2, 2]);
        assert_eq!(gathered.materialize_f64(), vec![1.0, 0.0, 0.0, 0.0]);
    });
}

#[test]
#[cfg(feature = "wgpu")]
fn diag_wgpu_rectangular_and_extract_paths_stay_resident() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    if runmat_accelerate::backend::wgpu::provider::register_wgpu_provider(
        runmat_accelerate::backend::wgpu::provider::WgpuProviderOptions::default(),
    )
    .is_err()
    {
        return;
    }
    let Some(provider) = runmat_accelerate_api::provider() else {
        return;
    };
    let vector = Tensor::new(vec![3.0, 5.0, 7.0], vec![3, 1]).unwrap();
    let handle = provider
        .upload(&HostTensorView {
            data: &vector.materialize_f64(),
            shape: vector.shape(),
        })
        .expect("upload vector");
    let placed = run_diag(
        Value::GpuTensor(handle),
        vec![Value::Num(-1.0), size_vector(5, 3)],
    )
    .expect("diag placed");
    assert!(matches!(placed, Value::GpuTensor(_)));
    let gathered = test_support::gather(placed).expect("gather placed");
    assert_eq!(gathered.shape(), &[5, 3]);
    assert_eq!(
        gathered.materialize_f64(),
        vec![0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 7.0, 0.0]
    );

    let matrix = Tensor::new(
        vec![1.0, 4.0, 7.0, 2.0, 5.0, 8.0, 3.0, 6.0, 9.0],
        vec![3, 3],
    )
    .unwrap();
    let handle = provider
        .upload(&HostTensorView {
            data: &matrix.materialize_f64(),
            shape: matrix.shape(),
        })
        .expect("upload matrix");
    let extracted =
        run_diag(Value::GpuTensor(handle), vec![Value::Num(1.0)]).expect("diag extract");
    assert!(matches!(extracted, Value::GpuTensor(_)));
    let gathered = test_support::gather(extracted).expect("gather extracted");
    assert_eq!(gathered.shape(), &[2, 1]);
    assert_eq!(gathered.materialize_f64(), vec![2.0, 6.0]);

    let matrix = Tensor::new(
        vec![1.0, 4.0, 7.0, 2.0, 5.0, 8.0, 3.0, 6.0, 9.0],
        vec![3, 3],
    )
    .unwrap();
    let handle = provider
        .upload(&HostTensorView {
            data: &matrix.materialize_f64(),
            shape: matrix.shape(),
        })
        .expect("upload matrix");
    let empty = run_diag(Value::GpuTensor(handle), vec![Value::Num(10.0)]).expect("diag empty");
    assert!(matches!(empty, Value::GpuTensor(_)));
    let gathered = test_support::gather(empty).expect("gather empty");
    assert_eq!(gathered.shape(), &[0, 1]);
    assert!(gathered.materialize_f64().is_empty());
}

#[test]
fn diag_vector_mode_rejects_matrix_input() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let matrix = Value::Tensor(Tensor::new(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]).unwrap());
    let err = run_diag(matrix, vec![Value::from("vector")]).expect_err("expected error");
    assert!(
        err.message().contains("'vector' requires a vector input"),
        "unexpected error: {}",
        err.message()
    );
}

#[test]
fn diag_vector_mode_rejects_offset_combo() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let vector = Value::Tensor(Tensor::new(vec![1.0, 2.0], vec![1, 2]).unwrap());
    let err =
        run_diag(vector, vec![Value::Num(1.0), Value::from("vector")]).expect_err("expected error");
    assert!(
        err.message()
            .contains("'vector' cannot be combined with offsets or size overrides"),
        "unexpected error: {}",
        err.message()
    );
}

#[test]
fn diag_reports_invalid_offset_type() {
    let vector = Value::Tensor(Tensor::new(vec![1.0, 2.0], vec![1, 2]).unwrap());
    let err = run_diag(vector, vec![Value::CharArray(CharArray::new_row("oops"))])
        .expect_err("expected error");
    assert!(
        err.message().contains("unrecognised option")
            || err
                .message()
                .contains("diagonal offset must be a numeric scalar"),
        "unexpected error: {}",
        err.message()
    );
    assert!(
        err.identifier() == DIAG_ERROR_INVALID_INPUT.identifier
            || err.identifier() == DIAG_ERROR_INVALID_OFFSET.identifier,
        "unexpected identifier: {:?}",
        err.identifier()
    );
}

#[test]
fn diag_resident_integer_fallback_preserves_all_classes_values_and_owner() {
    test_support::with_test_provider(|provider| {
        for storage in [
            IntegerStorage::I8(vec![-2, 7]),
            IntegerStorage::I16(vec![-300, 400]),
            IntegerStorage::I32(vec![i32::MIN, i32::MAX]),
            IntegerStorage::I64(vec![i64::MIN, i64::MAX]),
            IntegerStorage::U8(vec![0, u8::MAX]),
            IntegerStorage::U16(vec![0, u16::MAX]),
            IntegerStorage::U32(vec![0, u32::MAX]),
            IntegerStorage::U64(vec![9_007_199_254_740_993, u64::MAX]),
        ] {
            let input = Tensor::new_integer(storage.clone(), vec![1, 2]).unwrap();
            let input_handle = gpu_helpers::upload_tensor(provider, &input).unwrap();
            let input_for_cleanup = input_handle.clone();
            let output = run_diag(Value::GpuTensor(input_handle), Vec::new()).unwrap();
            let Value::GpuTensor(output_handle) = output else {
                panic!("expected resident integer result");
            };
            let owner =
                runmat_accelerate_api::provider_for_handle(&output_handle).expect("output owner");
            assert!(runmat_accelerate_api::same_provider_instance(
                owner, provider
            ));
            assert_eq!(
                runmat_accelerate_api::handle_integer_type(&output_handle),
                runmat_accelerate_api::handle_integer_type(&input_for_cleanup)
            );
            let gathered = test_support::gather(Value::GpuTensor(output_handle.clone()))
                .expect("exact gather");
            assert_eq!(gathered.shape(), &[2, 2]);
            let zero = storage.zeros_like(1).value_at(0).unwrap();
            let values = storage.exact_values();
            let expected = storage
                .from_exact_values_like(vec![
                    values[0].clone(),
                    zero.clone(),
                    zero,
                    values[1].clone(),
                ])
                .unwrap();
            assert_eq!(gathered.integer_storage(), Some(&expected));

            drop(input_for_cleanup);

            drop(output_handle);
        }
    });
}

#[test]
fn diag_complex_fallback_restores_originating_provider() {
    test_support::with_test_provider(|provider| {
        let tensor = ComplexTensor::from_f32(vec![(1.0, 2.0), (3.0, 4.0)], vec![1, 2]).unwrap();
        let input = gpu_helpers::upload_complex_tensor(provider, &tensor).unwrap();
        let input_for_cleanup = input.clone();
        let output = run_diag(Value::GpuTensor(input), Vec::new()).unwrap();
        let Value::GpuTensor(output) = output else {
            panic!("expected resident complex result");
        };
        assert_eq!(
            runmat_accelerate_api::handle_storage(&output),
            GpuTensorStorage::ComplexInterleaved
        );
        assert_eq!(
            runmat_accelerate_api::handle_precision(&output),
            Some(ProviderPrecision::F32)
        );
        assert!(runmat_accelerate_api::same_provider_instance(
            runmat_accelerate_api::provider_for_handle(&output).unwrap(),
            provider
        ));

        drop(input_for_cleanup);

        drop(output);
    });
}

#[test]
fn diag_extensions_and_resident_controls_are_strictly_bounded() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
    let vector = || Value::Tensor(Tensor::new(vec![1.0, 2.0], vec![1, 2]).unwrap());
    let size_err = run_diag(vector(), vec![size_vector(2, 3)]).unwrap_err();
    assert_eq!(
        size_err.identifier.as_deref(),
        Some("RunMat:compatibility:DiagExplicitSizeExtension")
    );
    let class_err = run_diag(vector(), vec![Value::from("uint8")]).unwrap_err();
    assert_eq!(
        class_err.identifier.as_deref(),
        Some("RunMat:compatibility:DiagOutputClassExtension")
    );
    let trailing = Tensor::new(vec![1.0, 2.0], vec![1, 2, 1]).unwrap();
    let trailing_err = run_diag(Value::Tensor(trailing), Vec::new()).unwrap_err();
    assert_eq!(
        trailing_err.identifier.as_deref(),
        Some("RunMat:compatibility:DiagTrailingSingletonDimensionsExtension")
    );
    let resident_control = Value::GpuTensor(
        runmat_accelerate_api::test_support::TestAllocationOwner::new()
            .allocate_zeroed(
                vec![1, 1],
                runmat_accelerate_api::NumericElementType::F64,
                runmat_accelerate_api::GpuTensorStorage::Real,
            )
            .expect("genuine unregistered allocation")
            .handle,
    );
    let control_err = run_diag(vector(), vec![resident_control]).unwrap_err();
    assert_eq!(
        control_err.identifier(),
        MESSAGE_ID_INVALID_INPUT.identifier
    );
    let resident_like = Value::GpuTensor(
        runmat_accelerate_api::test_support::TestAllocationOwner::new()
            .allocate_zeroed(
                vec![1, 1],
                runmat_accelerate_api::NumericElementType::F64,
                runmat_accelerate_api::GpuTensorStorage::Real,
            )
            .expect("genuine unregistered allocation")
            .handle,
    );
    let like_err = run_diag(vector(), vec![Value::from("like"), resident_like]).unwrap_err();
    assert_eq!(like_err.identifier(), DIAG_LIKE_EXTENSION.error_identifier);
}

#[test]
fn diag_descriptor_declares_only_public_forms_and_integer_contract() {
    assert_eq!(DIAG_DESCRIPTOR.signatures.len(), 9);
    assert_eq!(DIAG_EXTENSIONS.len(), 5);
    assert_eq!(DIAG_INTEGER_CAPABILITIES.len(), 2);
}
