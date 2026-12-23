use super::*;
use crate::builtins::common::test_support;
use futures::executor::block_on;
use runmat_accelerate_api::{GpuTensorStorage, HostTensorView, ProviderPrecision};
use runmat_value::{CharArray, IntValue, IntegerStorage};

fn call(first: Value, rest: Vec<Value>) -> BuiltinResult<Value> {
    let rest = crate::call::BuiltinArguments::from_borrowed(&rest, None)?;
    block_on(pagemtimes_builtin(first, rest))
}

fn tensor(data: Vec<f64>, shape: Vec<usize>) -> Value {
    Value::Tensor(Tensor::new(data, shape).unwrap())
}

fn expect_tensor(value: Value) -> Tensor {
    match value {
        Value::Tensor(tensor) => tensor,
        Value::Num(n) => Tensor::new(vec![n], vec![1, 1]).unwrap(),
        other => panic!("expected tensor, got {other:?}"),
    }
}

#[test]
fn descriptor_has_documented_forms() {
    let labels: Vec<&str> = PAGEMTIMES_DESCRIPTOR
        .signatures
        .iter()
        .map(|signature| signature.label)
        .collect();
    assert!(labels.contains(&"Z = pagemtimes(X, Y)"));
    assert!(labels.contains(&"Z = pagemtimes(X, transpX, Y, transpY)"));
}

#[test]
fn multiplies_matching_3d_pages() {
    let lhs = tensor(
        vec![
            1.0, 2.0, 3.0, 4.0, // page 1
            5.0, 6.0, 7.0, 8.0, // page 2
        ],
        vec![2, 2, 2],
    );
    let rhs = tensor(
        vec![
            10.0, 20.0, 30.0, 40.0, // page 1
            50.0, 60.0, 70.0, 80.0, // page 2
        ],
        vec![2, 2, 2],
    );
    let out = expect_tensor(call(lhs, vec![rhs]).unwrap());
    assert_eq!(out.shape(), [2, 2, 2]);
    assert_eq!(
        out.materialize_f64(),
        vec![70.0, 100.0, 150.0, 220.0, 670.0, 780.0, 910.0, 1060.0]
    );
}

#[test]
fn typed_integer_pages_read_exact_storage_and_return_double() {
    let _extensions = crate::compatibility::push_runmat_extensions_enabled(true);
    let lhs = Tensor::new_integer(
        IntegerStorage::I16(vec![
            1, 2, 3, 4, // page 1
            5, 6, 7, 8, // page 2
        ]),
        vec![2, 2, 2],
    )
    .unwrap();
    let rhs = Tensor::new_integer(
        IntegerStorage::U16(vec![
            10, 20, 30, 40, // page 1
            50, 60, 70, 80, // page 2
        ]),
        vec![2, 2, 2],
    )
    .unwrap();
    let out = expect_tensor(call(Value::Tensor(lhs), vec![Value::Tensor(rhs)]).unwrap());
    assert_eq!(out.shape(), [2, 2, 2]);
    assert_eq!(out.numeric_dtype(), NumericDType::F64);
    assert!(out.integer_storage().is_none());
    assert_eq!(
        out.materialize_f64(),
        vec![70.0, 100.0, 150.0, 220.0, 670.0, 780.0, 910.0, 1060.0]
    );
}

#[test]
fn mixed_single_and_integer_pages_return_double_from_exact_storage() {
    let _extensions = crate::compatibility::push_runmat_extensions_enabled(true);
    let lhs =
        Tensor::new_with_dtype(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2], NumericDType::F32).unwrap();
    let rhs = Tensor::new_integer(IntegerStorage::U16(vec![5, 7, 6, 8]), vec![2, 2]).unwrap();

    let out = expect_tensor(call(Value::Tensor(lhs), vec![Value::Tensor(rhs)]).unwrap());
    assert_eq!(out.shape(), [2, 2]);
    assert_eq!(out.numeric_dtype(), NumericDType::F64);
    assert_eq!(out.materialize_f64(), vec![26.0, 38.0, 30.0, 44.0]);
}

#[test]
fn resident_integer_pages_gate_then_use_checked_owner_fallback() {
    test_support::with_test_provider(|provider| {
        let input = Tensor::new_integer(IntegerStorage::U16(vec![1, 0, 0, 2]), vec![2, 2]).unwrap();
        let handle = gpu_helpers::upload_tensor(provider, &input).expect("integer upload");
        {
            let _strict = crate::compatibility::push_runmat_extensions_enabled(false);
            let err = call(
                Value::GpuTensor(handle.clone()),
                vec![Value::GpuTensor(handle.clone())],
            )
            .expect_err("strict mode must gate resident integer input");
            assert_eq!(
                err.identifier(),
                PAGEMTIMES_INTEGER_INPUT_EXTENSION.error_identifier
            );
        }
        let _runmat = crate::compatibility::push_runmat_extensions_enabled(true);
        let Value::GpuTensor(output) = call(
            Value::GpuTensor(handle.clone()),
            vec![Value::GpuTensor(handle)],
        )
        .expect("resident pagemtimes") else {
            panic!("resident fallback must restore output");
        };
        assert_eq!(runmat_accelerate_api::handle_integer_type(&output), None);
        let gathered = test_support::gather(Value::GpuTensor(output)).expect("gather output");
        assert_eq!(gathered.materialize_f64(), vec![1.0, 0.0, 0.0, 4.0]);
    });
}

#[test]
fn broadcasts_matrix_across_pages() {
    let lhs = tensor(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]);
    let rhs = tensor(
        vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0],
        vec![2, 2, 2],
    );
    let out = expect_tensor(call(lhs, vec![rhs]).unwrap());
    assert_eq!(out.shape(), [2, 2, 2]);
    assert_eq!(
        out.materialize_f64(),
        vec![70.0, 100.0, 150.0, 220.0, 230.0, 340.0, 310.0, 460.0]
    );
}

#[test]
fn expands_multiple_page_dimensions_by_position() {
    let lhs =
        Value::Tensor(Tensor::new((1..=12).map(|v| v as f64).collect(), vec![2, 2, 1, 3]).unwrap());
    let rhs =
        Value::Tensor(Tensor::new((1..=16).map(|v| v as f64).collect(), vec![2, 2, 4, 1]).unwrap());
    let out = expect_tensor(call(lhs, vec![rhs]).unwrap());
    assert_eq!(out.shape(), [2, 2, 4, 3]);
    let values = out.materialize_f64();
    assert_eq!(values.len(), 2 * 2 * 4 * 3);
    assert_eq!(&values[0..4], &[7.0, 10.0, 15.0, 22.0]);
    assert_eq!(&values[44..48], &[271.0, 298.0, 311.0, 342.0]);
}

#[test]
fn scalar_left_scales_each_page() {
    let rhs = tensor(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], vec![2, 2, 2]);
    let out = expect_tensor(call(Value::Num(2.5), vec![rhs]).unwrap());
    assert_eq!(out.shape(), [2, 2, 2]);
    assert_eq!(
        out.materialize_f64(),
        vec![2.5, 5.0, 7.5, 10.0, 12.5, 15.0, 17.5, 20.0]
    );
}

#[test]
fn scalar_right_scales_each_page() {
    let lhs = tensor(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], vec![2, 2, 2]);
    let out = expect_tensor(call(lhs, vec![Value::Num(-2.0)]).unwrap());
    assert_eq!(out.shape(), [2, 2, 2]);
    assert_eq!(
        out.materialize_f64(),
        vec![-2.0, -4.0, -6.0, -8.0, -10.0, -12.0, -14.0, -16.0]
    );
}

#[test]
fn supports_transpose_flags() {
    let lhs = tensor(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]);
    let rhs = tensor(vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0], vec![2, 3]);
    let out = expect_tensor(
        call(
            lhs,
            vec![
                Value::CharArray(CharArray::new_row("transpose")),
                rhs,
                Value::String("none".to_string().into()),
            ],
        )
        .unwrap(),
    );
    assert_eq!(out.shape(), [3, 3]);
    assert_eq!(
        out.materialize_f64(),
        vec![23.0, 53.0, 83.0, 29.0, 67.0, 105.0, 35.0, 81.0, 127.0]
    );
}

#[test]
fn ctranspose_conjugates_complex_pages() {
    let lhs = ComplexTensor::new(vec![(1.0, 1.0), (2.0, -1.0)], vec![2, 1]).unwrap();
    let rhs = ComplexTensor::new(vec![(3.0, 2.0), (4.0, -3.0)], vec![2, 1]).unwrap();
    let out = call(
        Value::ComplexTensor(lhs),
        vec![
            Value::String("ctranspose".to_string().into()),
            Value::ComplexTensor(rhs),
            Value::String("none".to_string().into()),
        ],
    )
    .unwrap();
    match out {
        Value::Complex(re, im) => {
            assert!((re - 16.0).abs() < 1e-12);
            assert!((im + 3.0).abs() < 1e-12);
        }
        other => panic!("expected complex scalar, got {other:?}"),
    }
}

#[test]
fn complex_single_page_products_retain_class_until_a_double_operand_enters() {
    let identity_single = ComplexTensor::from_f32(
        vec![(1.0, 0.0), (0.0, 0.0), (0.0, 0.0), (1.0, 0.0)],
        vec![2, 2],
    )
    .unwrap();
    let rhs_single = ComplexTensor::from_f32(
        vec![(1.5, -2.0), (3.0, 0.5), (4.0, 1.0), (-1.0, 2.0)],
        vec![2, 2],
    )
    .unwrap();
    let expected = rhs_single.materialize_f64();
    for lhs in [
        Value::ComplexTensor(identity_single),
        Value::Tensor(Tensor::from_f32(vec![1.0, 0.0, 0.0, 1.0], vec![2, 2]).unwrap()),
    ] {
        let Value::ComplexTensor(out) =
            call(lhs, vec![Value::ComplexTensor(rhs_single.clone())]).unwrap()
        else {
            panic!("single page product must retain a complex tensor")
        };
        assert_eq!(out.numeric_dtype(), NumericDType::F32);
        assert_eq!(out.materialize_f64(), expected);
    }
    let Value::ComplexTensor(mixed) = call(
        tensor(vec![1.0, 0.0, 0.0, 1.0], vec![2, 2]),
        vec![Value::ComplexTensor(rhs_single)],
    )
    .unwrap() else {
        panic!("mixed page product must remain complex")
    };
    assert_eq!(mixed.numeric_dtype(), NumericDType::F64);
    assert_eq!(mixed.materialize_f64(), expected);
}

#[test]
fn rejects_unpaired_or_bad_transpose_options() {
    let lhs = tensor(vec![1.0], vec![1, 1]);
    let rhs = tensor(vec![2.0], vec![1, 1]);
    let err = call(
        lhs.clone(),
        vec![Value::String("transpose".to_string().into()), rhs.clone()],
    )
    .unwrap_err();
    assert_eq!(err.identifier(), PAGEMTIMES_ERROR_INVALID_ARITY.identifier);

    let err = call(
        lhs,
        vec![
            Value::String("bad".to_string().into()),
            rhs,
            Value::String("none".to_string().into()),
        ],
    )
    .unwrap_err();
    assert_eq!(
        err.identifier(),
        PAGEMTIMES_ERROR_INVALID_TRANSPOSE.identifier
    );
}

#[test]
fn rejects_incompatible_page_dimensions() {
    let lhs = tensor(vec![1.0; 8], vec![2, 2, 2]);
    let rhs = tensor(vec![1.0; 12], vec![2, 2, 3]);
    let err = call(lhs, vec![rhs]).unwrap_err();
    assert_eq!(
        err.identifier(),
        PAGEMTIMES_ERROR_PAGE_DIM_MISMATCH.identifier
    );
}

#[test]
fn zero_page_dimensions_only_expand_with_singleton_or_zero() {
    let empty_pages = tensor(Vec::new(), vec![2, 2, 0]);
    let singleton_pages = tensor(vec![1.0; 4], vec![2, 2, 1]);
    let out = expect_tensor(call(empty_pages.clone(), vec![singleton_pages]).unwrap());
    assert_eq!(out.shape(), [2, 2, 0]);
    assert!(out.is_empty());

    let three_pages = tensor(vec![1.0; 12], vec![2, 2, 3]);
    let err = call(empty_pages, vec![three_pages]).unwrap_err();
    assert_eq!(
        err.identifier(),
        PAGEMTIMES_ERROR_PAGE_DIM_MISMATCH.identifier
    );
}

#[test]
fn rejects_matrix_dimension_mismatch() {
    let lhs = tensor(vec![1.0; 6], vec![2, 3]);
    let rhs = tensor(vec![1.0; 8], vec![4, 2]);
    let err = call(lhs, vec![rhs]).unwrap_err();
    assert_eq!(
        err.identifier(),
        PAGEMTIMES_ERROR_MATRIX_DIM_MISMATCH.identifier
    );
}

#[test]
fn rejects_integer_scalar_inputs() {
    let _extensions = crate::compatibility::push_runmat_extensions_enabled(true);
    let err = call(Value::Int(IntValue::I32(2)), vec![Value::Num(3.0)]).unwrap_err();
    assert_eq!(err.identifier(), PAGEMTIMES_ERROR_INVALID_INPUT.identifier);
}

#[test]
fn preserves_single_for_single_inputs() {
    let lhs = Value::Tensor(
        Tensor::new_with_dtype(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2], NumericDType::F32).unwrap(),
    );
    let rhs = Value::Tensor(
        Tensor::new_with_dtype(vec![1.0, 0.0, 0.0, 1.0], vec![2, 2], NumericDType::F32).unwrap(),
    );
    let out = expect_tensor(call(lhs, vec![rhs]).unwrap());
    assert_eq!(out.numeric_dtype(), NumericDType::F32);
    assert_eq!(out.materialize_f64(), vec![1.0, 2.0, 3.0, 4.0]);
}

#[test]
fn gpu_input_roundtrips_to_gpu_result() {
    test_support::with_test_provider(|provider| {
        let tensor = Tensor::new(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]).unwrap();
        let data = tensor.as_f64_slice().expect("double tensor");
        let view = HostTensorView {
            data,
            shape: tensor.shape(),
        };
        let handle = provider.upload(&view).unwrap();
        let out = call(Value::GpuTensor(handle), vec![Value::Num(2.0)]).unwrap();
        assert!(matches!(out, Value::GpuTensor(_)));
        let gathered = test_support::gather(out).unwrap();
        assert_eq!(gathered.shape(), [2, 2]);
        assert_eq!(gathered.materialize_f64(), vec![2.0, 4.0, 6.0, 8.0]);
    });
}

#[test]
fn gpu_single_input_preserves_native_single_storage() {
    test_support::with_test_provider(|provider| {
        let lhs = Tensor::new_with_dtype(vec![1.25, 2.5, 3.75, 4.5], vec![2, 2], NumericDType::F32)
            .unwrap();
        let handle = gpu_helpers::upload_tensor(provider, &lhs).expect("single upload");
        let rhs = Value::Tensor(
            Tensor::new_with_dtype(vec![1.0, 0.0, 0.0, 1.0], vec![2, 2], NumericDType::F32)
                .unwrap(),
        );
        let out = call(Value::GpuTensor(handle), vec![rhs]).unwrap();
        match &out {
            Value::GpuTensor(handle) => assert_eq!(
                runmat_accelerate_api::handle_precision(handle),
                Some(ProviderPrecision::F32)
            ),
            other => panic!("expected gpu tensor, got {other:?}"),
        }
        let gathered = test_support::gather(out).unwrap();
        assert_eq!(gathered.numeric_dtype(), NumericDType::F32);
        assert_eq!(gathered.materialize_f64(), lhs.materialize_f64());
    });
}

#[test]
fn complex_gpu_input_uploads_complex_result() {
    test_support::with_test_provider(|provider| {
        let tensor = ComplexTensor::new(vec![(1.0, 2.0)], vec![1, 1]).unwrap();
        let handle = gpu_helpers::upload_complex_tensor(provider, &tensor).unwrap();
        let out = call(Value::GpuTensor(handle), vec![Value::Complex(3.0, -1.0)]).unwrap();
        match &out {
            Value::GpuTensor(handle) => {
                assert_eq!(
                    runmat_accelerate_api::handle_storage(handle),
                    GpuTensorStorage::ComplexInterleaved
                );
            }
            other => panic!("expected gpu tensor, got {other:?}"),
        }
        let gathered = block_on(gather_if_needed_async(&out)).unwrap();
        match gathered {
            Value::Complex(re, im) => {
                assert!((re - 5.0).abs() < 1e-12);
                assert!((im - 5.0).abs() < 1e-12);
            }
            Value::ComplexTensor(tensor) => {
                assert_eq!(tensor.shape(), [1, 1]);
                let (re, im) = tensor.materialize_f64()[0];
                assert!((re - 5.0).abs() < 1e-12);
                assert!((im - 5.0).abs() < 1e-12);
            }
            other => panic!("expected complex scalar, got {other:?}"),
        }
    });
}

#[test]
fn helper_detects_complex_gpu_handles() {
    test_support::with_test_provider(|provider| {
        let tensor = ComplexTensor::new(vec![(1.0, 0.0)], vec![1, 1]).unwrap();
        let handle = gpu_helpers::upload_complex_tensor(provider, &tensor).unwrap();
        assert!(handle_is_complex(&Value::GpuTensor(handle)));
    });
}
