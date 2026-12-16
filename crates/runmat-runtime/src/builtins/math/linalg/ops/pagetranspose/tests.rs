use super::*;
use crate::builtins::common::{gpu_helpers, test_support};
use futures::executor::block_on;
use runmat_builtins::{ResolveContext, Type};
use runmat_value::{
    CellArray, CharArray, ComplexTensor, IntegerComplexStorage, IntegerStorage, LogicalArray,
    SparseTensor, StringArray, Tensor,
};

fn call(args: Vec<Value>) -> BuiltinResult<Value> {
    block_on(super::pagetranspose_builtin(
        crate::builtins::common::test_support::builtin_arguments(args),
    ))
}

fn call_one(value: Value) -> BuiltinResult<Value> {
    call(vec![value])
}

#[test]
fn pagetranspose_preserves_typed_complex_integer_components_exactly() {
    let input = ComplexTensor::new_integer(
        IntegerComplexStorage::new(
            IntegerStorage::U64(vec![u64::MAX, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 1_u64 << 63]),
            IntegerStorage::U64((1..=12).collect()),
        )
        .expect("storage"),
        vec![2, 3, 2],
    )
    .expect("tensor");

    let Value::ComplexTensor(result) =
        call_one(Value::ComplexTensor(input)).expect("pagetranspose")
    else {
        panic!("expected complex tensor");
    };
    let storage = result.integer_storage().expect("exact integer storage");
    assert_eq!(result.shape(), [3, 2, 2]);
    assert_eq!(
        storage.real(),
        &IntegerStorage::U64(vec![u64::MAX, 3, 5, 2, 4, 6, 7, 9, 11, 8, 10, 1_u64 << 63,])
    );
    assert_eq!(
        storage.imag(),
        &IntegerStorage::U64(vec![1, 3, 5, 2, 4, 6, 7, 9, 11, 8, 10, 12])
    );
}

#[test]
fn pagetranspose_preserves_resident_wide_integer_class_and_owner() {
    test_support::with_test_provider(|provider| {
        let input = Tensor::new_integer(
            IntegerStorage::U64(vec![9_007_199_254_740_993, u64::MAX, 3, 4]),
            vec![2, 2],
        )
        .unwrap();
        let handle = gpu_helpers::upload_tensor(provider, &input).expect("integer upload");
        let Value::GpuTensor(output) =
            call_one(Value::GpuTensor(handle)).expect("resident pagetranspose")
        else {
            panic!("documented gpuArray path must remain resident");
        };
        assert_eq!(
            runmat_accelerate_api::handle_integer_type(&output),
            Some(runmat_accelerate_api::IntegerElementType::U64)
        );
        let gathered = test_support::gather(Value::GpuTensor(output)).expect("gather output");
        assert_eq!(
            gathered.integer_storage(),
            Some(&IntegerStorage::U64(vec![
                9_007_199_254_740_993,
                3,
                u64::MAX,
                4,
            ]))
        );
    });
}

fn tensor(data: &[f64], shape: &[usize]) -> Tensor {
    Tensor::new(data.to_vec(), shape.to_vec()).unwrap()
}

#[test]
fn descriptor_covers_core_form_and_errors() {
    assert_eq!(
        PAGETRANSPOSE_DESCRIPTOR.signatures[0].label,
        "Y = pagetranspose(X)"
    );
    let codes: Vec<&str> = PAGETRANSPOSE_DESCRIPTOR
        .errors
        .iter()
        .map(|error| error.code)
        .collect();
    assert!(codes.contains(&"RM.PAGETRANSPOSE.INVALID_ARGUMENT"));
    assert!(codes.contains(&"RM.PAGETRANSPOSE.INVALID_INPUT"));
    assert!(codes.contains(&"RM.PAGETRANSPOSE.INTERNAL"));
}

#[test]
fn rejects_wrong_arity_with_stable_identifier() {
    let err = call(Vec::new()).expect_err("missing input should fail");
    assert_eq!(
        err.identifier(),
        PAGETRANSPOSE_ERROR_INVALID_ARGUMENT.identifier
    );

    let err = call(vec![Value::Num(1.0), Value::Num(2.0)]).expect_err("extra input should fail");
    assert_eq!(
        err.identifier(),
        PAGETRANSPOSE_ERROR_INVALID_ARGUMENT.identifier
    );
}

#[test]
fn type_resolver_swaps_first_two_dims() {
    let out = page_transpose_type(
        &[Type::Tensor {
            shape: Some(vec![Some(2), Some(3), Some(4)]),
        }],
        &ResolveContext::new(Vec::new()),
    );
    assert_eq!(
        out,
        Type::Tensor {
            shape: Some(vec![Some(3), Some(2), Some(4)])
        }
    );
}

#[test]
fn type_resolver_preserves_scalar_struct_type() {
    let out = page_transpose_type(
        &[Type::Struct {
            known_fields: Some(vec!["name".to_string()]),
        }],
        &ResolveContext::new(Vec::new()),
    );
    assert_eq!(
        out,
        Type::Struct {
            known_fields: Some(vec!["name".to_string()])
        }
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn transposes_each_numeric_page() {
    let data: Vec<f64> = (1..=12).map(|n| n as f64).collect();
    let value = call_one(Value::Tensor(tensor(&data, &[2, 3, 2]))).expect("pagetranspose");
    match value {
        Value::Tensor(out) => {
            assert_eq!(out.shape(), [3, 2, 2]);
            assert_eq!(
                out.materialize_f64(),
                vec![1.0, 3.0, 5.0, 2.0, 4.0, 6.0, 7.0, 9.0, 11.0, 8.0, 10.0, 12.0]
            );
        }
        other => panic!("expected tensor, got {other:?}"),
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn transposes_matrix_like_transpose() {
    let value = call_one(Value::Tensor(tensor(
        &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0],
        &[2, 3],
    )))
    .expect("pagetranspose");
    match value {
        Value::Tensor(out) => {
            assert_eq!(out.shape(), [3, 2]);
            assert_eq!(out.materialize_f64(), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        }
        other => panic!("expected tensor, got {other:?}"),
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn preserves_complex_values_without_conjugation() {
    let ct = ComplexTensor::new(vec![(1.0, 2.0), (3.0, -4.0)], vec![1, 2]).unwrap();
    let value = call_one(Value::ComplexTensor(ct)).expect("pagetranspose");
    match value {
        Value::ComplexTensor(out) => {
            assert_eq!(out.shape(), [2, 1]);
            assert_eq!(out.materialize_f64(), vec![(1.0, 2.0), (3.0, -4.0)]);
        }
        other => panic!("expected complex tensor, got {other:?}"),
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn handles_logical_char_and_cell_arrays() {
    let mask = LogicalArray::new(vec![1, 0, 0, 1, 1, 0], vec![2, 3]).unwrap();
    match call_one(Value::LogicalArray(mask)).expect("pagetranspose") {
        Value::LogicalArray(out) => {
            assert_eq!(out.shape, vec![3, 2]);
            assert_eq!(out.data, vec![1, 0, 1, 0, 1, 0]);
        }
        other => panic!("expected logical array, got {other:?}"),
    }

    let chars = CharArray::from_unicode_scalars("runmat".chars().collect(), 2, 3).unwrap();
    match call_one(Value::CharArray(chars)).expect("pagetranspose") {
        Value::CharArray(out) => {
            assert_eq!(out.rows, 3);
            assert_eq!(out.cols, 2);
            assert_eq!(out.data(), runmat_value::encode_utf16_code_units("rmuant"));
        }
        other => panic!("expected char array, got {other:?}"),
    }

    let cells = CellArray::new(
        vec![
            Value::from(1),
            Value::from(2),
            Value::from(3),
            Value::from(4),
            Value::from(5),
            Value::from(6),
        ],
        2,
        3,
    )
    .unwrap();
    match call_one(Value::Cell(cells)).expect("pagetranspose") {
        Value::Cell(out) => {
            assert_eq!(out.shape, vec![3, 2]);
            assert_eq!(
                out.data(),
                vec![
                    Value::from(1),
                    Value::from(4),
                    Value::from(2),
                    Value::from(5),
                    Value::from(3),
                    Value::from(6),
                ]
            );
        }
        other => panic!("expected cell array, got {other:?}"),
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn handles_string_sparse_struct_and_empty_arrays() {
    let strings = StringArray::new(
        vec!["a".into(), "b".into(), "c".into(), "d".into()],
        vec![2, 2],
    )
    .unwrap();
    match call_one(Value::StringArray(strings)).expect("pagetranspose") {
        Value::StringArray(out) => {
            assert_eq!(out.shape, vec![2, 2]);
            assert_eq!(out.data(), vec!["a", "c", "b", "d"]);
        }
        other => panic!("expected string array, got {other:?}"),
    }

    let sparse =
        SparseTensor::new(2, 3, vec![0, 1, 2, 3], vec![1, 0, 1], vec![4.0, 5.0, 6.0]).unwrap();
    match call_one(Value::SparseTensor(sparse)).expect("pagetranspose") {
        Value::SparseTensor(out) => {
            assert_eq!(out.rows, 3);
            assert_eq!(out.cols, 2);
            assert_eq!(out.col_ptrs, vec![0, 1, 3]);
            assert_eq!(out.row_indices, vec![1, 0, 2]);
            assert_eq!(out.materialize_f64(), vec![5.0, 4.0, 6.0]);
        }
        other => panic!("expected sparse tensor, got {other:?}"),
    }

    let mut structure = runmat_value::UnboundedStructValueBuilder::new();
    structure.insert("answer", Value::from(42));
    let structure = structure.finish();
    assert_eq!(
        call_one(Value::Struct(structure.clone())).unwrap(),
        Value::Struct(structure)
    );

    match call_one(Value::Tensor(tensor(&[], &[0, 3]))).expect("pagetranspose") {
        Value::Tensor(out) => {
            assert_eq!(out.shape(), [3, 0]);
            assert!(out.materialize_f64().is_empty());
        }
        other => panic!("expected tensor, got {other:?}"),
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn scalar_values_are_identity() {
    assert_eq!(call_one(Value::Num(4.0)).unwrap(), Value::Num(4.0));
    assert_eq!(call_one(Value::Bool(true)).unwrap(), Value::Bool(true));
    assert_eq!(
        call_one(Value::Complex(1.0, -2.0)).unwrap(),
        Value::Complex(1.0, -2.0)
    );
}
