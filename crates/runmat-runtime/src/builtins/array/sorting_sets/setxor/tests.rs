use super::*;
use crate::builtins::common::test_support;
use runmat_accelerate_api::HostTensorView;
use runmat_builtins::{ResolveContext, Type};
use runmat_value::IntValue;

fn evaluate_sync(a: Value, b: Value, rest: &[Value]) -> crate::BuiltinResult<SetxorEvaluation> {
    futures::executor::block_on(evaluate(a, b, rest))
}

fn builtin_sync(a: Value, b: Value, rest: Vec<Value>) -> crate::BuiltinResult<Value> {
    futures::executor::block_on(setxor_builtin(
        a,
        b,
        crate::builtins::common::test_support::builtin_arguments(rest),
    ))
}

fn assert_double(tensor: &Tensor, expected: &[f64]) {
    assert_eq!(tensor.as_f64_slice().expect("double tensor"), expected);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn setxor_char_numeric_preserves_rank_zero_and_rank_one_geometry() {
    let rank_zero = Tensor::new(vec![f64::from('b' as u32)], vec![]).expect("rank zero");
    let result = builtin_sync(
        Value::CharArray(CharArray::new_row("a")),
        Value::Tensor(rank_zero),
        Vec::new(),
    )
    .expect("rank-zero char/numeric setxor");
    let Value::CharArray(empty_projection) = result else {
        panic!("expected character result");
    };
    assert_eq!(
        empty_projection.data(),
        runmat_value::encode_utf16_code_units("a")
    );

    let rank_one =
        Tensor::new(vec![f64::from('b' as u32), f64::from('c' as u32)], vec![2]).expect("rank one");
    let result = builtin_sync(
        Value::CharArray(CharArray::new_row("a")),
        Value::Tensor(rank_one),
        Vec::new(),
    )
    .expect("rank-one char/numeric setxor");
    let Value::CharArray(row_projection) = result else {
        panic!("expected character result");
    };
    assert_eq!((row_projection.rows, row_projection.cols), (1, 3));
    assert_eq!(
        row_projection.data(),
        runmat_value::encode_utf16_code_units("abc")
    );
}

#[test]
fn registered_builtin_restores_resident_outputs() {
    test_support::with_test_provider(|provider| {
        let left = Tensor::new_integer(IntegerStorage::I32(vec![7, 2, 9]), vec![3, 1]).unwrap();
        let right = Tensor::new_integer(IntegerStorage::I32(vec![2, 7]), vec![2, 1]).unwrap();
        let left =
            Value::GpuTensor(gpu_helpers::upload_tensor(provider, &left).expect("upload left"));
        let right =
            Value::GpuTensor(gpu_helpers::upload_tensor(provider, &right).expect("upload right"));
        let _guard = crate::output_count::push_output_count(Some(3)).expect("output-count scope");
        let Value::OutputList(outputs) =
            builtin_sync(left, right, Vec::new()).expect("resident setxor")
        else {
            panic!("expected output list");
        };
        assert_eq!(outputs.len(), 3);
        assert!(outputs
            .iter()
            .all(|output| matches!(output, Value::GpuTensor(_))));
        assert_eq!(
            test_support::gather(outputs[0].clone())
                .expect("gather values")
                .integer_storage(),
            Some(&IntegerStorage::I32(vec![9]))
        );
    });
}

#[test]
fn setxor_type_resolver_numeric() {
    assert_eq!(
        set_values_output_type(
            &[Type::tensor(), Type::tensor()],
            &ResolveContext::new(Vec::new()),
        ),
        Type::tensor()
    );
}

#[test]
fn setxor_numeric_sorted_default_with_indices() {
    let a = Tensor::new(vec![5.0, 1.0, 3.0, 3.0, 3.0], vec![5, 1]).unwrap();
    let b = Tensor::new(vec![4.0, 1.0, 2.0], vec![3, 1]).unwrap();
    let eval = evaluate_sync(Value::Tensor(a), Value::Tensor(b), &[]).expect("setxor");
    let values = tensor::value_into_tensor_for("setxor", eval.values_value()).unwrap();
    assert_double(&values, &[2.0, 3.0, 4.0, 5.0]);
    assert_eq!(values.shape(), &[4, 1]);
    let ia = tensor::value_into_tensor_for("setxor", eval.ia_value()).unwrap();
    assert_double(&ia, &[3.0, 1.0]);
    let ib = tensor::value_into_tensor_for("setxor", eval.ib_value()).unwrap();
    assert_double(&ib, &[3.0, 1.0]);
}

#[test]
fn setxor_preserves_exact_integer_elements_and_rows() {
    let a = Tensor::new_integer(
        runmat_value::IntegerStorage::U64(vec![u64::MAX, 0, 9_007_199_254_740_993]),
        vec![3, 1],
    )
    .expect("input");
    let b = Tensor::new_integer(runmat_value::IntegerStorage::U64(vec![0, 7]), vec![2, 1])
        .expect("input");
    let (values, ia, ib) = evaluate_sync(Value::Tensor(a), Value::Tensor(b), &[])
        .expect("setxor")
        .into_triple();
    let Value::Tensor(values) = values else {
        panic!("exact values");
    };
    assert_eq!(
        values.integer_storage(),
        Some(&runmat_value::IntegerStorage::U64(vec![
            7,
            9_007_199_254_740_993,
            u64::MAX
        ]))
    );
    let ia = tensor::value_into_tensor_for("setxor", ia).expect("indices");
    assert_double(&ia, &[3.0, 1.0]);
    let ib = tensor::value_into_tensor_for("setxor", ib).expect("indices");
    assert_double(&ib, &[2.0]);

    let a = Tensor::new_integer(
        runmat_value::IntegerStorage::U64(vec![u64::MAX, 9_007_199_254_740_993, 0, 1]),
        vec![2, 2],
    )
    .expect("rows input");
    let b = Tensor::new_integer(
        runmat_value::IntegerStorage::U64(vec![9_007_199_254_740_993, 4, 1, 2]),
        vec![2, 2],
    )
    .expect("rows input");
    let (values, ia, ib) =
        evaluate_sync(Value::Tensor(a), Value::Tensor(b), &[Value::from("rows")])
            .expect("setxor rows")
            .into_triple();
    let Value::Tensor(values) = values else {
        panic!("exact row values");
    };
    assert_eq!(
        values.integer_storage(),
        Some(&runmat_value::IntegerStorage::U64(vec![4, u64::MAX, 2, 0]))
    );
    let ia = tensor::value_into_tensor_for("setxor", ia).expect("row indices");
    assert_double(&ia, &[1.0]);
    let ib = tensor::value_into_tensor_for("setxor", ib).expect("row indices");
    assert_double(&ib, &[2.0]);
}

#[test]
fn setxor_numeric_integer_and_double_preserve_exact_target_storage() {
    let a = Tensor::new_integer(runmat_value::IntegerStorage::U16(vec![7, 2, 9]), vec![3, 1])
        .expect("input");
    let b = Tensor::new(vec![2.0, 5.0], vec![2, 1]).expect("input");
    let (values, ia, ib) = evaluate_sync(Value::Tensor(a), Value::Tensor(b), &[])
        .expect("setxor")
        .into_triple();
    let values = tensor::value_into_tensor_for("setxor", values).expect("values");
    assert_eq!(
        values.integer_storage(),
        Some(&IntegerStorage::U16(vec![5, 7, 9]))
    );
    assert_eq!(values.shape(), &[3, 1]);
    let ia = tensor::value_into_tensor_for("setxor", ia).expect("indices");
    assert_double(&ia, &[1.0, 3.0]);
    let ib = tensor::value_into_tensor_for("setxor", ib).expect("indices");
    assert_double(&ib, &[2.0]);

    let a = Tensor::new_integer(
        runmat_value::IntegerStorage::U16(vec![1, 3, 1, 2, 4, 2]),
        vec![3, 2],
    )
    .expect("rows input");
    let b = Tensor::new(vec![3.0, 5.0, 4.0, 6.0], vec![2, 2]).expect("rows input");
    let (values, ia, ib) =
        evaluate_sync(Value::Tensor(a), Value::Tensor(b), &[Value::from("rows")])
            .expect("setxor rows")
            .into_triple();
    let values = tensor::value_into_tensor_for("setxor", values).expect("row values");
    assert_eq!(values.shape(), &[2, 2]);
    assert_eq!(
        values.integer_storage(),
        Some(&IntegerStorage::U16(vec![1, 5, 2, 6]))
    );
    let ia = tensor::value_into_tensor_for("setxor", ia).expect("row indices");
    assert_double(&ia, &[1.0]);
    let ib = tensor::value_into_tensor_for("setxor", ib).expect("row indices");
    assert_double(&ib, &[2.0]);

    let wide =
        Tensor::new_integer(IntegerStorage::U64(vec![9_007_199_254_740_993]), vec![1, 1]).unwrap();
    let double = Tensor::new(vec![7.0], vec![1, 1]).unwrap();
    let values = evaluate_sync(Value::Tensor(wide), Value::Tensor(double), &[])
        .unwrap()
        .into_values_value();
    let Value::Tensor(values) = values else {
        panic!("integer result");
    };
    assert_eq!(
        values.integer_storage(),
        Some(&IntegerStorage::U64(vec![7, 9_007_199_254_740_993]))
    );
}

#[test]
fn setxor_numeric_preserves_row_vector_shape_when_both_inputs_are_rows() {
    let a = Tensor::new(vec![5.0, 1.0, 3.0], vec![1, 3]).unwrap();
    let b = Tensor::new(vec![4.0, 1.0, 2.0], vec![1, 3]).unwrap();
    let eval = evaluate_sync(Value::Tensor(a), Value::Tensor(b), &[]).expect("setxor");
    let values = tensor::value_into_tensor_for("setxor", eval.values_value()).unwrap();
    assert_double(&values, &[2.0, 3.0, 4.0, 5.0]);
    assert_eq!(values.shape(), &[1, 4]);
    let ia = tensor::value_into_tensor_for("setxor", eval.ia_value()).unwrap();
    assert_eq!(ia.shape(), &[2, 1]);
    let ib = tensor::value_into_tensor_for("setxor", eval.ib_value()).unwrap();
    assert_eq!(ib.shape(), &[2, 1]);
}

#[test]
fn setxor_numeric_preserves_matching_dtype() {
    let a = Tensor::new_with_dtype(vec![5.0, 1.0, 3.0], vec![1, 3], NumericDType::U32).unwrap();
    let b = Tensor::new_with_dtype(vec![5.0, 2.0], vec![1, 2], NumericDType::U32).unwrap();
    let eval = evaluate_sync(Value::Tensor(a), Value::Tensor(b), &[]).expect("setxor");
    let values = tensor::value_into_tensor_for("setxor", eval.values_value()).unwrap();
    assert_eq!(
        values.integer_storage(),
        Some(&IntegerStorage::U32(vec![1, 2, 3]))
    );
    assert_eq!(values.shape(), &[1, 3]);
    assert_eq!(values.numeric_dtype(), NumericDType::U32);
}

#[test]
fn setxor_preserves_native_single_elements_and_rows() {
    let a = Tensor::from_f32(vec![1.0, 2.0], vec![2, 1]).unwrap();
    let b = Tensor::from_f32(vec![2.0], vec![1, 1]).unwrap();
    let values = evaluate_sync(Value::Tensor(a), Value::Tensor(b), &[])
        .expect("single setxor")
        .into_values_value();
    let Value::Tensor(values) = values else {
        panic!("expected native single values");
    };
    assert_eq!(
        values.into_numeric_storage().unwrap(),
        NumericStorage::F32(vec![1.0])
    );

    let a = Tensor::from_f32(vec![1.0, 3.0, 2.0, 4.0], vec![2, 2]).unwrap();
    let b = Tensor::from_f32(vec![3.0, 5.0, 4.0, 6.0], vec![2, 2]).unwrap();
    let values = evaluate_sync(Value::Tensor(a), Value::Tensor(b), &[Value::from("rows")])
        .expect("single row setxor")
        .into_values_value();
    let Value::Tensor(values) = values else {
        panic!("expected native single rows");
    };
    assert_eq!(values.shape(), &[2, 2]);
    assert_eq!(
        values.into_numeric_storage().unwrap(),
        NumericStorage::F32(vec![1.0, 5.0, 2.0, 6.0])
    );
}

#[test]
fn setxor_double_single_promotion_preserves_origin_and_single_class() {
    let a = Tensor::from_f32(vec![3.0, 2.0], vec![2, 1]).unwrap();
    let b = Tensor::new(vec![2.0, 1.0], vec![2, 1]).unwrap();
    let (values, ia, ib) =
        evaluate_sync(Value::Tensor(a), Value::Tensor(b), &[Value::from("stable")])
            .expect("single-double setxor")
            .into_triple();
    let Value::Tensor(values) = values else {
        panic!("expected native single values");
    };
    assert_eq!(
        values.into_numeric_storage().unwrap(),
        NumericStorage::F32(vec![3.0, 1.0])
    );
    let ia = tensor::value_into_tensor_for("setxor", ia).unwrap();
    let ib = tensor::value_into_tensor_for("setxor", ib).unwrap();
    assert_double(&ia, &[1.0]);
    assert_double(&ib, &[2.0]);

    let a = Tensor::new(vec![3.0, 2.0], vec![2, 1]).unwrap();
    let b = Tensor::from_f32(vec![2.0, 1.0], vec![2, 1]).unwrap();
    let (values, ia, ib) =
        evaluate_sync(Value::Tensor(a), Value::Tensor(b), &[Value::from("stable")])
            .expect("double-single setxor")
            .into_triple();
    let Value::Tensor(values) = values else {
        panic!("expected native single values");
    };
    assert_eq!(
        values.into_numeric_storage().unwrap(),
        NumericStorage::F32(vec![3.0, 1.0])
    );
    let ia = tensor::value_into_tensor_for("setxor", ia).unwrap();
    let ib = tensor::value_into_tensor_for("setxor", ib).unwrap();
    assert_double(&ia, &[1.0]);
    assert_double(&ib, &[2.0]);
}

#[test]
fn setxor_preserves_native_complex_single_elements_and_rows() {
    let a = ComplexTensor::from_f32(vec![(1.0, 1.0), (2.0, 0.0)], vec![2, 1]).unwrap();
    let b = ComplexTensor::from_f32(vec![(2.0, 0.0)], vec![1, 1]).unwrap();
    let values = evaluate_sync(Value::ComplexTensor(a), Value::ComplexTensor(b), &[])
        .expect("complex single setxor")
        .into_values_value();
    let Value::ComplexTensor(values) = values else {
        panic!("expected native complex single value");
    };
    assert_eq!(
        values.as_f32_slice().map(|values| values
            .iter()
            .copied()
            .map(<(f32, f32)>::from)
            .collect::<Vec<_>>()),
        Some(vec![(1.0, 1.0)])
    );
    let a = ComplexTensor::from_f32(
        vec![(1.0, 0.0), (3.0, 0.0), (2.0, 1.0), (4.0, 1.0)],
        vec![2, 2],
    )
    .unwrap();
    let b = ComplexTensor::from_f32(
        vec![(3.0, 0.0), (5.0, 0.0), (4.0, 1.0), (6.0, 1.0)],
        vec![2, 2],
    )
    .unwrap();
    let values = evaluate_sync(
        Value::ComplexTensor(a),
        Value::ComplexTensor(b),
        &[Value::from("rows")],
    )
    .expect("complex single row setxor")
    .into_values_value();
    let Value::ComplexTensor(values) = values else {
        panic!("expected native complex single rows");
    };
    assert_eq!(values.shape(), &[2, 2]);
    assert_eq!(
        values.as_f32_slice().map(|values| values
            .iter()
            .copied()
            .map(<(f32, f32)>::from)
            .collect::<Vec<_>>()),
        Some(vec![(1.0, 0.0), (5.0, 0.0), (2.0, 1.0), (6.0, 1.0),])
    );
}

#[test]
fn setxor_numeric_double_and_nondouble_returns_nondouble_dtype() {
    let a = Tensor::new_with_dtype(vec![5.0, 1.0, 3.0], vec![1, 3], NumericDType::U32).unwrap();
    let b = Tensor::new(vec![5.0, 2.0], vec![1, 2]).unwrap();
    let eval = evaluate_sync(Value::Tensor(a), Value::Tensor(b), &[]).expect("setxor");
    let values = tensor::value_into_tensor_for("setxor", eval.values_value()).unwrap();
    assert_eq!(
        values.integer_storage(),
        Some(&IntegerStorage::U32(vec![1, 2, 3]))
    );
    assert_eq!(values.numeric_dtype(), NumericDType::U32);
}

#[test]
fn setxor_numeric_rejects_incompatible_nondouble_classes() {
    let a = Tensor::new_with_dtype(vec![1.0, 2.0], vec![1, 2], NumericDType::U8).unwrap();
    let b = Tensor::new_with_dtype(vec![2.0, 3.0], vec![1, 2], NumericDType::U32).unwrap();
    let err = evaluate_sync(Value::Tensor(a), Value::Tensor(b), &[]).unwrap_err();
    assert_eq!(
        err.identifier(),
        SETXOR_ERROR_NUMERIC_CLASS_MISMATCH.identifier
    );
}

#[test]
fn setxor_numeric_stable_order() {
    let a = Tensor::new(vec![5.0, 1.0, 3.0, 3.0, 3.0], vec![5, 1]).unwrap();
    let b = Tensor::new(vec![4.0, 1.0, 2.0], vec![3, 1]).unwrap();
    let eval = evaluate_sync(Value::Tensor(a), Value::Tensor(b), &[Value::from("stable")]).unwrap();
    let values = tensor::value_into_tensor_for("setxor", eval.values_value()).unwrap();
    assert_double(&values, &[5.0, 3.0, 4.0, 2.0]);
    let ia = tensor::value_into_tensor_for("setxor", eval.ia_value()).unwrap();
    assert_double(&ia, &[1.0, 3.0]);
    let ib = tensor::value_into_tensor_for("setxor", eval.ib_value()).unwrap();
    assert_double(&ib, &[1.0, 3.0]);
}

#[test]
fn setxor_treats_nan_values_as_distinct() {
    let a = Tensor::new(vec![5.0, f64::NAN, f64::NAN], vec![3, 1]).unwrap();
    let b = Tensor::new(vec![5.0, f64::NAN, f64::NAN], vec![3, 1]).unwrap();
    let eval = evaluate_sync(Value::Tensor(a), Value::Tensor(b), &[]).expect("setxor");
    let values = tensor::value_into_tensor_for("setxor", eval.values_value()).unwrap();
    assert_eq!(values.shape(), &[4, 1]);
    assert!(values
        .as_f64_slice()
        .expect("double values")
        .iter()
        .all(|value| value.is_nan()));
    let ia = tensor::value_into_tensor_for("setxor", eval.ia_value()).unwrap();
    assert_double(&ia, &[2.0, 3.0]);
    let ib = tensor::value_into_tensor_for("setxor", eval.ib_value()).unwrap();
    assert_double(&ib, &[2.0, 3.0]);
}

#[test]
fn setxor_numeric_rows_sorted() {
    let a = Tensor::new(
        vec![
            7.0, 7.0, 7.0, 1.0, 4.0, 8.0, 7.0, 7.0, 2.0, 5.0, 9.0, 1.0, 1.0, 3.0, 6.0,
        ],
        vec![5, 3],
    )
    .unwrap();
    let b = Tensor::new(
        vec![1.0, 4.0, 7.0, 2.0, 5.0, 7.0, 3.0, 6.0, 2.0],
        vec![3, 3],
    )
    .unwrap();
    let eval = evaluate_sync(Value::Tensor(a), Value::Tensor(b), &[Value::from("rows")]).unwrap();
    let values = tensor::value_into_tensor_for("setxor", eval.values_value()).unwrap();
    assert_eq!(values.shape(), &[3, 3]);
    assert_double(&values, &[7.0, 7.0, 7.0, 7.0, 7.0, 8.0, 1.0, 2.0, 9.0]);
    let ia = tensor::value_into_tensor_for("setxor", eval.ia_value()).unwrap();
    assert_double(&ia, &[2.0, 1.0]);
    let ib = tensor::value_into_tensor_for("setxor", eval.ib_value()).unwrap();
    assert_double(&ib, &[3.0]);
}

#[test]
fn setxor_complex_values() {
    let a = ComplexTensor::new(vec![(1.0, 1.0), (2.0, 0.0)], vec![2, 1]).unwrap();
    let b = ComplexTensor::new(vec![(2.0, 0.0), (3.0, 0.0)], vec![2, 1]).unwrap();
    let eval =
        evaluate_sync(Value::ComplexTensor(a), Value::ComplexTensor(b), &[]).expect("setxor");
    let Value::ComplexTensor(values) = eval.values_value() else {
        panic!("expected complex tensor");
    };
    assert_eq!(values.materialize_f64(), vec![(1.0, 1.0), (3.0, 0.0)]);
    let ia = tensor::value_into_tensor_for("setxor", eval.ia_value()).unwrap();
    assert_double(&ia, &[1.0]);
    let ib = tensor::value_into_tensor_for("setxor", eval.ib_value()).unwrap();
    assert_double(&ib, &[2.0]);
}

#[test]
fn setxor_promotes_real_input_to_complex_domain() {
    let a = ComplexTensor::new(vec![(1.0, 1.0), (2.0, 0.0)], vec![1, 2]).unwrap();
    let b = Tensor::new(vec![2.0, 3.0], vec![1, 2]).unwrap();
    let eval = evaluate_sync(Value::ComplexTensor(a), Value::Tensor(b), &[]).expect("setxor");
    let Value::ComplexTensor(values) = eval.values_value() else {
        panic!("expected complex tensor");
    };
    assert_eq!(values.materialize_f64(), vec![(1.0, 1.0), (3.0, 0.0)]);
    assert_eq!(values.shape(), &[1, 2]);
}

#[test]
fn setxor_complex_sorted_uses_phase_after_magnitude() {
    let a = ComplexTensor::new(vec![(0.0, 1.0)], vec![1, 1]).unwrap();
    let b = ComplexTensor::new(vec![(1.0, 0.0)], vec![1, 1]).unwrap();
    let eval =
        evaluate_sync(Value::ComplexTensor(a), Value::ComplexTensor(b), &[]).expect("setxor");
    let Value::ComplexTensor(values) = eval.values_value() else {
        panic!("expected complex tensor");
    };
    assert_eq!(values.materialize_f64(), vec![(1.0, 0.0), (0.0, 1.0)]);
    assert_eq!(values.shape(), &[1, 2]);
}

#[test]
fn setxor_char_elements() {
    let a = CharArray::from_unicode_scalars(vec!['d', 'o', 'g'], 1, 3).unwrap();
    let b = CharArray::from_unicode_scalars(vec!['d', 'i', 'g'], 1, 3).unwrap();
    let eval = evaluate_sync(Value::CharArray(a), Value::CharArray(b), &[]).expect("setxor");
    let Value::CharArray(values) = eval.values_value() else {
        panic!("expected char array");
    };
    assert_eq!(values.data(), runmat_value::encode_utf16_code_units("io"));
    assert_eq!((values.rows, values.cols), (1, 2));
    let ia = tensor::value_into_tensor_for("setxor", eval.ia_value()).unwrap();
    assert_double(&ia, &[2.0]);
    let ib = tensor::value_into_tensor_for("setxor", eval.ib_value()).unwrap();
    assert_double(&ib, &[2.0]);
}

#[test]
fn setxor_char_and_numeric_compare_character_codes() {
    let a = CharArray::from_code_units(
        [65, 0xD800, 0xDC00]
            .map(runmat_value::Utf16CodeUnit::from_raw)
            .to_vec(),
        1,
        3,
    )
    .unwrap();
    let b = Tensor::new(vec![55296.0, 65535.0], vec![1, 2]).unwrap();
    let eval = evaluate_sync(Value::CharArray(a), Value::Tensor(b), &[]).expect("setxor");
    let Value::CharArray(values) = eval.values_value() else {
        panic!("expected char array");
    };
    assert_eq!(
        values
            .data()
            .iter()
            .map(|unit| unit.raw())
            .collect::<Vec<_>>(),
        vec![65, 0xDC00, 0xFFFF]
    );
    assert_eq!((values.rows, values.cols), (1, 3));
    let ia = tensor::value_into_tensor_for("setxor", eval.ia_value()).unwrap();
    assert_double(&ia, &[1.0, 3.0]);
    let ib = tensor::value_into_tensor_for("setxor", eval.ib_value()).unwrap();
    assert_double(&ib, &[2.0]);
    let error = evaluate_sync(
        Value::CharArray(CharArray::new_row("a")),
        Value::Tensor(Tensor::new(vec![65536.0], vec![1, 1]).unwrap()),
        &[],
    )
    .unwrap_err();
    assert_eq!(
        error.identifier.as_deref(),
        SETXOR_ERROR_UNSUPPORTED_INPUT_TYPE.identifier
    );
}

#[test]
fn setxor_string_and_char_vector_compare_strings() {
    let a = StringArray::new(vec!["alpha".to_string(), "beta".to_string()], vec![1, 2]).unwrap();
    let b = CharArray::new_row("beta");
    let eval = evaluate_sync(Value::StringArray(a), Value::CharArray(b), &[]).expect("setxor");
    let Value::StringArray(values) = eval.values_value() else {
        panic!("expected string array");
    };
    assert_eq!(values.data(), vec!["alpha".to_string()]);
    assert_eq!(values.shape, vec![1, 1]);
    let invalid =
        CharArray::from_code_units(vec![runmat_value::Utf16CodeUnit::from_raw(0xD800)], 1, 1)
            .unwrap();
    let error = evaluate_sync(
        Value::StringArray(StringArray::new(vec!["x".to_owned()], vec![1, 1]).unwrap()),
        Value::CharArray(invalid),
        &[],
    )
    .unwrap_err();
    assert_eq!(
        error.identifier.as_deref(),
        SETXOR_ERROR_UNSUPPORTED_INPUT_TYPE.identifier
    );
    assert!(
        std::error::Error::source(&error).is_some_and(|source| source
            .downcast_ref::<runmat_value::Utf16DecodeError>()
            .is_some())
    );
}

#[test]
fn setxor_string_rows_stable() {
    let a = StringArray::new(
        vec![
            "alpha".to_string(),
            "gamma".to_string(),
            "beta".to_string(),
            "beta".to_string(),
        ],
        vec![2, 2],
    )
    .unwrap();
    let b = StringArray::new(
        vec![
            "gamma".to_string(),
            "delta".to_string(),
            "beta".to_string(),
            "beta".to_string(),
        ],
        vec![2, 2],
    )
    .unwrap();
    let eval = evaluate_sync(
        Value::StringArray(a),
        Value::StringArray(b),
        &[Value::from("rows"), Value::from("stable")],
    )
    .unwrap();
    let Value::StringArray(values) = eval.values_value() else {
        panic!("expected string array");
    };
    assert_eq!(values.shape, vec![2, 2]);
    assert_eq!(
        values.data(),
        vec![
            "alpha".to_string(),
            "delta".to_string(),
            "beta".to_string(),
            "beta".to_string()
        ]
    );
    let ia = tensor::value_into_tensor_for("setxor", eval.ia_value()).unwrap();
    assert_double(&ia, &[1.0]);
    let ib = tensor::value_into_tensor_for("setxor", eval.ib_value()).unwrap();
    assert_double(&ib, &[2.0]);
}

#[test]
fn setxor_gpu_roundtrip() {
    test_support::with_test_provider(|provider| {
        let a = Tensor::new(vec![4.0, 1.0, 2.0], vec![3, 1]).unwrap();
        let b = Tensor::new(vec![2.0, 5.0], vec![2, 1]).unwrap();
        let view_a = HostTensorView {
            data: a.as_f64_slice().expect("double A"),
            shape: a.shape(),
        };
        let view_b = HostTensorView {
            data: b.as_f64_slice().expect("double B"),
            shape: b.shape(),
        };
        let handle_a = provider.upload(&view_a).expect("upload A");
        let handle_b = provider.upload(&view_b).expect("upload B");
        let eval = evaluate_sync(
            Value::GpuTensor(handle_a),
            Value::GpuTensor(handle_b),
            &[Value::from("stable")],
        )
        .expect("setxor");
        let values = tensor::value_into_tensor_for("setxor", eval.values_value()).unwrap();
        assert_double(&values, &[4.0, 1.0, 5.0]);
        let ia = tensor::value_into_tensor_for("setxor", eval.ia_value()).unwrap();
        assert_double(&ia, &[1.0, 2.0]);
        let ib = tensor::value_into_tensor_for("setxor", eval.ib_value()).unwrap();
        assert_double(&ib, &[2.0]);
    });
}

#[test]
fn setxor_gpu_real_and_host_complex_match_host_promotion() {
    test_support::with_test_provider(|provider| {
        let a = Tensor::new(vec![2.0, 3.0], vec![1, 2]).unwrap();
        let view_a = HostTensorView {
            data: a.as_f64_slice().expect("double A"),
            shape: a.shape(),
        };
        let handle_a = provider.upload(&view_a).expect("upload A");
        let b = ComplexTensor::new(vec![(1.0, 1.0), (2.0, 0.0)], vec![1, 2]).unwrap();
        let eval = evaluate_sync(Value::GpuTensor(handle_a), Value::ComplexTensor(b), &[])
            .expect("setxor");
        let Value::ComplexTensor(values) = eval.values_value() else {
            panic!("expected complex tensor");
        };
        assert_eq!(values.materialize_f64(), vec![(1.0, 1.0), (3.0, 0.0)]);
        assert_eq!(values.shape(), &[1, 2]);
        let ia = tensor::value_into_tensor_for("setxor", eval.ia_value()).unwrap();
        assert_double(&ia, &[2.0]);
        let ib = tensor::value_into_tensor_for("setxor", eval.ib_value()).unwrap();
        assert_double(&ib, &[1.0]);
    });
}

#[test]
fn setxor_rejects_legacy_option() {
    let tensor = Tensor::new(vec![1.0, 2.0], vec![2, 1]).unwrap();
    let err = evaluate_sync(
        Value::Tensor(tensor.clone()),
        Value::Tensor(tensor),
        &[Value::from("legacy")],
    )
    .unwrap_err();
    assert_eq!(
        err.identifier(),
        SETXOR_ERROR_LEGACY_OPTION_UNSUPPORTED.identifier
    );
}

#[test]
fn setxor_rejects_conflicting_order_options() {
    let tensor = Tensor::new(vec![1.0, 2.0], vec![2, 1]).unwrap();
    let err = evaluate_sync(
        Value::Tensor(tensor.clone()),
        Value::Tensor(tensor),
        &[Value::from("stable"), Value::from("sorted")],
    )
    .unwrap_err();
    assert_eq!(
        err.identifier(),
        SETXOR_ERROR_CONFLICTING_ORDER_OPTIONS.identifier
    );
}

#[test]
fn setxor_rows_dimension_mismatch() {
    let a = Tensor::new(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]).unwrap();
    let b = Tensor::new(vec![1.0, 2.0, 3.0], vec![3, 1]).unwrap();
    let err =
        evaluate_sync(Value::Tensor(a), Value::Tensor(b), &[Value::from("rows")]).unwrap_err();
    assert_eq!(
        err.identifier(),
        SETXOR_ERROR_ROWS_COLUMN_MISMATCH.identifier
    );
}

#[test]
fn setxor_accepts_scalar_inputs() {
    let eval = evaluate_sync(Value::Int(IntValue::I32(1)), Value::Num(3.0), &[]).expect("setxor");
    let values = tensor::value_into_tensor_for("setxor", eval.values_value()).unwrap();
    assert_eq!(
        values.integer_storage(),
        Some(&IntegerStorage::I32(vec![1, 3]))
    );
    let ia = tensor::value_into_tensor_for("setxor", eval.ia_value()).unwrap();
    assert_double(&ia, &[1.0]);
    let ib = tensor::value_into_tensor_for("setxor", eval.ib_value()).unwrap();
    assert_double(&ib, &[1.0]);
}

#[test]
fn setxor_rejects_more_than_three_outputs() {
    let _guard = crate::output_count::push_output_count(Some(4)).expect("output-count scope");
    let tensor = Tensor::new(vec![1.0, 2.0], vec![1, 2]).unwrap();
    let err = builtin_sync(
        Value::Tensor(tensor.clone()),
        Value::Tensor(tensor),
        Vec::new(),
    )
    .expect_err("too many outputs should fail");
    assert_eq!(err.identifier(), SETXOR_ERROR_TOO_MANY_OUTPUTS.identifier);
}
