use super::*;

// Terminal numerical test projection; these color outputs have no
// GC-managed children and do not escape into asynchronous work.
async fn gray2rgb_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    gray: Value,
    rest: Vec<Value>,
) -> BuiltinResult<Value> {
    super::gray2rgb_builtin(
        runtime,
        gray,
        crate::builtins::common::test_support::builtin_arguments(rest),
    )
    .await
    .map(|owned| owned.with_owned(|value| value))
}
use futures::executor::block_on;
use runmat_value::{IntegerStorage, NumericDType, Tensor};

fn call(value: Value) -> BuiltinResult<Value> {
    let _guard = crate::compatibility::push_runmat_extensions_enabled(true);
    block_on(gray2rgb_builtin(None, value, Vec::new()))
}

#[test]
fn whole_gray2rgb_callable_is_runmat_only() {
    let _guard = crate::compatibility::push_runmat_extensions_enabled(false);
    let input = Tensor::new(vec![0.5], vec![1, 1]).expect("input");
    let error = block_on(gray2rgb_builtin(None, Value::Tensor(input), Vec::new()))
        .expect_err("whole callable is an extension");
    assert_eq!(error.identifier(), GRAY2RGB_EXTENSIONS[0].error_identifier);
    assert_eq!(GRAY2RGB_EXTENSIONS.len(), 1);
    assert_eq!(GRAY2RGB_INTEGER_CAPABILITIES.len(), 1);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn grayscale_admission_requires_rank_two_even_for_one_element() {
    for shape in [Vec::new(), vec![1]] {
        let image = Tensor::from_f32(vec![0.25], shape).unwrap();
        assert!(call(Value::Tensor(image)).is_err());
    }
    let image = Tensor::from_f32(vec![0.25], vec![1, 1]).unwrap();
    let Value::Tensor(output) = call(Value::Tensor(image)).unwrap() else {
        panic!("rank-two grayscale image must retain native single storage")
    };
    assert_eq!(output.shape(), &[1, 1, 3]);
    assert_eq!(output.numeric_dtype(), NumericDType::F32);
    assert_eq!(output.as_f32_slice(), Some(&[0.25; 3][..]));
}

#[test]
fn gray2rgb_preserves_logical_storage() {
    let logical = LogicalArray::new(vec![0, 1], vec![1, 2]).expect("logical image");
    let Value::LogicalArray(output) = call(Value::LogicalArray(logical)).expect("gray2rgb") else {
        panic!("expected logical output");
    };
    assert_eq!(output.shape, vec![1, 2, 3]);
    assert_eq!(output.data, vec![0, 1, 0, 1, 0, 1]);
}

#[test]
fn replicates_grayscale_planes() {
    let gray =
        Tensor::new_with_dtype(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2], NumericDType::U8).unwrap();
    let Value::Tensor(out) = call(Value::Tensor(gray)).expect("gray2rgb") else {
        panic!("expected tensor");
    };
    assert_eq!(out.shape(), &[2, 2, 3]);
    assert_eq!(out.numeric_dtype(), NumericDType::U8);
    assert_eq!(
        out.materialize_f64(),
        vec![1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0]
    );
}

#[test]
fn reads_typed_integer_grayscale_storage_exactly() {
    let values = vec![u64::MAX - 1, u64::MAX];
    let gray = Tensor::new_integer(IntegerStorage::U64(values.clone()), vec![1, 2]).unwrap();

    let Value::Tensor(out) = call(Value::Tensor(gray)).expect("gray2rgb") else {
        panic!("expected tensor");
    };
    assert_eq!(out.shape(), &[1, 2, 3]);
    assert_eq!(out.numeric_dtype(), NumericDType::U64);
    assert_eq!(
        out.integer_storage(),
        Some(&IntegerStorage::U64(
            [values.as_slice(), values.as_slice(), values.as_slice(),].concat()
        ))
    );
}

#[test]
fn preserves_native_single_storage() {
    let gray = Tensor::from_f32(vec![0.25, 0.5], vec![1, 2]).unwrap();
    let Value::Tensor(out) = call(Value::Tensor(gray)).expect("gray2rgb") else {
        panic!("expected tensor");
    };
    assert_eq!(out.numeric_dtype(), NumericDType::F32);
    assert_eq!(out.materialize_f64(), vec![0.25, 0.5, 0.25, 0.5, 0.25, 0.5]);
}

#[test]
fn rejects_truecolor_input() {
    let rgb = Tensor::new(vec![1.0; 12], vec![2, 2, 3]).unwrap();
    let err = call(Value::Tensor(rgb)).unwrap_err();
    assert!(err.message().contains("expected an MxN grayscale image"));
}

#[test]
fn gray2rgb_descriptor_signatures_cover_surface() {
    let labels: Vec<&str> = GRAY2RGB_DESCRIPTOR
        .signatures
        .iter()
        .map(|signature| signature.label)
        .collect();
    assert_eq!(labels, vec!["RGB = gray2rgb(I)"]);
}

#[test]
fn gray2rgb_descriptor_errors_have_stable_codes() {
    let codes: Vec<&str> = GRAY2RGB_DESCRIPTOR
        .errors
        .iter()
        .map(|error| error.code)
        .collect();
    assert!(codes.contains(&"RM.GRAY2RGB.TOO_MANY_INPUTS"));
    assert!(codes.contains(&"RM.GRAY2RGB.INVALID_INPUT"));
    assert!(codes.contains(&"RM.GRAY2RGB.INTERNAL"));
}

#[test]
fn gray2rgb_too_many_args_uses_stable_identifier() {
    let err = block_on(gray2rgb_builtin(
        None,
        Value::Num(1.0),
        vec![Value::Num(2.0)],
    ))
    .expect_err("expected argument error");
    assert_eq!(err.identifier(), GRAY2RGB_ERROR_TOO_MANY_INPUTS.identifier);
}
