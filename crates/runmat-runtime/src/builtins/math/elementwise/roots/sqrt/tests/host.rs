mod storage;

use super::*;
use runmat_builtins::{SQRT_DESCRIPTOR, SQRT_ERROR_INVALID_INPUT};
use runmat_value::{CharArray, IntValue, IntegerStorage, LogicalArray, Tensor};

#[test]
fn sqrt_descriptor_signatures_cover_core_forms() {
    let labels: Vec<&str> = SQRT_DESCRIPTOR
        .signatures
        .iter()
        .map(|sig| sig.label)
        .collect();
    assert!(labels.contains(&"Y = sqrt(X)"));
}

#[test]
fn sqrt_string_rejected_with_stable_identifier() {
    let err = sqrt_builtin(Value::from("bad")).expect_err("expected input error");
    assert_eq!(err.identifier(), SQRT_ERROR_INVALID_INPUT.identifier);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn sqrt_scalar_positive() {
    let result = sqrt_builtin(Value::Num(9.0)).expect("sqrt");
    match result {
        Value::Num(v) => assert!((v - 3.0).abs() < 1e-12),
        other => panic!("expected scalar result, got {other:?}"),
    }
}

#[test]
fn sqrt_canonicalizes_negative_zero() {
    let result = sqrt_builtin(Value::Num(-0.0)).expect("sqrt");
    let Value::Num(value) = result else {
        panic!("expected scalar result, got {result:?}");
    };
    assert_eq!(value.to_bits(), 0.0f64.to_bits());
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn sqrt_scalar_negative() {
    for sign in [0.0_f64, -0.0] {
        assert_eq!(
            sqrt_builtin(Value::Complex(-4.0, sign)).unwrap(),
            Value::Complex(0.0, 2.0_f64.copysign(sign))
        );
    }
    let result = sqrt_builtin(Value::Num(-4.0)).expect("sqrt");
    match result {
        Value::Complex(re, im) => {
            assert!(re.abs() < 1e-12);
            assert!((im - 2.0).abs() < 1e-12);
        }
        other => panic!("expected complex result, got {other:?}"),
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn sqrt_bool_true() {
    {
        let _mode = crate::compatibility::push_runmat_extensions_enabled(false);
        let err = sqrt_builtin(Value::Bool(true)).unwrap_err();
        assert_eq!(
            err.identifier(),
            runmat_builtins::SQRT_LOGICAL_INPUT_EXTENSION.error_identifier
        );
    }
    let _mode = crate::compatibility::push_runmat_extensions_enabled(true);
    let result = sqrt_builtin(Value::Bool(true)).expect("sqrt");
    match result {
        Value::Num(v) => assert!((v - 1.0).abs() < 1e-12),
        other => panic!("expected scalar result, got {other:?}"),
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn sqrt_logical_array_inputs() {
    let logical = LogicalArray::new(vec![1u8, 0, 1, 0], vec![2, 2]).expect("logical");
    let input = Value::LogicalArray(logical);
    {
        let _mode = crate::compatibility::push_runmat_extensions_enabled(false);
        let err = sqrt_builtin(input.clone()).unwrap_err();
        assert_eq!(
            err.identifier(),
            runmat_builtins::SQRT_LOGICAL_INPUT_EXTENSION.error_identifier
        );
    }
    let _mode = crate::compatibility::push_runmat_extensions_enabled(true);
    let result = sqrt_builtin(input).expect("sqrt");
    match result {
        Value::Tensor(t) => {
            assert_eq!(t.shape(), &[2, 2]);
            assert!((t.materialize_f64()[0] - 1.0).abs() < 1e-12);
            assert!(t.materialize_f64()[1].abs() < 1e-12);
            assert!((t.materialize_f64()[2] - 1.0).abs() < 1e-12);
            assert!(t.materialize_f64()[3].abs() < 1e-12);
        }
        other => panic!("expected tensor, got {other:?}"),
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn sqrt_tensor_with_negatives() {
    let sparse =
        runmat_value::SparseTensor::new(3, 1, vec![0, 2], vec![0, 2], vec![-1., 4.]).unwrap();
    let Value::SparseTensor(result) = sqrt_builtin(Value::SparseTensor(sparse)).unwrap() else {
        panic!("expected sparse output")
    };
    assert_eq!(
        result.materialize_complex_f64().unwrap(),
        vec![(0., 1.), (2., 0.)]
    );
    let tensor = Tensor::new(vec![-1.0, 4.0], vec![1, 2]).unwrap();
    let result = sqrt_builtin(Value::Tensor(tensor)).expect("sqrt");
    match result {
        Value::ComplexTensor(ct) => {
            assert_eq!(ct.shape(), &[1, 2]);
            assert!(ct.materialize_f64()[0].0.abs() < 1e-12);
            assert!((ct.materialize_f64()[0].1 - 1.0).abs() < 1e-12);
            assert!((ct.materialize_f64()[1].0 - 2.0).abs() < 1e-12);
            assert!(ct.materialize_f64()[1].1.abs() < 1e-12);
        }
        other => panic!("expected complex tensor, got {other:?}"),
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn sqrt_char_array_inputs() {
    let chars = CharArray::from_unicode_scalars("AZ".chars().collect(), 1, 2).unwrap();
    let input = Value::CharArray(chars);
    {
        let _mode = crate::compatibility::push_runmat_extensions_enabled(false);
        let err = sqrt_builtin(input.clone()).unwrap_err();
        assert_eq!(
            err.identifier(),
            runmat_builtins::SQRT_CHARACTER_INPUT_EXTENSION.error_identifier
        );
    }
    let _mode = crate::compatibility::push_runmat_extensions_enabled(true);
    let result = sqrt_builtin(input).expect("sqrt");
    match result {
        Value::Tensor(t) => {
            assert_eq!(t.shape(), &[1, 2]);
            assert!((t.materialize_f64()[0] - (65.0f64).sqrt()).abs() < 1e-12);
            assert!((t.materialize_f64()[1] - (90.0f64).sqrt()).abs() < 1e-12);
        }
        other => panic!("expected tensor result, got {other:?}"),
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn sqrt_string_input_errors() {
    let err = sqrt_builtin(Value::from("hello")).unwrap_err();
    assert_eq!(err.identifier(), SQRT_ERROR_INVALID_INPUT.identifier);
    assert!(err.message().contains("expected numeric input"));
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn sqrt_complex_scalar() {
    let result = sqrt_builtin(Value::Complex(3.0, 4.0)).expect("sqrt");
    match result {
        Value::Complex(re, im) => {
            assert!((re - 2.0).abs() < 1e-12);
            assert!((im - 1.0).abs() < 1e-12);
        }
        other => panic!("expected complex result, got {other:?}"),
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn sqrt_integer_argument() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let result = sqrt_builtin(Value::Int(IntValue::I32(9))).expect("sqrt");
    match result {
        Value::Num(v) => assert!((v - 3.0).abs() < 1e-12),
        other => panic!("expected scalar result, got {other:?}"),
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn sqrt_reads_typed_integer_tensor_storage_exactly() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let tensor = Tensor::new_integer(IntegerStorage::U32(vec![0, 4, 9]), vec![3, 1])
        .expect("integer tensor");

    let result = sqrt_builtin(Value::Tensor(tensor)).expect("sqrt");
    match result {
        Value::Tensor(out) => {
            assert_eq!(out.shape(), &[3, 1]);
            assert_eq!(out.materialize_f64(), vec![0.0, 2.0, 3.0]);
            assert!(out.integer_storage().is_none());
        }
        other => panic!("expected tensor result, got {other:?}"),
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn sqrt_negative_typed_integer_tensor_promotes_to_complex_from_storage() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let tensor =
        Tensor::new_integer(IntegerStorage::I32(vec![-4, 9]), vec![1, 2]).expect("integer tensor");

    let result = sqrt_builtin(Value::Tensor(tensor)).expect("sqrt");
    match result {
        Value::ComplexTensor(out) => {
            assert_eq!(out.shape(), &[1, 2]);
            assert_eq!(out.materialize_f64()[0], (0.0, 2.0));
            assert_eq!(out.materialize_f64()[1], (3.0, 0.0));
        }
        other => panic!("expected complex tensor result, got {other:?}"),
    }
}
