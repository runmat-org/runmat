use super::*;
use futures::executor::block_on;
use runmat_value::{IntegerStorage, Tensor};
use std::sync::Mutex;

static DIGITS_TEST_LOCK: Mutex<()> = Mutex::new(());

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn vpa_formats_numeric_input_to_requested_digits() {
    let value = block_on(vpa_builtin(
        None,
        Value::Num(std::f64::consts::PI),
        crate::builtins::common::test_support::builtin_arguments(vec![Value::Num(50.0)]),
    ))
    .expect("vpa");
    let text = value.to_string();
    assert!(text.starts_with("3.141592653589793"));
    assert_eq!(text.chars().filter(|ch| ch.is_ascii_digit()).count(), 50);
}

#[test]
fn vpa_precision_reads_typed_integer_tensor_storage_exactly() {
    for storage in [
        IntegerStorage::I8(vec![12]),
        IntegerStorage::I16(vec![12]),
        IntegerStorage::I32(vec![12]),
        IntegerStorage::I64(vec![12]),
        IntegerStorage::U8(vec![12]),
        IntegerStorage::U16(vec![12]),
        IntegerStorage::U32(vec![12]),
        IntegerStorage::U64(vec![12]),
    ] {
        let precision = Tensor::new_integer(storage, vec![1, 1]).expect("precision");

        let value = block_on(vpa_builtin(
            None,
            Value::Num(std::f64::consts::PI),
            crate::builtins::common::test_support::builtin_arguments(vec![Value::Tensor(
                precision,
            )]),
        ))
        .expect("vpa");
        assert_eq!(value.to_string(), "3.14159265359");
    }
}

#[test]
fn vpa_preserves_all_integer_scalar_classes_exactly() {
    for value in [
        Value::Int(runmat_value::IntValue::I8(i8::MIN)),
        Value::Int(runmat_value::IntValue::I16(i16::MIN)),
        Value::Int(runmat_value::IntValue::I32(i32::MIN)),
        Value::Int(runmat_value::IntValue::I64(i64::MIN)),
        Value::Int(runmat_value::IntValue::U8(u8::MAX)),
        Value::Int(runmat_value::IntValue::U16(u16::MAX)),
        Value::Int(runmat_value::IntValue::U32(u32::MAX)),
        Value::Int(runmat_value::IntValue::U64(u64::MAX)),
    ] {
        let expected = match &value {
            Value::Int(runmat_value::IntValue::I8(value)) => value.to_string(),
            Value::Int(runmat_value::IntValue::I16(value)) => value.to_string(),
            Value::Int(runmat_value::IntValue::I32(value)) => value.to_string(),
            Value::Int(runmat_value::IntValue::I64(value)) => value.to_string(),
            Value::Int(runmat_value::IntValue::U8(value)) => value.to_string(),
            Value::Int(runmat_value::IntValue::U16(value)) => value.to_string(),
            Value::Int(runmat_value::IntValue::U32(value)) => value.to_string(),
            Value::Int(runmat_value::IntValue::U64(value)) => value.to_string(),
            _ => unreachable!(),
        };
        let result = block_on(vpa_builtin(
            None,
            value,
            crate::builtins::common::test_support::builtin_arguments(vec![Value::Num(32.0)]),
        ))
        .expect("vpa");
        assert_eq!(result.to_string(), expected);
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn vpa_uses_current_digits_when_precision_is_omitted() {
    let _guard = DIGITS_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    struct DigitsReset;
    impl Drop for DigitsReset {
        fn drop(&mut self) {
            super::super::digits::set_current_digits_for_test(super::super::digits::DEFAULT_DIGITS);
        }
    }

    let _reset = DigitsReset;
    super::super::digits::set_current_digits_for_test(12);
    let value = block_on(vpa_builtin(
        None,
        Value::Num(std::f64::consts::PI),
        crate::builtins::common::test_support::builtin_arguments(Vec::new()),
    ))
    .expect("vpa");
    assert_eq!(value.to_string(), "3.14159265359");
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn vpa_formats_exact_rational_text() {
    let rational = SymbolicExpr::rational(1, 3).expect("rational");
    let value = block_on(vpa_builtin(
        None,
        Value::Symbolic(rational),
        crate::builtins::common::test_support::builtin_arguments(vec![Value::Num(20.0)]),
    ))
    .expect("vpa");
    assert_eq!(value.to_string(), "0.33333333333333333333");
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn vpa_rounds_exact_rationals_to_requested_digits() {
    let large = BigInt::from(10).pow(400);
    let ratio = SymbolicExpr::rational(large.clone(), large * 2 + 1).unwrap();
    let finite = block_on(vpa_builtin(
        None,
        Value::Symbolic(ratio),
        crate::builtins::common::test_support::builtin_arguments(vec![Value::Num(20.)]),
    ))
    .unwrap();
    let Value::Symbolic(finite) = finite else {
        panic!("symbolic decimal")
    };
    assert_eq!(finite.numeric_constant_value(), Some(0.5));
    assert_eq!(finite.to_string(), "0.5");
    for (numerator, denominator, digits, expected) in [
        (4, 3, 2, "1.3"),
        (1234, 1, 2, "1200"),
        (9999, 1, 2, "10000"),
        (-1499, 1, 2, "-1500"),
    ] {
        let result = block_on(vpa_builtin(
            None,
            Value::Symbolic(SymbolicExpr::rational(numerator, denominator).unwrap()),
            crate::builtins::common::test_support::builtin_arguments(vec![Value::Num(
                digits as f64,
            )]),
        ))
        .unwrap();
        assert_eq!(result.to_string(), expected);
    }
    let tiny = SymbolicExpr::rational(BigInt::from(1), BigInt::from(10).pow(80)).unwrap();
    let tiny = block_on(vpa_builtin(
        None,
        Value::Symbolic(tiny),
        crate::builtins::common::test_support::builtin_arguments(vec![Value::Num(3.)]),
    ))
    .unwrap();
    assert_eq!(tiny.to_string(), format!("0.{}1", "0".repeat(79)));
    let rational = SymbolicExpr::rational(2, 3).expect("rational");
    let value = block_on(vpa_builtin(
        None,
        Value::Symbolic(rational),
        crate::builtins::common::test_support::builtin_arguments(vec![Value::Num(1.0)]),
    ))
    .expect("vpa");
    assert_eq!(value.to_string(), "0.7");

    let rational = SymbolicExpr::rational(999, 1000).expect("rational");
    let value = block_on(vpa_builtin(
        None,
        Value::Symbolic(rational),
        crate::builtins::common::test_support::builtin_arguments(vec![Value::Num(1.0)]),
    ))
    .expect("vpa");
    assert_eq!(value.to_string(), "1");

    let rational = SymbolicExpr::rational(999, 10000).expect("rational");
    let value = block_on(vpa_builtin(
        None,
        Value::Symbolic(rational),
        crate::builtins::common::test_support::builtin_arguments(vec![Value::Num(1.0)]),
    ))
    .expect("vpa");
    assert_eq!(value.to_string(), "0.1");
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn vpa_preserves_symbolic_variables() {
    let value = block_on(vpa_builtin(
        None,
        Value::Symbolic(SymbolicExpr::variable("x")),
        crate::builtins::common::test_support::builtin_arguments(vec![Value::Num(20.0)]),
    ))
    .expect("vpa");
    assert_eq!(value.to_string(), "x");
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn vpa_rejects_invalid_precision() {
    let err = block_on(vpa_builtin(
        None,
        Value::Num(1.0),
        crate::builtins::common::test_support::builtin_arguments(vec![Value::Num(0.0)]),
    ))
    .unwrap_err();
    assert_eq!(err.identifier.as_deref(), Some("RunMat:vpa:InvalidDigits"));
}

#[test]
fn vpa_rejects_negative_typed_integer_tensor_precision() {
    let precision =
        Tensor::new_integer(IntegerStorage::I16(vec![-1]), vec![1, 1]).expect("precision");

    let err = block_on(vpa_builtin(
        None,
        Value::Num(1.0),
        crate::builtins::common::test_support::builtin_arguments(vec![Value::Tensor(precision)]),
    ))
    .unwrap_err();
    assert_eq!(err.identifier.as_deref(), Some("RunMat:vpa:InvalidDigits"));
}
