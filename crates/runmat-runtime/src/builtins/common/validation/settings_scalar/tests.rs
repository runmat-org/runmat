use super::*;
use runmat_value::{CharArray, IntValue, LogicalArray, StringArray, Tensor};

#[test]
fn string_scalar_accepts_only_one_string() {
    assert!(is_string_scalar(&Value::string("a")));
    assert!(!is_string_scalar(&Value::CharArray(CharArray::new_row(
        "a"
    ))));
    let pair = StringArray::new(vec!["a".into(), "b".into()], vec![1, 2]).unwrap();
    assert!(!is_string_scalar(&Value::StringArray(pair)));
    assert!(!is_string_scalar(&Value::Num(1.0)));
}

#[test]
fn logical_scalar_requires_logical_class() {
    assert!(is_logical_scalar(&Value::Bool(false)));
    assert!(is_logical_scalar(&Value::LogicalArray(
        LogicalArray::new(vec![1], vec![1, 1]).unwrap()
    )));
    assert!(!is_logical_scalar(&Value::LogicalArray(
        LogicalArray::new(vec![1, 0], vec![1, 2]).unwrap()
    )));
    assert!(!is_logical_scalar(&Value::Num(1.0)));
}

#[test]
fn numeric_scalar_rejects_arrays_logical_and_text() {
    assert!(is_numeric_scalar(&Value::Num(2.5)));
    assert!(is_numeric_scalar(&Value::Int(IntValue::I8(4))));
    assert!(is_numeric_scalar(&Value::Complex(1.0, 2.0)));
    assert!(!is_numeric_scalar(&Value::Tensor(
        Tensor::new(vec![1.0, 2.0], vec![1, 2]).unwrap()
    )));
    assert!(!is_numeric_scalar(&Value::Tensor(
        Tensor::new(vec![], vec![0, 0]).unwrap()
    )));
    assert!(!is_numeric_scalar(&Value::Bool(true)));
    assert!(!is_numeric_scalar(&Value::string("1")));
}

#[test]
fn integer_scalar_requires_real_integral_numeric() {
    let check = |value: Value| futures::executor::block_on(is_integer_scalar(&value)).unwrap();
    assert!(check(Value::Num(75.0)));
    assert!(check(Value::Int(IntValue::U64(u64::MAX))));
    assert!(!check(Value::Num(1.5)));
    assert!(!check(Value::Num(f64::NAN)));
    assert!(!check(Value::Num(f64::INFINITY)));
    assert!(!check(Value::Complex(1.0, 1.0)));
    assert!(!check(Value::Bool(true)));
    assert!(!check(Value::CharArray(CharArray::new_row("a"))));
}
