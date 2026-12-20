use super::*;

#[test]
fn authored_wide_integers_and_fractions_do_not_round_through_double() {
    for (text, expected) in [
        ("9007199254740993", "9007199254740993"),
        ("18446744073709551615", "18446744073709551615"),
        ("-9007199254740993", "-9007199254740993"),
        ("9007199254740993/2", "9007199254740993/2"),
    ] {
        let result =
            futures::executor::block_on(sym_builtin_source(Value::from(text), vec![])).unwrap();
        assert_eq!(result.to_string(), expected);
    }
    let decimal =
        futures::executor::block_on(sym_builtin_source(Value::from("3.25"), vec![])).unwrap();
    let Value::Symbolic(decimal) = decimal else {
        panic!("expected symbolic decimal");
    };
    assert_eq!(decimal.numeric_constant_value(), Some(3.25));
    let result = futures::executor::block_on(sym_builtin_source(
        Value::Int(runmat_value::IntValue::U64(u64::MAX)),
        vec![],
    ))
    .unwrap();
    assert_eq!(result.to_string(), u64::MAX.to_string());
    let tensor = runmat_value::Tensor::new_integer(
        runmat_value::IntegerStorage::I64(vec![i64::MIN]),
        vec![1, 1],
    )
    .unwrap();
    let result =
        futures::executor::block_on(sym_builtin_source(Value::Tensor(tensor), vec![])).unwrap();
    assert_eq!(result.to_string(), i64::MIN.to_string());
}

#[test]
fn invalid_rank_options_and_output_arity_have_stable_errors() {
    let chars =
        runmat_value::CharArray::from_unicode_scalars_with_shape(vec!['x', 'y'], vec![1, 1, 2])
            .unwrap();
    let error = futures::executor::block_on(sym_builtin_source(Value::CharArray(chars), vec![]))
        .unwrap_err();
    assert_eq!(error.identifier(), SYM_ERRORS[2].identifier);
    let error = futures::executor::block_on(sym_builtin_source(
        Value::from("x"),
        vec![Value::from("real")],
    ))
    .unwrap_err();
    assert_eq!(error.identifier(), SYM_ERRORS[0].identifier);
    let _outputs = crate::output_count::push_output_count(Some(2)).expect("output-count scope");
    let error =
        futures::executor::block_on(sym_builtin_source(Value::from("x"), vec![])).unwrap_err();
    assert_eq!(error.identifier(), SYM_ERROR_TOO_MANY_OUTPUTS.identifier);
}

#[test]
fn creates_symbolic_variable_from_text() {
    let value =
        futures::executor::block_on(sym_builtin_source(Value::from("x"), Vec::new())).expect("sym");
    assert_eq!(value.to_string(), "x");
}

#[test]
fn creates_symbolic_constant_from_numeric_text() {
    let value = futures::executor::block_on(sym_builtin_source(Value::from("3.5"), Vec::new()))
        .expect("sym");
    match value {
        Value::Symbolic(expr) => assert_eq!(expr.constant_value(), Some(3.5)),
        other => panic!("expected symbolic constant, got {other:?}"),
    }
}

#[test]
fn creates_symbolic_rational_from_text() {
    let value = futures::executor::block_on(sym_builtin_source(Value::from(" 2 / 6 "), Vec::new()))
        .expect("sym");
    assert_eq!(value.to_string(), "1/3");
    match value {
        Value::Symbolic(expr) => assert_eq!(expr.numeric_constant_value(), Some(1.0 / 3.0)),
        other => panic!("expected symbolic rational, got {other:?}"),
    }
}

#[test]
fn creates_symbolic_rational_from_extreme_signed_text() {
    let value = futures::executor::block_on(sym_builtin_source(
        Value::from("-170141183460469231731687303715884105728 / -1"),
        Vec::new(),
    ))
    .expect("sym");
    assert_eq!(value.to_string(), "170141183460469231731687303715884105728");
}

#[test]
fn rejects_identifier_with_leading_underscore() {
    let err = futures::executor::block_on(sym_builtin_source(Value::from("_x"), Vec::new()))
        .expect_err("invalid identifier should error");

    assert_eq!(err.identifier.as_deref(), Some("RunMat:sym:InvalidText"));
}
