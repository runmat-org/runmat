use super::*;
use runmat_value::{IntegerStorage, Tensor};

fn x() -> SymbolicExpr {
    SymbolicExpr::variable("x")
}

fn value_text(value: Value) -> String {
    match value {
        Value::Symbolic(expr) => expr.to_string(),
        other => panic!("expected symbolic result, got {other:?}"),
    }
}

#[tokio::test]
async fn integrates_polynomial_with_default_variable() {
    let expr = SymbolicExpr::pow_expr(x(), SymbolicExpr::constant(2.0));
    let result = int_builtin(
        None,
        Value::Symbolic(expr),
        crate::builtins::common::test_support::builtin_arguments(vec![]),
    )
    .await
    .unwrap();
    assert_eq!(value_text(result), "x^3/3");
}

#[tokio::test]
async fn integrates_trig_definite_with_inferred_variable() {
    let expr = SymbolicExpr::function(SymbolicFunction::Sin, x());
    let result = int_builtin(
        None,
        Value::Symbolic(expr),
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Num(0.0),
            Value::Num(std::f64::consts::PI),
        ]),
    )
    .await
    .unwrap();
    assert_eq!(value_text(result), "2");
}

#[tokio::test]
async fn integrates_exp_with_explicit_variable() {
    let expr = SymbolicExpr::function(SymbolicFunction::Exp, x());
    let result = int_builtin(
        None,
        Value::Symbolic(expr),
        crate::builtins::common::test_support::builtin_arguments(vec![Value::Symbolic(
            SymbolicExpr::variable("x"),
        )]),
    )
    .await
    .unwrap();
    assert_eq!(value_text(result), "exp(x)");
}

#[tokio::test]
async fn integrates_constant_definite() {
    let result = int_builtin(
        None,
        Value::Num(3.0),
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Symbolic(SymbolicExpr::variable("x")),
            Value::Num(1.0),
            Value::Num(4.0),
        ]),
    )
    .await
    .unwrap();
    assert_eq!(value_text(result), "9");
}

#[tokio::test]
async fn integrates_independent_symbolic_variable_in_display_order() {
    let result = int_builtin(
        None,
        Value::Symbolic(SymbolicExpr::variable("y")),
        crate::builtins::common::test_support::builtin_arguments(vec![Value::Symbolic(
            SymbolicExpr::variable("x"),
        )]),
    )
    .await
    .unwrap();
    assert_eq!(value_text(result), "x*y");
}

#[tokio::test]
async fn default_variable_prefers_x_in_multi_variable_expression() {
    let expr = SymbolicExpr::mul_expr(SymbolicExpr::variable("a"), x());
    let result = int_builtin(
        None,
        Value::Symbolic(expr),
        crate::builtins::common::test_support::builtin_arguments(vec![]),
    )
    .await
    .unwrap();
    assert_eq!(value_text(result), "a*(x^2/2)");
}

#[tokio::test]
async fn rejects_unsupported_name_value_options() {
    let expr = SymbolicExpr::function(SymbolicFunction::Cos, x());
    let err = int_builtin(
        None,
        Value::Symbolic(expr),
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::String("PrincipalValue".into()),
            Value::Bool(true),
        ]),
    )
    .await
    .unwrap_err();
    assert_eq!(err.identifier(), Some("RunMat:int:InvalidOption"));
}

#[tokio::test]
async fn option_validation_reads_typed_integer_scalar_tensor() {
    let expr = SymbolicExpr::function(SymbolicFunction::Cos, x());
    let option_value =
        Tensor::new_integer(IntegerStorage::I8(vec![1]), vec![1, 1]).expect("option value");

    let err = int_builtin(
        None,
        Value::Symbolic(expr),
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::String("Hold".into()),
            Value::Tensor(option_value),
        ]),
    )
    .await
    .unwrap_err();
    assert_eq!(err.identifier(), Some("RunMat:int:InvalidOption"));
    assert!(err.message().contains("option 'Hold' is not yet supported"));
}

#[tokio::test]
async fn returns_formal_integral_for_unsupported_symbolic_form() {
    let expr = SymbolicExpr::function(SymbolicFunction::Tan, x());
    let result = int_builtin(
        None,
        Value::Symbolic(expr),
        crate::builtins::common::test_support::builtin_arguments(vec![]),
    )
    .await
    .unwrap();
    assert_eq!(value_text(result), "int(tan(x), x)");
}

#[tokio::test]
async fn returns_formal_integral_for_variable_dependent_power_exponent() {
    let expr = SymbolicExpr::pow_expr(x(), x());
    let result = int_builtin(
        None,
        Value::Symbolic(expr),
        crate::builtins::common::test_support::builtin_arguments(vec![]),
    )
    .await
    .unwrap();
    assert_eq!(value_text(result), "int(x^x, x)");
}

#[tokio::test]
async fn returns_formal_integral_for_exponential_power() {
    let expr = SymbolicExpr::pow_expr(SymbolicExpr::constant(2.0), x());
    let result = int_builtin(
        None,
        Value::Symbolic(expr),
        crate::builtins::common::test_support::builtin_arguments(vec![]),
    )
    .await
    .unwrap();
    assert_eq!(value_text(result), "int(2^x, x)");
}

#[tokio::test]
async fn returns_formal_definite_integral_for_unsupported_symbolic_form() {
    let expr = SymbolicExpr::function(SymbolicFunction::Tan, x());
    let result = int_builtin(
        None,
        Value::Symbolic(expr),
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Num(0.0),
            Value::Num(1.0),
        ]),
    )
    .await
    .unwrap();
    assert_eq!(value_text(result), "int(tan(x), x, 0, 1)");
}
