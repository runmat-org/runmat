use super::*;
use futures::executor::block_on;

#[test]
fn builds_symbolic_piecewise_expression() {
    let result = block_on(piecewise_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Symbolic(SymbolicExpr::function_call(
                "lt",
                vec![SymbolicExpr::variable("x"), SymbolicExpr::constant(0.0)],
            )),
            Value::Num(-1.0),
            Value::Symbolic(SymbolicExpr::function_call(
                "gt",
                vec![SymbolicExpr::variable("x"), SymbolicExpr::constant(0.0)],
            )),
            Value::Num(1.0),
        ]),
    ))
    .expect("piecewise");

    assert_eq!(result.to_string(), "piecewise(lt(x, 0), -1, gt(x, 0), 1)");
}

#[test]
fn rejects_too_few_arguments() {
    let err = block_on(piecewise_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![Value::Symbolic(
            SymbolicExpr::variable("x"),
        )]),
    ))
    .expect_err("piecewise arity should fail");

    assert_eq!(
        err.identifier.as_deref(),
        Some("RunMat:piecewise:InvalidInput")
    );
}

#[test]
fn rejects_nonconvertible_arguments() {
    let err = block_on(piecewise_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Symbolic(SymbolicExpr::variable("x")),
            Value::String("unsupported".to_string().into()),
        ]),
    ))
    .expect_err("piecewise unsupported argument should fail");

    assert_eq!(
        err.identifier.as_deref(),
        Some("RunMat:piecewise:InvalidInput")
    );
}
