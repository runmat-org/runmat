use super::*;
use futures::executor::block_on;
use runmat_builtins::{BuiltinIntegerInputAvailability, LIMIT_INTEGER_CAPABILITIES};
use runmat_value::SymbolicFunction;
use runmat_value::{IntegerStorage, Tensor};

#[test]
fn computes_sinc_limit() {
    let x = SymbolicExpr::variable("x");
    let expr = SymbolicExpr::div_expr(SymbolicExpr::function(SymbolicFunction::Sin, x.clone()), x);
    let result = evaluate_limit(&expr, "x", 0.0, LimitDirection::TwoSided, 0).expect("limit");

    assert_eq!(result, SymbolicExpr::constant(1.0));
}

#[test]
fn computes_symbolic_finite_difference_limit() {
    let x = SymbolicExpr::variable("x");
    let h = SymbolicExpr::variable("h");
    let expr = SymbolicExpr::div_expr(
        SymbolicExpr::sub_expr(
            SymbolicExpr::function(
                SymbolicFunction::Cos,
                SymbolicExpr::add_expr(x.clone(), h.clone()),
            ),
            SymbolicExpr::function(SymbolicFunction::Cos, x),
        ),
        h,
    );
    let result = evaluate_limit(&expr, "h", 0.0, LimitDirection::TwoSided, 0).expect("limit");

    assert_eq!(result.to_string(), "-sin(x)");
}

#[test]
fn computes_nested_quotient_inside_sum() {
    let x = SymbolicExpr::variable("x");
    let quotient =
        SymbolicExpr::div_expr(SymbolicExpr::function(SymbolicFunction::Sin, x.clone()), x);
    let expr = SymbolicExpr::add_expr(quotient, SymbolicExpr::constant(1.0));
    let result = evaluate_limit(&expr, "x", 0.0, LimitDirection::TwoSided, 0).expect("limit");

    assert_eq!(result, SymbolicExpr::constant(2.0));
}

#[test]
fn computes_fractional_power_limit() {
    let x = SymbolicExpr::variable("x");
    let numerator = SymbolicExpr::sub_expr(
        SymbolicExpr::pow_expr(
            SymbolicExpr::function(SymbolicFunction::Cos, x.clone()),
            SymbolicExpr::constant(1.0 / 3.0),
        ),
        SymbolicExpr::constant(1.0),
    );
    let denominator = SymbolicExpr::pow_expr(x, SymbolicExpr::constant(2.0));
    let expr = SymbolicExpr::div_expr(numerator, denominator);
    let result = evaluate_limit(&expr, "x", 0.0, LimitDirection::TwoSided, 0).expect("limit");

    assert_eq!(result, SymbolicExpr::constant(-1.0 / 6.0));
}

#[test]
fn preserves_formal_derivative_limit_for_unknown_symbolic_function() {
    let y = SymbolicExpr::function_reference("Y", vec!["X".to_string()]);
    let expr = SymbolicExpr::derivative_expr(y, "X", 1);

    let result = evaluate_limit(&expr, "X", 0.0, LimitDirection::TwoSided, 0).expect("limit");

    assert_eq!(result.to_string(), "diff(Y(X), X)");
}

#[test]
fn computes_removable_product_quotient() {
    let x = SymbolicExpr::variable("x");
    let reciprocal = SymbolicExpr::div_expr(SymbolicExpr::constant(1.0), x.clone());
    let expr = SymbolicExpr::mul_expr(x, reciprocal);
    let result = evaluate_limit(&expr, "x", 0.0, LimitDirection::TwoSided, 0).expect("limit");

    assert_eq!(result, SymbolicExpr::constant(1.0));
}

#[test]
fn computes_one_sided_reciprocal_poles() {
    let x = SymbolicExpr::variable("x");
    let expr = SymbolicExpr::pow_expr(x, SymbolicExpr::constant(-1.0));

    let right = evaluate_limit(&expr, "x", 0.0, LimitDirection::Right, 0).expect("limit");
    assert_eq!(right, SymbolicExpr::constant(f64::INFINITY));

    let left = evaluate_limit(&expr, "x", 0.0, LimitDirection::Left, 0).expect("limit");
    assert_eq!(left, SymbolicExpr::constant(f64::NEG_INFINITY));

    let two_sided = evaluate_limit(&expr, "x", 0.0, LimitDirection::TwoSided, 0)
        .expect_err("two-sided reciprocal pole should not resolve");
    assert_eq!(
        two_sided.identifier.as_deref(),
        Some("RunMat:limit:Unsupported")
    );
}

#[test]
fn computes_two_sided_even_power_pole() {
    let x = SymbolicExpr::variable("x");
    let expr = SymbolicExpr::pow_expr(x, SymbolicExpr::constant(-2.0));
    let result = evaluate_limit(&expr, "x", 0.0, LimitDirection::TwoSided, 0).expect("limit");

    assert_eq!(result, SymbolicExpr::constant(f64::INFINITY));
}

#[test]
fn rejects_invalid_variable_name() {
    let x = SymbolicExpr::variable("x");
    let expr = SymbolicExpr::div_expr(SymbolicExpr::function(SymbolicFunction::Sin, x.clone()), x);

    let args = [Value::from("x y"), Value::Num(0.0)];
    let err = parse_limit_args(&expr, FunctionArgumentView::from_slice(&args))
        .expect_err("invalid variable should error");

    assert_eq!(
        err.identifier.as_deref(),
        Some("RunMat:limit:InvalidVariable")
    );
}

#[test]
fn integer_points_cross_only_an_exact_binary64_boundary() {
    let x = Value::Symbolic(SymbolicExpr::variable("x"));
    let exact = Value::Tensor(
        Tensor::new_integer(IntegerStorage::U64(vec![1_u64 << 53]), vec![1, 1])
            .expect("exact point"),
    );
    block_on(limit_builtin(
        None,
        x.clone(),
        crate::builtins::common::test_support::builtin_arguments(vec![exact]),
    ))
    .expect("exact integer point");

    let lossy = Value::Tensor(
        Tensor::new_integer(IntegerStorage::U64(vec![(1_u64 << 53) + 1]), vec![1, 1])
            .expect("lossy point"),
    );
    let error = block_on(limit_builtin(
        None,
        x,
        crate::builtins::common::test_support::builtin_arguments(vec![lossy]),
    ))
    .expect_err("lossy point must reject");
    assert_eq!(error.identifier(), Some("RunMat:limit:InvalidPoint"));
    assert!(error.message().contains("exactly representable"));
}

#[test]
fn numeric_integer_expression_is_gated_before_symbolic_conversion() {
    let input = || Value::Int(runmat_value::IntValue::I16(7));
    {
        let _strict = crate::compatibility::push_runmat_extensions_enabled(false);
        let error = block_on(limit_builtin(
            None,
            input(),
            crate::builtins::common::test_support::builtin_arguments(Vec::new()),
        ))
        .expect_err("numeric expression is a RunMat extension");
        assert_eq!(
            error.identifier(),
            Some("RunMat:compatibility:LimitNumericExpressionExtension")
        );
    }
    {
        let _runmat = crate::compatibility::push_runmat_extensions_enabled(true);
        let output = block_on(limit_builtin(
            None,
            input(),
            crate::builtins::common::test_support::builtin_arguments(Vec::new()),
        ))
        .expect_err("constant expression has no variable to infer");
        assert_eq!(output.identifier(), Some("RunMat:limit:InvalidVariable"));
    }
}

#[test]
fn limit_integer_capabilities_distinguish_public_point_and_extension_expression() {
    assert_eq!(LIMIT_INTEGER_CAPABILITIES.len(), 2);
    assert_eq!(
        LIMIT_INTEGER_CAPABILITIES[0].inputs[0].availability,
        BuiltinIntegerInputAvailability::RunMatOnly
    );
    assert_eq!(
        LIMIT_INTEGER_CAPABILITIES[1].inputs[0].availability,
        BuiltinIntegerInputAvailability::Documented
    );
}
