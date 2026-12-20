use runmat_builtins::RelationalOperator;
use runmat_value::{SymbolicArray, SymbolicExpr, Value};

use super::compare_symbolic;

#[test]
fn all_relations_preserve_character_pages_and_column_major_order() {
    let shape = vec![2, 2, 2];
    let chars = runmat_value::CharArray::from_unicode_scalars_with_shape(
        vec!['A', '\0', 'B', 'C', '\0', 'D', '\0', 'E'],
        shape.clone(),
    )
    .unwrap();
    for (operator, expected) in [
        (RelationalOperator::Equal, vec![0, 0, 1, 0, 1, 1, 0, 0]),
        (RelationalOperator::NotEqual, vec![1, 1, 0, 1, 0, 0, 1, 1]),
        (RelationalOperator::LessThan, vec![0; 8]),
        (
            RelationalOperator::LessThanOrEqual,
            vec![0, 0, 1, 0, 1, 1, 0, 0],
        ),
        (
            RelationalOperator::GreaterThan,
            vec![1, 1, 0, 1, 0, 0, 1, 1],
        ),
        (RelationalOperator::GreaterThanOrEqual, vec![1; 8]),
    ] {
        let value =
            super::evaluate_host(Value::CharArray(chars.clone()), Value::Num(0.0), operator)
                .unwrap();
        let Value::LogicalArray(result) = value else {
            panic!("logical array")
        };
        assert_eq!(result.shape, shape, "{operator:?}");
        assert_eq!(result.data, expected, "{operator:?}");
    }
}

#[test]
fn named_symbolic_relations_use_the_typed_operator_identity() {
    let lhs = Value::Symbolic(SymbolicExpr::variable("x"));
    let rhs = Value::Num(0.0);
    let cases = [
        (RelationalOperator::NotEqual, "ne"),
        (RelationalOperator::LessThan, "lt"),
        (RelationalOperator::LessThanOrEqual, "le"),
        (RelationalOperator::GreaterThan, "gt"),
        (RelationalOperator::GreaterThanOrEqual, "ge"),
    ];

    for (operator, expected_name) in cases {
        let result = compare_symbolic(&lhs, &rhs, operator)
            .expect("valid symbolic relation")
            .expect("symbolic output");
        let Value::Symbolic(SymbolicExpr::FunctionCall(name, arguments)) = result else {
            panic!("expected a named symbolic relation");
        };
        assert_eq!(name, expected_name);
        assert_eq!(arguments.len(), 2);
    }
}

#[test]
fn named_symbolic_relations_broadcast_arrays() {
    let lhs = SymbolicArray::new(
        vec![SymbolicExpr::variable("x"), SymbolicExpr::variable("y")],
        vec![2, 1],
    )
    .expect("symbolic column");
    let result = compare_symbolic(
        &Value::SymbolicArray(lhs),
        &Value::Tensor(runmat_value::Tensor::new(vec![1.0, 2.0, 3.0], vec![1, 3]).unwrap()),
        RelationalOperator::GreaterThan,
    )
    .expect("broadcast relation")
    .expect("symbolic output");

    let Value::SymbolicArray(result) = result else {
        panic!("expected a symbolic array");
    };
    assert_eq!(result.shape, vec![2, 3]);
    assert_eq!(result.data().len(), 6);
}

#[test]
fn sparse_comparisons_account_for_implicit_zero_and_disjoint_columns() {
    use runmat_value::SparseTensor;
    let a = Value::SparseTensor(
        SparseTensor::new(3, 2, vec![0, 2, 2], vec![0, 2], vec![-1., 2.]).unwrap(),
    );
    let b = Value::SparseTensor(SparseTensor::new_logical(3, 2, vec![0, 0, 1], vec![1]).unwrap());
    for (lhs, rhs, op, expected) in [
        (
            a.clone(),
            Value::Num(0.),
            RelationalOperator::GreaterThan,
            vec![0, 0, 1, 0, 0, 0],
        ),
        (
            Value::Num(0.),
            a.clone(),
            RelationalOperator::LessThan,
            vec![0, 0, 1, 0, 0, 0],
        ),
        (
            a.clone(),
            b,
            RelationalOperator::NotEqual,
            vec![1, 0, 1, 0, 1, 0],
        ),
    ] {
        let Value::SparseTensor(mask) = super::evaluate_host(lhs, rhs, op).unwrap() else {
            panic!("expected sparse logical mask")
        };
        assert_eq!(mask.to_dense_logical().unwrap().data.to_vec(), expected);
    }
    let Value::LogicalArray(zero) =
        super::evaluate_host(a, Value::Num(0.), RelationalOperator::Equal).unwrap()
    else {
        panic!("expected logical complement")
    };
    assert_eq!(zero.data.to_vec(), vec![0, 1, 0, 1, 1, 1]);
}
