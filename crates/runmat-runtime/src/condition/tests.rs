use futures::executor::block_on;
use runmat_value::{IntValue, LogicalArray, Tensor};

use super::*;

#[test]
fn branches_reduce_real_arrays_without_relaxing_short_circuit_operands() {
    let runtime = crate::context::RuntimeContext::new(std::rc::Rc::new(
        crate::execution::RuntimeExecutionService::new(),
    ));
    for (value, expected) in [
        (Value::Tensor(Tensor::new_2d(vec![], 0, 0).unwrap()), false),
        (
            Value::Tensor(Tensor::new_2d(vec![2.0, -1.0], 1, 2).unwrap()),
            true,
        ),
        (
            Value::Tensor(Tensor::new_2d(vec![2.0, 0.0], 1, 2).unwrap()),
            false,
        ),
        (
            Value::LogicalArray(LogicalArray::new(vec![1, 1], vec![1, 2]).unwrap()),
            true,
        ),
        (
            Value::Tensor(
                Tensor::new_integer(
                    runmat_value::IntegerStorage::U64(vec![u64::MAX, 1]),
                    vec![1, 2],
                )
                .unwrap(),
            ),
            true,
        ),
        (
            Value::SparseTensor(
                runmat_value::SparseTensor::new(2, 1, vec![0, 1], vec![0], vec![1.0]).unwrap(),
            ),
            false,
        ),
    ] {
        assert_eq!(
            block_on(control_flow_truth_from_value(&runtime, &value, "branch")).unwrap(),
            expected
        );
        assert!(block_on(logical_truth_from_value(&value, "short-circuit")).is_err());
    }
}

#[test]
fn accepts_scalar_logical_and_numeric_values() {
    assert!(!block_on(logical_truth_from_value(&Value::Bool(false), "condition")).unwrap());
    assert!(block_on(logical_truth_from_value(
        &Value::Int(IntValue::I32(-2)),
        "condition"
    ))
    .unwrap());
    assert!(!block_on(logical_truth_from_value(&Value::Num(0.0), "condition")).unwrap());
    assert!(block_on(logical_truth_from_value(
        &Value::LogicalArray(LogicalArray::new(vec![1], vec![1, 1]).unwrap()),
        "condition"
    ))
    .unwrap());
    assert!(block_on(logical_truth_from_value(
        &Value::Tensor(Tensor::new_2d(vec![3.0], 1, 1).unwrap()),
        "condition"
    ))
    .unwrap());
}

#[test]
fn rejects_nonscalar_and_non_numeric_values_with_semantic_identity() {
    let error = block_on(logical_truth_from_value(
        &Value::Tensor(Tensor::new_2d(vec![1.0, 2.0], 1, 2).unwrap()),
        "if condition",
    ))
    .unwrap_err();
    assert_eq!(error.identifier(), Some("RunMat:InvalidConditionType"));
    assert!(error
        .to_string()
        .contains("if condition: expected scalar logical or numeric value"));
}

#[test]
fn host_scalar_branch_truth_matches_the_async_rule() {
    let runtime = crate::context::RuntimeContext::new(std::rc::Rc::new(
        crate::execution::RuntimeExecutionService::new(),
    ));
    for value in [
        Value::Bool(true),
        Value::Bool(false),
        Value::Num(0.0),
        Value::Num(-0.0),
        Value::Num(2.5),
        Value::Num(f64::NAN),
        Value::Int(IntValue::I8(0)),
        Value::Int(IntValue::U16(3)),
    ] {
        let ready = control_flow_truth_from_host_scalar(&value, "branch")
            .expect("host scalar completes without a gather");
        let full = block_on(control_flow_truth_from_value(&runtime, &value, "branch"));
        match (ready, full) {
            (Ok(left), Ok(right)) => assert_eq!(left, right, "{value:?}"),
            (Err(left), Err(right)) => assert_eq!(left.to_string(), right.to_string()),
            (left, right) => panic!("{value:?}: {left:?} vs {right:?}"),
        }
    }
    for value in [
        Value::Tensor(Tensor::new_2d(vec![1.0], 1, 1).unwrap()),
        Value::LogicalArray(LogicalArray::new(vec![1], vec![1, 1]).unwrap()),
        Value::String("x".into()),
        Value::CharArray(runmat_value::CharArray::new_row("")),
    ] {
        assert!(control_flow_truth_from_host_scalar(&value, "branch").is_none());
    }
}
