//! Executor-neutral condition conversion.
//!
//! Bytecode, native, and browser executors must agree on which runtime values
//! are valid conditions and how accelerator-backed values are gathered.

use runmat_value::Value;

use crate::builtins::common::tensor::{is_scalar_tensor, tensor_element_len, tensor_value_f64};
use crate::{gather_if_needed_async, runtime_error::semantic_error, RuntimeError};

/// Branches accept nonempty real numeric/logical arrays whose elements are all
/// nonzero. Short-circuit operators use the separate scalar conversion below.
pub async fn control_flow_truth_from_value(
    runtime: &crate::context::RuntimeContext,
    value: &Value,
    label: &str,
) -> Result<bool, RuntimeError> {
    let gathered;
    let value = if matches!(value, Value::GpuTensor(_)) {
        gathered = runtime.scope(gather_if_needed_async(value)).await?;
        &gathered
    } else {
        value
    };
    match value {
        Value::LogicalArray(array) => {
            all_nonzero(
                runtime,
                array.data.len(),
                |index| Ok(array.data[index] != 0),
            )
            .await
        }
        Value::Tensor(tensor) => {
            all_nonzero(runtime, tensor_element_len(tensor), |index| {
                match tensor.numeric_value_at(index) {
                    Some(value) if value.is_nan() => Err(logical_nan_error()),
                    Some(value) => Ok(!value.is_zero()),
                    None => Ok(false),
                }
            })
            .await
        }
        // Character codes are real numbers (if.html: a nonempty result whose
        // elements are all nonzero), so `if ''` is false and `if 'a'` true.
        Value::CharArray(array) => {
            let data = array.data();
            all_nonzero(runtime, data.len(), |index| Ok(data[index].raw() != 0)).await
        }
        Value::SparseTensor(tensor) if !tensor.is_complex() => {
            let elements = tensor.rows.checked_mul(tensor.cols).ok_or_else(|| {
                invalid_condition(label, "sparse dimensions exceed platform limits".into())
            })?;
            if elements == 0 || tensor.nnz() != elements {
                return Ok(false);
            }
            all_nonzero(runtime, elements, |index| {
                match tensor.numeric_value_at(index) {
                    Some(value) if value.is_nan() => Err(logical_nan_error()),
                    Some(value) => Ok(!value.is_zero()),
                    None => Ok(false),
                }
            })
            .await
        }
        _ => scalar_truth_from_host_value(value, label),
    }
}

/// Branch truth for a logical, integer or double scalar, which needs no
/// gather or element scan. Every other value returns `None` and takes
/// `control_flow_truth_from_value`, so a value kind that function learns to
/// accept (character arrays, for example) is never rejected here first.
pub fn control_flow_truth_from_host_scalar(
    value: &Value,
    label: &str,
) -> Option<Result<bool, RuntimeError>> {
    match value {
        Value::Bool(_) | Value::Int(_) | Value::Num(_) => {
            Some(scalar_truth_from_host_value(value, label))
        }
        _ => None,
    }
}

async fn all_nonzero(
    runtime: &crate::context::RuntimeContext,
    len: usize,
    nonzero: impl Fn(usize) -> Result<bool, RuntimeError>,
) -> Result<bool, RuntimeError> {
    let mut cooperation = runtime.cpu_cooperation();
    cooperation
        .checkpoint(0)
        .await
        .map_err(|error| error.into_runtime_error_in_context(Some(runtime)))?;
    for start in (0..len).step_by(4096) {
        let end = start.saturating_add(4096).min(len);
        let mut result = true;
        for index in start..end {
            if !nonzero(index)? {
                result = false;
                break;
            }
        }
        cooperation
            .checkpoint((end - start) as u64)
            .await
            .map_err(|error| error.into_runtime_error_in_context(Some(runtime)))?;
        if !result {
            return Ok(false);
        }
    }
    Ok(len != 0)
}

/// Convert a runtime value to the scalar truth value required by logical
/// operators. Branch-array reduction uses `control_flow_truth_from_value`.
pub async fn logical_truth_from_value(value: &Value, label: &str) -> Result<bool, RuntimeError> {
    let gathered;
    let value = if matches!(value, Value::GpuTensor(_)) {
        gathered = gather_if_needed_async(value)
            .await
            .map_err(|error| RuntimeError::new(format!("{label}: {error}")))?;
        &gathered
    } else {
        value
    };
    scalar_truth_from_host_value(value, label)
}

fn scalar_truth_from_host_value(value: &Value, label: &str) -> Result<bool, RuntimeError> {
    if let Some(flag) = crate::builtins::introspection::switch_state::state(value) {
        return Ok(flag);
    }
    match value {
        Value::Bool(flag) => Ok(*flag),
        Value::Int(integer) => Ok(!integer.is_zero()),
        Value::Num(number) => numeric_truth(*number),
        Value::LogicalArray(array) if array.data.len() == 1 => Ok(array.data[0] != 0),
        Value::LogicalArray(array) => Err(invalid_condition(
            label,
            format!("logical array with {} elements", array.data.len()),
        )),
        Value::SparseTensor(tensor)
            if tensor.rows == 1 && tensor.cols == 1 && !tensor.is_complex() =>
        {
            match tensor.numeric_value_at(0) {
                Some(x) if x.is_nan() => Err(logical_nan_error()),
                Some(x) => Ok(!x.is_zero()),
                None => Ok(false), // An unstored element is zero.
            }
        }
        Value::Tensor(tensor) if is_scalar_tensor(tensor) => {
            numeric_truth(tensor_value_f64(tensor, 0))
        }
        Value::Tensor(tensor) => Err(invalid_condition(
            label,
            format!("numeric array with {} elements", tensor_element_len(tensor)),
        )),
        other => Err(invalid_condition(label, crate::value_text!(other))),
    }
}

pub(crate) fn logical_nan_error() -> RuntimeError {
    crate::build_runtime_error("NaN values cannot be converted to logicals.")
        .with_identifier("MATLAB:nologicalnan")
        .build()
}

fn numeric_truth(value: f64) -> Result<bool, RuntimeError> {
    if value.is_nan() {
        return Err(logical_nan_error());
    }
    Ok(value != 0.0)
}

fn invalid_condition(label: &str, actual: String) -> RuntimeError {
    semantic_error(
        "InvalidConditionType",
        format!("{label}: expected scalar logical or numeric value, got {actual}"),
    )
}

#[cfg(test)]
mod tests {
    use futures::executor::block_on;
    use runmat_value::{IntValue, LogicalArray, Tensor};

    use super::*;

    #[test]
    fn branches_reduce_real_arrays_without_relaxing_short_circuit_operands() {
        let runtime = crate::context::RuntimeContext::new(std::rc::Rc::new(
            crate::execution::RuntimeExecutionService::new(),
        ));
        let nan = Value::Tensor(Tensor::new_2d(vec![1.0, f64::NAN], 1, 2).unwrap());
        let error = block_on(control_flow_truth_from_value(&runtime, &nan, "branch")).unwrap_err();
        assert_eq!(error.identifier(), Some("MATLAB:nologicalnan"));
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
        for (indices, expected) in [(vec![], false), (vec![0], true)] {
            let x = Value::SparseTensor(
                runmat_value::SparseTensor::new_logical(1, 1, vec![0, indices.len()], indices)
                    .unwrap(),
            );
            assert_eq!(
                block_on(logical_truth_from_value(&x, "condition")).unwrap(),
                expected
            );
        }
        let nan = Value::SparseTensor(
            runmat_value::SparseTensor::new(1, 1, vec![0, 1], vec![0], vec![f64::NAN]).unwrap(),
        );
        assert_eq!(
            block_on(logical_truth_from_value(&nan, "condition"))
                .unwrap_err()
                .identifier(),
            Some("MATLAB:nologicalnan")
        );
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
}
