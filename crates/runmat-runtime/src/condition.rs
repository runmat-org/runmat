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
            all_nonzero(runtime, array.data.len(), |index| array.data[index] != 0).await
        }
        Value::Tensor(tensor) => {
            all_nonzero(runtime, tensor_element_len(tensor), |index| {
                tensor
                    .numeric_value_at(index)
                    .is_some_and(|value| !value.is_zero())
            })
            .await
        }
        // Character codes are real numbers (if.html: a nonempty result whose
        // elements are all nonzero), so `if ''` is false and `if 'a'` true.
        Value::CharArray(array) => {
            let data = array.data();
            all_nonzero(runtime, data.len(), |index| data[index].raw() != 0).await
        }
        Value::SparseTensor(tensor) if !tensor.is_complex() => {
            let elements = tensor.rows.checked_mul(tensor.cols).ok_or_else(|| {
                invalid_condition(label, "sparse dimensions exceed platform limits".into())
            })?;
            if elements == 0 || tensor.nnz() != elements {
                return Ok(false);
            }
            all_nonzero(runtime, elements, |index| {
                tensor
                    .numeric_value_at(index)
                    .is_some_and(|value| !value.is_zero())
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
    nonzero: impl Fn(usize) -> bool,
) -> Result<bool, RuntimeError> {
    let mut cooperation = runtime.cpu_cooperation();
    cooperation
        .checkpoint(0)
        .await
        .map_err(|error| error.into_runtime_error_in_context(Some(runtime)))?;
    for start in (0..len).step_by(4096) {
        let end = start.saturating_add(4096).min(len);
        let result = (start..end).all(&nonzero);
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
    match value {
        Value::Bool(flag) => Ok(*flag),
        Value::Int(integer) => Ok(!integer.is_zero()),
        Value::Num(number) => Ok(*number != 0.0),
        Value::LogicalArray(array) if array.data.len() == 1 => Ok(array.data[0] != 0),
        Value::LogicalArray(array) => Err(invalid_condition(
            label,
            format!("logical array with {} elements", array.data.len()),
        )),
        Value::Tensor(tensor) if is_scalar_tensor(tensor) => Ok(tensor_value_f64(tensor, 0) != 0.0),
        Value::Tensor(tensor) => Err(invalid_condition(
            label,
            format!("numeric array with {} elements", tensor_element_len(tensor)),
        )),
        Value::SparseTensor(tensor)
            if tensor.rows == 1 && tensor.cols == 1 && !tensor.is_complex() =>
        {
            Ok(tensor
                .numeric_value_at(0)
                .is_some_and(|value| !value.is_zero()))
        }
        other => Err(invalid_condition(label, crate::value_text!(other))),
    }
}

fn invalid_condition(label: &str, actual: String) -> RuntimeError {
    semantic_error(
        "InvalidConditionType",
        format!("{label}: expected scalar logical or numeric value, got {actual}"),
    )
}

#[cfg(test)]
mod tests;
