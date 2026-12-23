use runmat_types::OperatorKind;
use runmat_value::{LogicalArray, Value};

use crate::execution::{RootedValue, RootedValues};
use crate::runtime_error::semantic_error;
use crate::RuntimeError;

pub async fn identity(
    operator: OperatorKind,
    prototype: &Value,
) -> Result<RootedValue, RuntimeError> {
    identity_in_context(None, operator, prototype).await
}

pub async fn identity_in_context(
    context: Option<&crate::context::RuntimeContext>,
    operator: OperatorKind,
    prototype: &Value,
) -> Result<RootedValue, RuntimeError> {
    match operator {
        OperatorKind::Add | OperatorKind::Subtract => {
            like_constructor(context, "zeros", prototype).await
        }
        OperatorKind::ElementwiseMultiply => like_constructor(context, "ones", prototype).await,
        OperatorKind::MatrixMultiply => matrix_identity(context, prototype).await,
        OperatorKind::ElementwiseAnd => RootedValue::new(logical_identity(prototype, true)?)
            .map_err(|error| error.into_runtime_error()),
        OperatorKind::ElementwiseOr => RootedValue::new(logical_identity(prototype, false)?)
            .map_err(|error| error.into_runtime_error()),
        _ => Err(unsupported(operator)),
    }
}

pub async fn combine(
    operator: OperatorKind,
    accumulator: Value,
    contribution: Value,
) -> Result<RootedValue, RuntimeError> {
    let accumulator = RootedValue::new(accumulator).map_err(|error| error.into_runtime_error())?;
    combine_in_context(None, operator, accumulator, contribution).await
}

pub async fn combine_in_context(
    context: Option<&crate::context::RuntimeContext>,
    operator: OperatorKind,
    accumulator: RootedValue,
    contribution: Value,
) -> Result<RootedValue, RuntimeError> {
    let name = match operator {
        OperatorKind::Add | OperatorKind::Subtract => "plus",
        OperatorKind::ElementwiseMultiply => "times",
        OperatorKind::MatrixMultiply => "mtimes",
        OperatorKind::ElementwiseAnd => "and",
        OperatorKind::ElementwiseOr => "or",
        _ => return Err(unsupported(operator)),
    };
    let arguments = accumulator
        .with_owned(|accumulator| RootedValues::new(vec![accumulator, contribution]))
        .map_err(|error| error.into_runtime_error())?;
    dispatch(context, name, arguments.values()).await
}

async fn dispatch(
    context: Option<&crate::context::RuntimeContext>,
    name: &str,
    arguments: &[Value],
) -> Result<RootedValue, RuntimeError> {
    match context {
        Some(context) => crate::call_builtin_async_in_context(context, name, arguments).await,
        None => crate::call_builtin_async(name, arguments).await,
    }
}

async fn like_constructor(
    context: Option<&crate::context::RuntimeContext>,
    name: &str,
    prototype: &Value,
) -> Result<RootedValue, RuntimeError> {
    dispatch(
        context,
        name,
        &[Value::String("like".into()), prototype.clone()],
    )
    .await
}

async fn matrix_identity(
    context: Option<&crate::context::RuntimeContext>,
    prototype: &Value,
) -> Result<RootedValue, RuntimeError> {
    let shape =
        numeric_shape(prototype).ok_or_else(|| unsupported(OperatorKind::MatrixMultiply))?;
    let rows = shape.first().copied().unwrap_or(1);
    let columns = shape.get(1).copied().unwrap_or(1);
    if rows != columns {
        return Err(semantic_error(
            "ParallelReductionShape",
            "matrix-product reduction requires a square accumulator",
        ));
    }
    dispatch(
        context,
        "eye",
        &[
            Value::Int(runmat_value::IntValue::U64(u64::try_from(rows).map_err(
                |_| {
                    semantic_error(
                        "ParallelReductionShape",
                        "matrix-product reduction shape exceeds its portable representation",
                    )
                },
            )?)),
            Value::String("like".into()),
            prototype.clone(),
        ],
    )
    .await
}

fn logical_identity(prototype: &Value, value: bool) -> Result<Value, RuntimeError> {
    match prototype {
        Value::Bool(_) => Ok(Value::Bool(value)),
        Value::LogicalArray(array) => {
            LogicalArray::new(vec![u8::from(value); array.data.len()], array.shape.clone())
                .map(Value::LogicalArray)
                .map_err(|error| semantic_error("ParallelReductionShape", error))
        }
        _ => Err(unsupported(if value {
            OperatorKind::ElementwiseAnd
        } else {
            OperatorKind::ElementwiseOr
        })),
    }
}

fn numeric_shape(value: &Value) -> Option<Vec<usize>> {
    match value {
        Value::Num(_) | Value::Int(_) | Value::Complex(_, _) => Some(vec![1, 1]),
        Value::Tensor(value) => Some(value.shape().to_vec()),
        Value::ComplexTensor(value) => Some(value.shape().to_vec()),
        _ => None,
    }
}

fn unsupported(operator: OperatorKind) -> RuntimeError {
    semantic_error(
        "ParallelReductionType",
        format!("parallel reduction operator {operator:?} does not support this accumulator type"),
    )
}

#[cfg(test)]
mod tests;
