use runmat_accelerate_api::GpuTensorHandle;
use runmat_value::Value;

use crate::builtins::common::{gpu_helpers, provider_restore, tensor};
use crate::builtins::math::elementwise::integer_arithmetic::{try_integer_binary, IntegerBinaryOp};
use crate::BuiltinResult;

use super::{errors, provider, NAME};

pub(super) async fn evaluate(
    base: &Value,
    exponent: &Value,
    context: Option<&crate::context::RuntimeContext>,
) -> BuiltinResult<Value> {
    let restore_source = gpu_helpers::select_resident_output_source(
        [base, exponent]
            .into_iter()
            .filter_map(|value| match value {
                Value::GpuTensor(handle) => Some(handle.clone()),
                _ => None,
            }),
        NAME,
    )
    .map_err(errors::map_control_flow)?;
    let integer_base = contains_integer(base);
    if integer_base && is_scalar(base) && is_scalar(exponent) {
        let base_host = gather(base).await?;
        let exponent_host = gather(exponent).await?;
        if let Some(result) =
            try_integer_binary(&base_host, &exponent_host, IntegerBinaryOp::Power, NAME)
                .map_err(errors::invalid_argument)?
        {
            return restore(restore_source.as_ref(), result);
        }
    }
    if !integer_base {
        if let Some(result) = provider::try_power(base, exponent).await? {
            return Ok(result);
        }
    }

    let base_host = gather(base).await?;
    let exponent_host = gather(exponent).await?;
    if let (Value::SparseTensor(matrix), Some(context)) = (&base_host, context) {
        if matrix.rows != 1 || matrix.cols != 1 {
            let exponent = match &exponent_host {
                Value::SparseTensor(s)
                    if s.rows == 1
                        && s.cols == 1
                        && !s.is_complex()
                        && s.numeric_dtype().is_some() =>
                {
                    Value::Num(s.get(0, 0).unwrap_or_default())
                }
                value => value.clone(),
            };
            let power = super::exponent::parse(&exponent)?
                .ok_or_else(|| errors::invalid_argument("expected an integer scalar exponent"))?;
            let result = sparse_power(matrix, power, context).await?;
            return restore(restore_source.as_ref(), result);
        }
    }
    let result = crate::builtins::common::elementwise::power_typed(&base_host, &exponent_host)
        .map_err(errors::map_host_power)?;
    restore(restore_source.as_ref(), result)
}

async fn sparse_power(
    matrix: &runmat_value::SparseTensor,
    power: i32,
    context: &crate::context::RuntimeContext,
) -> BuiltinResult<Value> {
    use super::super::{
        mtimes::mtimes_eval_in_context,
        solve::{evaluate_with_context, SolveOrientation},
    };
    if matrix.rows != matrix.cols {
        return Err(errors::invalid_input("mpower: expected a square matrix"));
    }
    let dtype = matrix
        .numeric_dtype()
        .filter(|d| {
            matches!(
                d,
                runmat_value::NumericDType::F32 | runmat_value::NumericDType::F64
            )
        })
        .ok_or_else(|| errors::invalid_input("mpower: expected a floating-point sparse matrix"))?;
    if matrix.rows == 0 || power == 1 {
        return Ok(Value::SparseTensor(matrix.clone()));
    }
    crate::context::host_allocation::require_unbounded_workspace(
        Some(context),
        NAME,
        "sparse matrix powers require variable-size CSC output",
    )?;
    let mut factor = Value::SparseTensor(matrix.clone());
    if power <= 0 {
        let identity = Value::SparseTensor(
            crate::builtins::array::creation::sparse::floating_identity(matrix.rows, dtype)?,
        );
        if power == 0 {
            return Ok(identity);
        }
        factor = evaluate_with_context(SolveOrientation::Left, &factor, &identity, Some(context))
            .await?;
    }
    let mut remaining = power.unsigned_abs();
    let mut result: Option<Value> = None;
    loop {
        if remaining & 1 != 0 {
            result = Some(match result {
                None => factor.clone(),
                Some(previous) => mtimes_eval_in_context(context, &previous, &factor).await?,
            });
        }
        remaining >>= 1;
        if remaining == 0 {
            return Ok(result.expect("nonzero power contains a set bit"));
        }
        factor = mtimes_eval_in_context(context, &factor, &factor).await?;
    }
}

async fn gather(value: &Value) -> BuiltinResult<Value> {
    crate::dispatcher::gather_if_needed_async(value)
        .await
        .map_err(errors::map_control_flow)
}

fn restore(source: Option<&GpuTensorHandle>, result: Value) -> BuiltinResult<Value> {
    let Some(source) = source else {
        return Ok(result);
    };
    let owner = gpu_helpers::exact_provider_for_handle(source)
        .ok_or_else(|| errors::internal("mpower: resident input owner was lost"))?;
    provider_restore::upload_value_like(owner, result, NAME, source)
        .map_err(errors::map_control_flow)
}

fn contains_integer(value: &Value) -> bool {
    match value {
        Value::Int(_) => true,
        Value::Tensor(tensor) => tensor.integer_storage().is_some(),
        Value::GpuTensor(handle) => runmat_accelerate_api::handle_integer_type(handle).is_some(),
        _ => false,
    }
}

fn is_scalar(value: &Value) -> bool {
    match value {
        Value::Num(_) | Value::Int(_) | Value::Bool(_) => true,
        Value::Tensor(tensor) => tensor::is_scalar_tensor(tensor),
        Value::LogicalArray(logical) => logical.data.len() == 1,
        Value::GpuTensor(handle) => crate::builtins::common::shape::is_scalar_shape(handle.shape()),
        _ => false,
    }
}
