//! Publish admitted final matrices, or one row cell of equal-shape matrices,
//! in the result class, without a second workspace.

use crate::context::{
    host_allocation::{
        host_allocation_runtime_error, CapturedHostAllocation, HostAllocationError,
        HostAllocationPlan,
    },
    RuntimeContext,
};
use crate::execution::RootedValue;
use crate::{BuiltinResult, RuntimeError};
use runmat_value::{
    exact_capacity_vec, CellArray, ExactHostAllocationPermit, ExactHostTensorAllocation,
    NumericDType, Tensor, Value,
};

type Checkpoint<'a> = &'a dyn Fn() -> BuiltinResult<()>;

/// One matrix of `shape`, element `index` in column-major order from `value_at`.
pub(super) fn matrix(
    runtime: Option<&RuntimeContext>,
    dtype: NumericDType,
    shape: [usize; 2],
    mut value_at: impl FnMut(usize, Checkpoint<'_>) -> BuiltinResult<f64>,
) -> BuiltinResult<RootedValue> {
    publish(
        runtime,
        dtype,
        shape,
        1,
        |_, index, check| value_at(index, check),
        |mut values| Ok(values.pop().expect("one admitted matrix")),
    )
}

/// A 1-by-`count` cell whose element `q` is a matrix of `shape`, element
/// `index` of matrix `q` from `value_at(q, index)`.
pub(super) fn matrix_cell(
    runtime: Option<&RuntimeContext>,
    dtype: NumericDType,
    shape: [usize; 2],
    count: usize,
    value_at: impl FnMut(usize, usize, Checkpoint<'_>) -> BuiltinResult<f64>,
) -> BuiltinResult<RootedValue> {
    publish(runtime, dtype, shape, count, value_at, |values| {
        CellArray::new(values, 1, count)
            .map(Value::Cell)
            .map_err(|_| super::invalid("invalid cell layout"))
    })
}

fn allocation_error(runtime: Option<&RuntimeContext>, source: HostAllocationError) -> RuntimeError {
    host_allocation_runtime_error(
        runtime,
        "RunMat:dist:AllocationFailed",
        "dist: exact output admission",
        source,
    )
}

fn publish(
    runtime: Option<&RuntimeContext>,
    dtype: NumericDType,
    shape: [usize; 2],
    count: usize,
    mut value_at: impl FnMut(usize, usize, Checkpoint<'_>) -> BuiltinResult<f64>,
    assemble: impl FnOnce(Vec<Value>) -> BuiltinResult<Value>,
) -> BuiltinResult<RootedValue> {
    let allocation = |source| allocation_error(runtime, source);
    let authority = runtime
        .map(|runtime| {
            CapturedHostAllocation::capture(runtime).map(|authority| (runtime, authority))
        })
        .transpose()
        .map_err(allocation)?;
    let length = shape[0]
        .checked_mul(shape[1])
        .ok_or_else(|| allocation(HostAllocationError::Overflow))?;
    let bytes = HostAllocationPlan::retained_tensor_bytes(dtype, &shape)
        .map_err(allocation)?
        .checked_mul(u64::try_from(count).map_err(|_| allocation(HostAllocationError::Overflow))?)
        .ok_or_else(|| allocation(HostAllocationError::Overflow))?;
    let plan = HostAllocationPlan::new(0, bytes).map_err(allocation)?;
    let receipt = match &authority {
        Some((runtime, authority)) => authority.admit(runtime, plan).map_err(allocation)?,
        None => None,
    };
    let checkpoint = || {
        if let Some((runtime, authority)) = &authority {
            authority.check(runtime).map_err(allocation)?;
            if let Some(receipt) = &receipt {
                receipt.checkpoint(runtime).map_err(allocation)?;
            }
        }
        Ok(())
    };
    let mut evaluate = |matrix: usize, index: usize| {
        if index.is_multiple_of(1024) {
            checkpoint()?;
        }
        value_at(matrix, index, &checkpoint)
    };
    checkpoint()?;
    let mut values = exact_capacity_vec(count).map_err(|source| allocation(source.into()))?;
    let mut build = |permit: Option<&dyn ExactHostAllocationPermit>| -> BuiltinResult<()> {
        for matrix in 0..count {
            let tensor = match permit {
                Some(permit) => {
                    let mut output = ExactHostTensorAllocation::new(dtype, &shape, permit)
                        .map_err(|source| allocation(source.into()))?;
                    if dtype == NumericDType::F32 {
                        let slice = output.as_f32_slice_mut().expect("admitted single output");
                        for (index, value) in slice.iter_mut().enumerate() {
                            *value = evaluate(matrix, index)? as f32;
                        }
                    } else {
                        let slice = output.as_f64_slice_mut().expect("admitted double output");
                        for (index, value) in slice.iter_mut().enumerate() {
                            *value = evaluate(matrix, index)?;
                        }
                    }
                    output
                        .into_tensor()
                        .map_err(|source| allocation(source.into()))?
                }
                None if dtype == NumericDType::F32 => {
                    let mut data =
                        exact_capacity_vec(length).map_err(|source| allocation(source.into()))?;
                    for index in 0..length {
                        data.push(evaluate(matrix, index)? as f32);
                    }
                    Tensor::from_f32(data, shape.to_vec())
                        .map_err(|_| super::invalid("invalid output layout"))?
                }
                None => {
                    let mut data =
                        exact_capacity_vec(length).map_err(|source| allocation(source.into()))?;
                    for index in 0..length {
                        data.push(evaluate(matrix, index)?);
                    }
                    Tensor::new(data, shape.to_vec())
                        .map_err(|_| super::invalid("invalid output layout"))?
                }
            };
            values.push(Value::Tensor(tensor));
        }
        checkpoint()
    };
    match (&receipt, runtime) {
        (Some(receipt), Some(runtime)) => receipt
            .with_output_construction(runtime, |permit| build(Some(permit)))
            .map_err(allocation)??,
        (None, _) => build(None)?,
        _ => return Err(allocation(HostAllocationError::StaleAuthority)),
    }
    checkpoint()?;
    let value = assemble(values)?;
    let result = match &authority {
        Some((runtime, authority)) => RootedValue::in_captured_context(value, runtime, authority)?,
        None => RootedValue::in_optional_context(value, None)?,
    };
    checkpoint()?;
    Ok(result)
}
