//! Publish one admitted final double matrix, without a second workspace.

use crate::context::{
    host_allocation::{
        host_allocation_runtime_error, CapturedHostAllocation, HostAllocationError,
        HostAllocationPlan,
    },
    RuntimeContext,
};
use crate::execution::RootedValue;
use crate::BuiltinResult;
use runmat_value::{exact_capacity_vec, ExactHostTensorAllocation, NumericDType, Tensor, Value};

pub(super) fn double_matrix(
    runtime: Option<&RuntimeContext>,
    shape: [usize; 2],
    mut value_at: impl FnMut(usize, &dyn Fn() -> BuiltinResult<()>) -> BuiltinResult<f64>,
) -> BuiltinResult<RootedValue> {
    let allocation = |source| {
        host_allocation_runtime_error(
            runtime,
            "RunMat:dist:AllocationFailed",
            "dist: exact double output admission",
            source,
        )
    };
    let authority = runtime
        .map(|runtime| {
            CapturedHostAllocation::capture(runtime).map(|authority| (runtime, authority))
        })
        .transpose()
        .map_err(allocation)?;
    let length = shape[0]
        .checked_mul(shape[1])
        .ok_or_else(|| allocation(HostAllocationError::Overflow))?;
    let bytes =
        HostAllocationPlan::retained_tensor_bytes(NumericDType::F64, &shape).map_err(allocation)?;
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
    let mut evaluate = |index: usize| {
        if index.is_multiple_of(1024) {
            checkpoint()?;
        }
        value_at(index, &checkpoint)
    };
    checkpoint()?;
    let tensor = match (&receipt, runtime) {
        (Some(receipt), Some(runtime)) => receipt
            .with_output_construction(runtime, |permit| {
                let mut output = ExactHostTensorAllocation::new(NumericDType::F64, &shape, permit)
                    .map_err(|source| allocation(source.into()))?;
                for (index, value) in output
                    .as_f64_slice_mut()
                    .expect("admitted double output")
                    .iter_mut()
                    .enumerate()
                {
                    *value = evaluate(index)?;
                }
                checkpoint()?;
                output
                    .into_tensor()
                    .map_err(|source| allocation(source.into()))
            })
            .map_err(allocation)??,
        (None, _) => {
            let mut data =
                exact_capacity_vec(length).map_err(|source| allocation(source.into()))?;
            for index in 0..length {
                data.push(evaluate(index)?);
            }
            Tensor::new(data, shape.to_vec())
                .map_err(|_| super::invalid("invalid output layout"))?
        }
        _ => return Err(allocation(HostAllocationError::StaleAuthority)),
    };
    checkpoint()?;
    let value = Value::Tensor(tensor);
    let result = match &authority {
        Some((runtime, authority)) => RootedValue::in_captured_context(value, runtime, authority)?,
        None => RootedValue::in_optional_context(value, None)?,
    };
    checkpoint()?;
    Ok(result)
}
