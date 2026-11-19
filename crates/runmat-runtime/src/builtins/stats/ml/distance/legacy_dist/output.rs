//! Publish one admitted final double matrix, without a second workspace.

use crate::context::{
    host_allocation::{
        host_allocation_runtime_error, HostAllocationError, HostAllocationPlan,
        HostAllocationPolicy, HostAllocationReceipt,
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
    let cancellation = runtime.map(RuntimeContext::cancellation);
    let check_token = || {
        if let (Some(runtime), Some(token)) = (runtime, &cancellation) {
            if token.is_cancelled() {
                return Err(allocation(HostAllocationError::Cancelled));
            }
            if !token.same_generation(&runtime.cancellation()) {
                return Err(allocation(HostAllocationError::StaleAuthority));
            }
        }
        Ok(())
    };
    check_token()?;
    let length = shape[0]
        .checked_mul(shape[1])
        .ok_or_else(|| allocation(HostAllocationError::Overflow))?;
    let bytes =
        HostAllocationPlan::retained_tensor_bytes(NumericDType::F64, &shape).map_err(allocation)?;
    let receipt = HostAllocationReceipt::admit(
        runtime,
        HostAllocationPlan::new(0, bytes).map_err(allocation)?,
    )
    .map_err(allocation)?;
    let checkpoint = || {
        check_token()?;
        match (&receipt, runtime) {
            (Some(receipt), Some(runtime)) => receipt.checkpoint(runtime).map_err(allocation)?,
            (None, _) => {
                if HostAllocationReceipt::policy(runtime).map_err(allocation)?
                    != HostAllocationPolicy::Unbounded
                {
                    return Err(allocation(HostAllocationError::StaleAuthority));
                }
            }
            _ => return Err(allocation(HostAllocationError::StaleAuthority)),
        }
        check_token()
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
    let result = RootedValue::in_optional_context(Value::Tensor(tensor), runtime)?;
    checkpoint()?;
    Ok(result)
}
