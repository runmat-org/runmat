//! Borrow host input and fill exact retained outputs without scan scratch.
use super::*;
use crate::context::host_allocation::{
    host_allocation_runtime_error, HostAllocationError, HostAllocationPlan,
};
use crate::context::RuntimeContext;
use runmat_value::{ExactHostTensorAllocation, OutputListInitializationError, OutputListStorage};

pub(super) fn allocation_error(
    runtime: &RuntimeContext,
    source: HostAllocationError,
) -> RuntimeError {
    let mut error = host_allocation_runtime_error(
        Some(runtime),
        "RunMat:tstat:AllocationFailed",
        "tstat: host moment output admission failed",
        source,
    );
    error.gpu_gather_retry = crate::GpuGatherRetry::Never;
    error
}

pub(super) async fn evaluate(
    runtime: &RuntimeContext,
    authority: &CapturedHostAllocation,
    input: &Value,
    count: usize,
) -> BuiltinResult<Value> {
    let (shape, dtype, len) = match input {
        Value::Num(_) => (&[1, 1][..], NumericDType::F64, 1),
        Value::Tensor(tensor) => (tensor.shape(), tensor.numeric_dtype(), tensor.len()),
        _ => unreachable!("caller admitted a real floating host input"),
    };
    let allocation = |source| allocation_error(runtime, source);
    let scalar = dtype == NumericDType::F64 && len == 1;
    let tensor_bytes = if scalar {
        0
    } else {
        HostAllocationPlan::retained_tensor_bytes(dtype, shape)
            .map_err(allocation)?
            .checked_mul(count as u64)
            .ok_or_else(|| allocation(HostAllocationError::Overflow))?
    };
    let list_bytes = if count == 2 {
        let bytes =
            OutputListStorage::requested_bytes(2).map_err(|source| allocation(source.into()))?;
        HostAllocationPlan::retained_exact_output_bytes(
            u64::try_from(bytes).map_err(|_| allocation(HostAllocationError::Overflow))?,
            1,
        )
        .map_err(allocation)?
    } else {
        0
    };
    let retained = tensor_bytes
        .checked_add(list_bytes)
        .ok_or_else(|| allocation(HostAllocationError::Overflow))?;
    let plan = HostAllocationPlan::new(0, retained).map_err(allocation)?;
    let receipt = authority
        .admit(runtime, plan)
        .map_err(allocation)?
        .ok_or_else(|| allocation(HostAllocationError::StaleAuthority))?;
    let check = || {
        authority.check(runtime).map_err(allocation)?;
        receipt.checkpoint(runtime).map_err(allocation)
    };
    let mut mean = if scalar {
        None
    } else {
        Some(
            receipt
                .exact_output_tensor(runtime, dtype, shape)
                .map_err(allocation)?,
        )
    };
    let mut variance = if scalar || count != 2 {
        None
    } else {
        Some(
            receipt
                .exact_output_tensor(runtime, dtype, shape)
                .map_err(allocation)?,
        )
    };
    let mut scalar_mean = f64::NAN;
    let mut scalar_variance = f64::NAN;
    let quantum = scan_quantum(runtime);
    let mut cooperation = runtime.cpu_cooperation();
    for start in (0usize..len).step_by(quantum) {
        check()?;
        let end = start.saturating_add(quantum).min(len);
        for index in start..end {
            let nu = match input {
                Value::Num(value) => *value,
                Value::Tensor(tensor) => match tensor
                    .numeric_value_at(index)
                    .expect("borrowed input element")
                {
                    NumericScalar::F64(value) => value,
                    NumericScalar::F32(value) => f64::from(value),
                    _ => unreachable!("caller rejected integer inputs"),
                },
                _ => unreachable!("host input"),
            };
            let (m, v) = moments(nu);
            if scalar {
                scalar_mean = m;
                scalar_variance = v;
            }
            if let Some(mean) = &mut mean {
                write(mean, dtype, index, m);
            }
            if let Some(variance) = &mut variance {
                write(variance, dtype, index, v);
            }
        }
        cooperation
            .checkpoint((end - start) as u64)
            .await
            .map_err(|error| error.into_runtime_error_in_context(Some(runtime)))?;
        check()?;
    }
    check()?;
    let mean = finish(mean, scalar_mean).map_err(allocation)?;
    if count == 1 {
        return Ok(mean);
    }
    let variance = finish(variance, scalar_variance).map_err(allocation)?;
    let permit = receipt.output_permit(runtime).map_err(allocation)?;
    let mut values = [Some(mean), Some(variance)];
    let storage = OutputListStorage::try_initialize(2, &permit, |index| {
        Ok::<_, std::convert::Infallible>(values[index].take().expect("one publication per output"))
    })
    .map_err(|source| match source {
        OutputListInitializationError::Allocation(source) => allocation(source.into()),
        OutputListInitializationError::Element(never) => match never {},
    })?;
    check()?;
    Ok(Value::output_list(storage))
}

pub(super) fn scan_quantum(runtime: &RuntimeContext) -> usize {
    match runtime.execution().cpu_cooperation_policy() {
        crate::execution::CpuCooperationPolicy::NeverYield => 1024,
        crate::execution::CpuCooperationPolicy::WorkQuantum(value) => {
            value.get().min(1024) as usize
        }
    }
}

fn write(output: &mut ExactHostTensorAllocation, dtype: NumericDType, index: usize, value: f64) {
    match dtype {
        NumericDType::F64 => output.as_f64_slice_mut().expect("double output")[index] = value,
        NumericDType::F32 => {
            output.as_f32_slice_mut().expect("single output")[index] = value as f32
        }
        _ => unreachable!("real floating output"),
    }
}

fn finish(
    output: Option<ExactHostTensorAllocation>,
    scalar: f64,
) -> Result<Value, HostAllocationError> {
    match output {
        Some(output) => output.into_tensor().map(Value::Tensor).map_err(Into::into),
        None => Ok(Value::Num(scalar)),
    }
}
