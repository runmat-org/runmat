//! Convert an issued half value directly into the existing integer storage.

use crate::{
    builtins::common::integer_conversion::IntegerClassExt,
    context::{
        host_allocation::{
            host_allocation_runtime_error, CapturedHostAllocation, HostAllocationError,
            HostAllocationPlan, HostAllocationPolicy, HostAllocationReceipt,
        },
        RuntimeContext,
    },
    execution::CpuCooperationBudget,
    BuiltinResult,
};
use runmat_types::IntegerClass;
use runmat_value::{
    ComplexElement, ComplexTensor, ExactHostIntegerComplexTensorAllocation, HalfArray,
    IntegerComplexStorage, IntegerStorage, NumericDType, NumericStorage, Tensor, Value,
};

pub(super) async fn convert(
    runtime: Option<&RuntimeContext>,
    input: &HalfArray,
    target: IntegerClass,
) -> BuiltinResult<Value> {
    let error = |cause| {
        host_allocation_runtime_error(
            runtime,
            "RunMat:half:CastAllocation",
            "could not allocate the integer cast of a half array",
            cause,
        )
    };
    let captured = runtime
        .map(CapturedHostAllocation::capture)
        .transpose()
        .map_err(error)?;
    let check = || match (&captured, runtime) {
        (Some(captured), Some(runtime)) => captured.check(runtime).map_err(error),
        _ if HostAllocationReceipt::policy(None).map_err(error)?
            == HostAllocationPolicy::Unbounded =>
        {
            Ok(())
        }
        _ => Err(error(HostAllocationError::StaleAuthority)),
    };
    check()?;
    if let Some([scalar]) = input.as_real_slice() {
        return Ok(Value::Int(target.cast_scalar(scalar.to_f64())));
    }

    let dtype = NumericDType::from(target);
    let shape = input.shape();
    let layout_error = || {
        error(HostAllocationError::Numeric(
            runmat_value::ExactHostNumericAllocationError::LayoutOverflow,
        ))
    };
    let receipt = if let (Some(captured), Some(runtime)) = (&captured, runtime) {
        let retained = if input.is_real() {
            HostAllocationPlan::retained_tensor_bytes(dtype, shape).map_err(error)?
        } else {
            type Output = ExactHostIntegerComplexTensorAllocation;
            let bytes = Output::requested_bytes_for_dimensions(dtype, input.len(), shape.len())
                .map_err(|cause| error(cause.into()))?;
            HostAllocationPlan::retained_exact_output_bytes(
                u64::try_from(bytes).map_err(|_| error(HostAllocationError::Overflow))?,
                Output::retained_claim_count(),
            )
            .map_err(error)?
        };
        captured
            .admit(
                runtime,
                HostAllocationPlan::new(0, retained).map_err(error)?,
            )
            .map_err(error)?
    } else {
        None
    };
    let check_output = || {
        check()?;
        if let (Some(receipt), Some(runtime)) = (&receipt, runtime) {
            receipt.checkpoint(runtime).map_err(error)?;
        }
        Ok(())
    };
    let mut budget = runtime.map(RuntimeContext::cpu_cooperation);
    let unbounded_storage =
        || NumericStorage::zeros_exact(dtype, input.len()).map_err(|cause| error(cause.into()));
    let output = if let Some(values) = input.as_real_slice() {
        if let (Some(receipt), Some(runtime)) = (&receipt, runtime) {
            let mut output = receipt
                .exact_output_tensor(runtime, dtype, shape)
                .map_err(error)?;
            fill(
                Some(runtime),
                values,
                &mut budget,
                &check_output,
                |i, value| output.set_value(i, target.cast_scalar(value.to_f64()).into()),
                &layout_error,
            )
            .await?;
            Value::Tensor(output.into_tensor().map_err(|cause| error(cause.into()))?)
        } else {
            let mut output = unbounded_storage()?;
            fill(
                runtime,
                values,
                &mut budget,
                &check_output,
                |i, value| output.set_value(i, target.cast_scalar(value.to_f64()).into()),
                &layout_error,
            )
            .await?;
            Value::Tensor(
                Tensor::from_numeric_storage(output, shape.to_vec()).map_err(|_| layout_error())?,
            )
        }
    } else {
        let values = input.as_complex_slice().ok_or_else(layout_error)?;
        if let (Some(receipt), Some(runtime)) = (&receipt, runtime) {
            let mut output = receipt
                .with_output_allocation(runtime, |permit| {
                    ExactHostIntegerComplexTensorAllocation::new(dtype, shape, permit)
                })
                .map_err(error)?;
            fill(
                Some(runtime),
                values,
                &mut budget,
                &check_output,
                |i, ComplexElement(real, imag)| {
                    output.set(
                        i,
                        target.cast_scalar(real.to_f64()).into(),
                        target.cast_scalar(imag.to_f64()).into(),
                    )
                },
                &layout_error,
            )
            .await?;
            Value::ComplexTensor(output.into_tensor().map_err(|cause| error(cause.into()))?)
        } else {
            let component = || -> BuiltinResult<IntegerStorage> {
                unbounded_storage()?
                    .into_integer_storage()
                    .map_err(|_| layout_error())
            };
            let mut storage = IntegerComplexStorage::new(component()?, component()?)
                .map_err(|_| layout_error())?;
            fill(
                runtime,
                values,
                &mut budget,
                &check_output,
                |i, ComplexElement(real, imag)| {
                    storage.set_exact_assignment(
                        i,
                        target.cast_scalar(real.to_f64()),
                        target.cast_scalar(imag.to_f64()),
                    )
                },
                &layout_error,
            )
            .await?;
            Value::ComplexTensor(
                ComplexTensor::new_integer(storage, shape.to_vec()).map_err(|_| layout_error())?,
            )
        }
    };
    check_output()?;
    Ok(output)
}

async fn fill<T: Copy>(
    runtime: Option<&RuntimeContext>,
    values: &[T],
    budget: &mut Option<CpuCooperationBudget>,
    check: &impl Fn() -> BuiltinResult<()>,
    mut set: impl FnMut(usize, T) -> Result<(), String>,
    layout_error: &impl Fn() -> crate::RuntimeError,
) -> BuiltinResult<()> {
    const CHUNK: usize = 4096;
    for (chunk, values) in values.chunks(CHUNK).enumerate() {
        check()?;
        for (offset, &value) in values.iter().enumerate() {
            set(chunk * CHUNK + offset, value).map_err(|_| layout_error())?;
        }
        if let Some(budget) = budget {
            budget
                .checkpoint(values.len() as u64)
                .await
                .map_err(|error| error.into_runtime_error_in_context(runtime))?;
        }
    }
    Ok(())
}
