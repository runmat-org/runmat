//! Construct binary16 values and widen them into the existing host owners.

use crate::{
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
use runmat_value::{
    Binary16, ComplexElement, ComplexStorage, ComplexTensor, ExactHostComplexTensorAllocation,
    HalfArray, NumericDType, NumericStorage, Tensor, Value,
};

#[runmat_macros::runtime_builtin(
    name = "half",
    binding_variant = "default",
    builtin_path = "crate::builtins::math::elementwise::floating_conversions::half",
    context = true,
    requested_outputs = true
)]
async fn half_builtin(
    runtime: Option<RuntimeContext>,
    requested_outputs: Option<usize>,
    arguments: crate::call::BuiltinArguments,
) -> BuiltinResult<crate::execution::RootedValue> {
    let runtime = runtime.ok_or_else(|| {
        crate::runtime_error::semantic_error(
            "RunMat:half:RuntimeContextUnavailable",
            "half requires a selected runtime context",
        )
    })?;
    runtime
        .construct_half_value(arguments.view(), requested_outputs.unwrap_or(1))
        .await
}

#[derive(Clone, Copy)]
pub(crate) enum Target {
    Single,
    Double,
}
impl Target {
    fn class(self) -> NumericDType {
        match self {
            Self::Single => NumericDType::F32,
            Self::Double => NumericDType::F64,
        }
    }
}

pub(crate) async fn widen(
    runtime: Option<&RuntimeContext>,
    source: &HalfArray,
    target: Target,
) -> BuiltinResult<Value> {
    let error = |error| {
        host_allocation_runtime_error(
            runtime,
            "RunMat:half:CastAllocation",
            "widened half array",
            error,
        )
    };
    let captured = runtime
        .map(CapturedHostAllocation::capture)
        .transpose()
        .map_err(error)?;
    let check = || {
        if let Some(captured) = &captured {
            captured
                .check(runtime.expect("selected cast has a runtime"))
                .map_err(error)
        } else if HostAllocationReceipt::policy(None).map_err(error)?
            != HostAllocationPolicy::Unbounded
        {
            Err(error(HostAllocationError::StaleAuthority))
        } else {
            Ok(())
        }
    };
    check()?;
    let shape = source.shape();
    let dtype = target.class();
    let retained = if source.is_real() {
        HostAllocationPlan::retained_tensor_bytes(dtype, shape)
    } else {
        HostAllocationPlan::retained_complex_tensor_bytes(dtype, shape)
    }
    .map_err(error)?;
    let plan = HostAllocationPlan::new(0, retained).map_err(error)?;
    let receipt = HostAllocationReceipt::admit(runtime, plan).map_err(error)?;
    let mut budget = runtime.map(RuntimeContext::cpu_cooperation);
    let output = if let Some(values) = source.as_real_slice() {
        let mut output = if let Some(receipt) = &receipt {
            receipt
                .exact_output_tensor(runtime.expect("managed cast has a runtime"), dtype, shape)
                .map_err(error)?
                .into_tensor()
                .map_err(|cause| error(cause.into()))?
        } else {
            let destination = NumericStorage::zeros_exact(dtype, values.len())
                .map_err(|cause| error(cause.into()))?;
            Tensor::from_numeric_storage(destination, shape.to_vec()).map_err(invalid_layout)?
        };
        match target {
            Target::Single => {
                fill(
                    &mut budget,
                    runtime,
                    &check,
                    values,
                    output
                        .try_as_f32_slice_mut_unique()
                        .expect("new single cast backing"),
                    Binary16::to_f32,
                )
                .await?
            }
            Target::Double => {
                fill(
                    &mut budget,
                    runtime,
                    &check,
                    values,
                    output
                        .try_as_f64_slice_mut_unique()
                        .expect("new double cast backing"),
                    Binary16::to_f64,
                )
                .await?
            }
        }
        Value::Tensor(output)
    } else {
        let values = source.as_complex_slice().expect("complex half backing");
        let mut output = if let Some(receipt) = &receipt {
            receipt
                .with_output_allocation(runtime.expect("managed cast has a runtime"), |permit| {
                    ExactHostComplexTensorAllocation::new(dtype, shape, permit)?.into_tensor()
                })
                .map_err(error)?
        } else {
            let storage = match target {
                Target::Single => ComplexStorage::F32(
                    runmat_value::exact_capacity_vec_with(values.len(), |_| {
                        ComplexElement(0.0_f32, 0.0_f32)
                    })
                    .map_err(|cause| error(cause.into()))?
                    .into(),
                ),
                Target::Double => ComplexStorage::F64(
                    runmat_value::exact_capacity_vec_with(values.len(), |_| {
                        ComplexElement(0.0_f64, 0.0_f64)
                    })
                    .map_err(|cause| error(cause.into()))?
                    .into(),
                ),
            };
            ComplexTensor::from_complex_storage(storage, shape.to_vec()).map_err(invalid_layout)?
        };
        match target {
            Target::Single => {
                fill(
                    &mut budget,
                    runtime,
                    &check,
                    values,
                    output
                        .try_as_f32_slice_mut_unique()
                        .expect("new complex single cast backing"),
                    |ComplexElement(re, im)| ComplexElement(re.to_f32(), im.to_f32()),
                )
                .await?
            }
            Target::Double => {
                fill(
                    &mut budget,
                    runtime,
                    &check,
                    values,
                    output
                        .try_as_f64_slice_mut_unique()
                        .expect("new complex double cast backing"),
                    |ComplexElement(re, im)| ComplexElement(re.to_f64(), im.to_f64()),
                )
                .await?
            }
        }
        Value::ComplexTensor(output)
    };
    check()?;
    Ok(output)
}

async fn fill<T: Copy, U>(
    budget: &mut Option<CpuCooperationBudget>,
    runtime: Option<&RuntimeContext>,
    check: &impl Fn() -> BuiltinResult<()>,
    source: &[T],
    output: &mut [U],
    convert: impl Fn(T) -> U,
) -> BuiltinResult<()> {
    if source.len() != output.len() {
        return Err(invalid_layout("half cast output extent changed".into()));
    }
    for (source, output) in source.chunks(4096).zip(output.chunks_mut(4096)) {
        check()?;
        for (&source, output) in source.iter().zip(output) {
            *output = convert(source);
        }
        if let Some(budget) = budget {
            budget
                .checkpoint(source.len() as u64)
                .await
                .map_err(|error| error.into_runtime_error_in_context(runtime))?;
        }
    }
    check()
}

fn invalid_layout(detail: String) -> crate::RuntimeError {
    crate::runtime_error::semantic_error("RunMat:half:CastShape", detail)
}
