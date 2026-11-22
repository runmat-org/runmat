//! Extend proven fixed-step duration row times without inferring a calendar axis.
use super::*;
use crate::context::{
    host_allocation::{
        host_allocation_runtime_error, CapturedHostAllocation, HostAllocationError,
        HostAllocationPlan,
    },
    RuntimeContext,
};
use crate::execution::{CpuCooperationBudget, RootedValue};

pub(crate) async fn extend_regular_duration_row_times(
    runtime: Option<&RuntimeContext>,
    source: &Value,
    rows: usize,
    target: usize,
    leading: usize,
    owner: Option<&CapturedHostAllocation>,
) -> BuiltinResult<RootedValue> {
    let error = |cause| {
        let mut error = host_allocation_runtime_error(
            runtime,
            "RunMat:paddata:AllocationFailed",
            "duration row-time extension admission failed",
            cause,
        );
        error.gpu_gather_retry = crate::GpuGatherRetry::Never;
        error
    };
    let authority = || match (runtime, owner) {
        (Some(runtime), Some(owner)) => owner.check(runtime).map_err(error),
        (None, None) => Ok(()),
        _ => Err(error(HostAllocationError::StaleAuthority)),
    };
    authority()?;
    if target as u128 > (1_u128 << 53) {
        return Err(invalid_argument(
            "paddata: duration row-time indices must be exactly representable as double",
        ));
    }
    validate_explicit_row_times(source, rows)?;
    let source = RootedValue::in_optional_context(source.clone(), runtime)?;
    let Value::Object(object) = source.value() else {
        unreachable!("validated temporal axis")
    };
    if !object.is_class(runmat_types::standard::DURATION) || rows < 2 || target <= rows {
        return Err(invalid_argument("paddata: row-time extension requires at least two regular duration times and a larger target"));
    }
    if leading > target - rows {
        return Err(invalid_argument("paddata: invalid leading row-time count"));
    }
    let Some(Value::Tensor(tensor)) = object.property(runmat_builtins::DURATION_DAYS_PROPERTY)
    else {
        return Err(invalid_argument(
            "paddata: duration axis requires canonical floating host storage",
        ));
    };
    let at = |index| crate::builtins::common::tensor::tensor_value_f64(tensor, index);
    let mut budget = runtime.map(RuntimeContext::cpu_cooperation);
    let (start, step) = super::axis::exact_affine_duration_axis(
        runtime,
        tensor,
        rows,
        "paddata",
        budget.as_mut(),
        &authority,
    )
    .await?;
    let tensor =
        write_regular_row_times(runtime, owner, target, budget, "paddata", error, |index| {
            Ok(if index < leading {
                start - step * (leading - index) as f64
            } else {
                let source_index = index - leading;
                if source_index < rows {
                    at(source_index)
                } else {
                    start + step * source_index as f64
                }
            })
        })
        .await?;
    let component = RootedValue::in_optional_context(Value::Tensor(tensor), runtime)?;
    let mut output = object.clone();
    crate::execution::object::replacement::replace_properties(
        runtime,
        &mut output,
        std::iter::once((runmat_builtins::DURATION_DAYS_PROPERTY, component.value())),
        |_, cause| error(cause),
        invalid_variable,
    )?;
    authority()?;
    RootedValue::in_optional_context(Value::Object(output), runtime)
}

/// Stage one real, strictly increasing temporal column through the selected
/// allocation owner. The caller supplies only its validated scalar schedule.
pub(super) async fn write_regular_row_times(
    runtime: Option<&RuntimeContext>,
    owner: Option<&CapturedHostAllocation>,
    count: usize,
    mut budget: Option<CpuCooperationBudget>,
    builtin: &'static str,
    error: impl Fn(HostAllocationError) -> crate::RuntimeError,
    value_at: impl Fn(usize) -> BuiltinResult<f64>,
) -> BuiltinResult<Tensor> {
    let authority = || match (runtime, owner) {
        (Some(runtime), Some(owner)) => owner.check(runtime).map_err(&error),
        (None, None) => Ok(()),
        _ => Err(error(HostAllocationError::StaleAuthority)),
    };
    authority()?;
    if count as u128 > (1_u128 << 53) {
        return Err(invalid_argument(format!(
            "{builtin}: row-time indices must be exactly representable as double"
        )));
    }
    let shape = [count, 1];
    let bytes =
        HostAllocationPlan::retained_tensor_bytes(NumericDType::F64, &shape).map_err(&error)?;
    let plan = HostAllocationPlan::new(0, bytes).map_err(&error)?;
    let receipt = match runtime.zip(owner) {
        Some((runtime, owner)) => owner.admit(runtime, plan).map_err(&error)?,
        None => None,
    };
    authority()?;
    let mut exact = receipt
        .as_ref()
        .map(|receipt| {
            receipt.exact_output_tensor(
                runtime.expect("receipt has runtime"),
                NumericDType::F64,
                &shape,
            )
        })
        .transpose()
        .map_err(&error)?;
    let mut ordinary = if exact.is_none() {
        Some(runmat_value::exact_capacity_vec(count).map_err(|cause| error(cause.into()))?)
    } else {
        None
    };
    let mut previous = None;
    for index in 0..count {
        let value = value_at(index)?;
        if !value.is_finite() {
            return Err(invalid_argument(format!(
                "{builtin}: generated row times exceed finite range"
            )));
        }
        if previous.is_some_and(|time_before| value <= time_before) {
            return Err(invalid_argument(format!(
                "{builtin}: generated row times must remain strictly increasing"
            )));
        }
        previous = Some(value);
        if let Some(exact) = &mut exact {
            exact
                .set_value(index, runmat_value::NumericScalar::F64(value))
                .map_err(invalid_variable)?;
        } else {
            ordinary.as_mut().expect("ordinary output").push(value);
        }
        if let Some(budget) = &mut budget {
            budget
                .checkpoint(1)
                .await
                .map_err(|error| error.into_runtime_error_in_context(runtime))?;
        }
        if let Some(receipt) = &receipt {
            receipt
                .checkpoint(runtime.expect("receipt has runtime"))
                .map_err(&error)?;
        }
        authority()?;
    }
    match exact {
        Some(exact) => exact.into_tensor().map_err(|cause| error(cause.into())),
        None => Tensor::new(ordinary.expect("ordinary output"), shape.to_vec())
            .map_err(invalid_variable),
    }
}
