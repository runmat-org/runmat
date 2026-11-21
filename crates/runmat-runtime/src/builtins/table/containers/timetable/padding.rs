//! Extend proven fixed-step duration row times without inferring a calendar axis.
use super::*;
use crate::context::{
    host_allocation::{
        host_allocation_runtime_error, HostAllocationError, HostAllocationPlan,
        HostAllocationPolicy, HostAllocationReceipt,
    },
    RuntimeContext,
};
use crate::execution::RootedValue;

pub(crate) async fn extend_regular_duration_row_times(
    runtime: Option<&RuntimeContext>,
    source: &Value,
    rows: usize,
    target: usize,
    leading: usize,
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
    let owner = HostAllocationReceipt::capture_owner(runtime).map_err(error)?;
    let authority = || match &owner {
        Some(owner) => owner
            .check(runtime.expect("owner has runtime"))
            .map_err(error),
        None => HostAllocationReceipt::policy(runtime)
            .and_then(|policy| {
                if policy == HostAllocationPolicy::Unbounded {
                    Ok(())
                } else {
                    Err(HostAllocationError::StaleAuthority)
                }
            })
            .map_err(error),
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
    let shape = [target, 1];
    let bytes =
        HostAllocationPlan::retained_tensor_bytes(NumericDType::F64, &shape).map_err(error)?;
    let plan = HostAllocationPlan::new(0, bytes).map_err(error)?;
    let receipt = owner
        .as_ref()
        .cloned()
        .map(|owner| HostAllocationReceipt::admit_captured(owner, plan))
        .transpose()
        .map_err(error)?;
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
        .map_err(error)?;
    let mut ordinary = if exact.is_none() {
        Some(runmat_value::exact_capacity_vec(target).map_err(|cause| error(cause.into()))?)
    } else {
        None
    };
    let mut previous = None;
    for index in 0..target {
        let value = if index < leading {
            start - step * (leading - index) as f64
        } else {
            let source_index = index - leading;
            if source_index < rows {
                at(source_index)
            } else {
                start + step * source_index as f64
            }
        };
        if !value.is_finite() {
            return Err(invalid_argument(
                "paddata: extended duration row times exceed finite range",
            ));
        }
        if previous.is_some_and(|time_before| value <= time_before) {
            return Err(invalid_argument(
                "paddata: extended duration row times must remain strictly increasing",
            ));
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
                .map_err(error)?;
        }
        authority()?;
    }
    let tensor = match exact {
        Some(exact) => exact.into_tensor().map_err(|cause| error(cause.into()))?,
        None => Tensor::new(ordinary.expect("ordinary output"), shape.to_vec())
            .map_err(invalid_variable)?,
    };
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
