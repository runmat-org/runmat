//! Extend regular duration or datetime row times without inferring a calendar axis.
use super::*;
use crate::context::{
    host_allocation::{
        host_allocation_runtime_error, CapturedHostAllocation, HostAllocationError,
        HostAllocationPlan,
    },
    RuntimeContext,
};
use crate::execution::{CpuCooperationBudget, RootedValue};

pub(crate) async fn extend_regular_row_times(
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
            "paddata: row-time indices must be exactly representable as double",
        ));
    }
    validate_explicit_row_times(source, rows)?;
    let source = RootedValue::in_optional_context(source.clone(), runtime)?;
    let Value::Object(object) = source.value() else {
        unreachable!("validated temporal axis")
    };
    if let Some(zoned) =
        runmat_value::zoned_datetime::ZonedArray::from_object(object).map_err(invalid_argument)?
    {
        if rows < 2 || target <= rows || leading > target - rows {
            return Err(invalid_argument("paddata: row-time extension requires at least two regular row times and a larger target"));
        }
        let budget = runtime.map(RuntimeContext::cpu_cooperation);
        let stored = extend_zoned_row_times(
            runtime, owner, zoned, rows, target, leading, budget, &error, &authority,
        )
        .await?;
        let mut output = object.clone();
        crate::execution::object::replacement::replace_properties(
            runtime,
            &mut output,
            stored.iter().map(|(name, value)| (*name, value)),
            |_, cause| error(cause),
            invalid_variable,
        )?;
        authority()?;
        return RootedValue::in_optional_context(Value::Object(output), runtime);
    }
    let component = if object.is_class(runmat_types::standard::DURATION) {
        runmat_builtins::DURATION_DAYS_PROPERTY
    } else if object.is_class(runmat_types::standard::DATETIME)
        && object
            .property(runmat_builtins::DATETIME_SERIAL_PROPERTY)
            .is_some()
    {
        runmat_builtins::DATETIME_SERIAL_PROPERTY
    } else {
        return Err(invalid_argument(
            "paddata: row-time extension requires duration or datetime row times",
        ));
    };
    if rows < 2 || target <= rows {
        return Err(invalid_argument("paddata: row-time extension requires at least two regular row times and a larger target"));
    }
    if leading > target - rows {
        return Err(invalid_argument("paddata: invalid leading row-time count"));
    }
    let Some(Value::Tensor(tensor)) = object.property(component) else {
        return Err(invalid_argument(
            "paddata: row times require canonical floating host storage",
        ));
    };
    let at = |index| crate::builtins::common::tensor::tensor_value_f64(tensor, index);
    let mut budget = runtime.map(RuntimeContext::cpu_cooperation);
    let (start, step) =
        regular_row_time_axis(runtime, tensor, rows, budget.as_mut(), &authority).await?;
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
    let stored = RootedValue::in_optional_context(Value::Tensor(tensor), runtime)?;
    let mut output = object.clone();
    crate::execution::object::replacement::replace_properties(
        runtime,
        &mut output,
        std::iter::once((component, stored.value())),
        |_, cause| error(cause),
        invalid_variable,
    )?;
    authority()?;
    RootedValue::in_optional_context(Value::Object(output), runtime)
}

/// Row times are regular when every time lies on `start + step * index`
/// within the rounding of the stored serial values: datetime serials and
/// duration days built from hours or seconds rarely land on exact multiples.
async fn regular_row_time_axis(
    runtime: Option<&RuntimeContext>,
    tensor: &Tensor,
    rows: usize,
    mut budget: Option<&mut CpuCooperationBudget>,
    check: impl Fn() -> BuiltinResult<()>,
) -> BuiltinResult<(f64, f64)> {
    check()?;
    if tensor.integer_storage().is_some() {
        return Err(invalid_argument(
            "paddata: row times require canonical floating host storage",
        ));
    }
    let at = |index| crate::builtins::common::tensor::tensor_value_f64(tensor, index);
    let start = at(0);
    let last = at(rows - 1);
    let step = (last - start) / (rows - 1) as f64;
    let irregular = || {
        crate::build_runtime_error(
            "paddata: row times must be finite, strictly increasing and regular; \
             irregular timetables have no row-time step to extend",
        )
        .with_builtin("paddata")
        .with_identifier("RunMat:paddata:InvalidInput")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
    };
    if !start.is_finite() || !last.is_finite() || !step.is_finite() || step <= 0.0 {
        return Err(irregular());
    }
    let mut previous: Option<f64> = None;
    for index in 0..rows {
        let time = at(index);
        let expected = start + step * index as f64;
        let scale = time.abs().max(start.abs()).max((step * index as f64).abs());
        if !time.is_finite()
            || (time - expected).abs() > 64.0 * f64::EPSILON * scale
            || previous.is_some_and(|time_before| time <= time_before)
        {
            return Err(irregular());
        }
        previous = Some(time);
        if let Some(budget) = budget.as_deref_mut() {
            budget
                .checkpoint(1)
                .await
                .map_err(|cause| cause.into_runtime_error_in_context(runtime))?;
        }
        check()?;
    }
    Ok((start, step))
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

const NANOS_PER_SECOND: i128 = 1_000_000_000;

/// Zoned row times hold exact instants (whole POSIX seconds plus nanoseconds).
/// The axis is regular when every instant lies exactly on `start + step * index`
/// in elapsed nanoseconds; the added instants extend that elapsed step, so the
/// civil clock times can shift across a daylight-saving transition, as they do
/// for `t + hours(n)` on a zoned datetime.
#[allow(clippy::too_many_arguments)]
async fn extend_zoned_row_times(
    runtime: Option<&RuntimeContext>,
    owner: Option<&CapturedHostAllocation>,
    zoned: runmat_value::zoned_datetime::ZonedArray<'_>,
    rows: usize,
    target: usize,
    leading: usize,
    mut budget: Option<CpuCooperationBudget>,
    error: &impl Fn(HostAllocationError) -> crate::RuntimeError,
    authority: &impl Fn() -> BuiltinResult<()>,
) -> BuiltinResult<[(&'static str, Value); 2]> {
    use runmat_value::zoned_datetime::{PosixInstant, ZonedArrayAllocation};
    let irregular = || {
        crate::build_runtime_error(
            "paddata: row times must be present, strictly increasing and regular; \
             irregular timetables have no row-time step to extend",
        )
        .with_builtin("paddata")
        .with_identifier("RunMat:paddata:InvalidInput")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
    };
    let nanos_at = |index: usize| -> BuiltinResult<i128> {
        let instant = zoned
            .at(index)
            .map_err(invalid_argument)?
            .ok_or_else(irregular)?;
        let (seconds, nanos) = instant.parts();
        Ok(i128::from(seconds) * NANOS_PER_SECOND + i128::from(nanos))
    };
    let start = nanos_at(0)?;
    let span = nanos_at(rows - 1)? - start;
    let intervals = (rows - 1) as i128;
    if span <= 0 || span % intervals != 0 {
        return Err(irregular());
    }
    let step = span / intervals;
    for index in 0..rows {
        if nanos_at(index)? != start + step * index as i128 {
            return Err(irregular());
        }
        if let Some(budget) = &mut budget {
            budget
                .checkpoint(1)
                .await
                .map_err(|cause| cause.into_runtime_error_in_context(runtime))?;
        }
        authority()?;
    }
    let shape = [target, 1];
    let bytes = HostAllocationPlan::retained_tensor_bytes(NumericDType::I64, &shape)
        .and_then(|seconds| {
            HostAllocationPlan::retained_tensor_bytes(NumericDType::U32, &shape)?
                .checked_add(seconds)
                .ok_or(HostAllocationError::Overflow)
        })
        .map_err(error)?;
    let plan = HostAllocationPlan::new(0, bytes).map_err(error)?;
    let receipt = match runtime.zip(owner) {
        Some((runtime, owner)) => owner.admit(runtime, plan).map_err(error)?,
        None => None,
    };
    authority()?;
    let mut output = match &receipt {
        Some(receipt) => {
            let runtime = runtime.expect("receipt has runtime");
            let permit = receipt.output_permit(runtime).map_err(error)?;
            ZonedArrayAllocation::exact(&shape, &permit).map_err(|cause| error(cause.into()))?
        }
        None => ZonedArrayAllocation::new(target),
    };
    let calendar_limit = |instant: PosixInstant| {
        crate::context::RuntimeCalendarInstant::from_zoned_posix_instant(instant, zoned.time_zone())
            .is_some()
    };
    for index in 0..target {
        let offset = index as i128 - leading as i128;
        let total = start + step * offset;
        let instant = i64::try_from(total.div_euclid(NANOS_PER_SECOND))
            .ok()
            .and_then(|seconds| {
                PosixInstant::new(seconds, total.rem_euclid(NANOS_PER_SECOND) as u32)
            })
            .filter(|instant| calendar_limit(*instant))
            .ok_or_else(|| {
                invalid_argument("paddata: generated row times exceed the supported calendar range")
            })?;
        output.set(index, Some(instant));
        if let Some(budget) = &mut budget {
            budget
                .checkpoint(1)
                .await
                .map_err(|cause| cause.into_runtime_error_in_context(runtime))?;
        }
        authority()?;
    }
    output.finish(&shape).map_err(invalid_variable)
}
