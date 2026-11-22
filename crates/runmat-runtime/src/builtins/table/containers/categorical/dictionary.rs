//! Extend category dictionaries through canonical string collection and text owners.
use super::*;
use crate::context::host_allocation::{
    host_allocation_runtime_error, CapturedHostAllocation, HostAllocationError, HostAllocationPlan,
    HostAllocationPolicy, HostAllocationReceipt,
};
use crate::context::RuntimeContext;
use crate::execution::CpuCooperationBudget;
use runmat_value::{ExactArrayStorage, SharedShape, Utf8Text};

pub(super) fn selected_categorical_text(
    text: &Utf8Text,
    runtime: &RuntimeContext,
    captured: &CapturedHostAllocation,
) -> BuiltinResult<Utf8Text> {
    if text.has_retained_claim() || !captured.is_managed() {
        Ok(text.clone())
    } else {
        crate::call::argument_text::copy_parts_captured(&[text.as_str()], runtime, captured)
    }
}

/// Allocate a new dictionary in declared order. The new slots and shape
/// retain their own claims. An unclaimed source label is copied so abandoned
/// construction cannot leave a new claim on the original dictionary.
pub(super) async fn selected_categorical_dictionary<'a>(
    runtime: Option<&RuntimeContext>,
    captured: Option<&CapturedHostAllocation>,
    count: usize,
    texts: impl Iterator<Item = &'a Utf8Text>,
) -> BuiltinResult<StringArray> {
    let error = |cause| {
        host_allocation_runtime_error(
            runtime,
            "RunMat:categorical:AllocationFailed",
            "categorical dictionary output admission failed",
            cause,
        )
    };
    let authority = runtime.zip(captured);
    let check = || {
        match authority {
            Some((runtime, captured)) => captured.check(runtime),
            None => HostAllocationReceipt::policy(runtime).and_then(|policy| match policy {
                HostAllocationPolicy::Unbounded => Ok(()),
                _ => Err(HostAllocationError::StaleAuthority),
            }),
        }
        .map_err(error)
    };
    check()?;
    let shape = [1, count];
    let mut cpu = authority.map(|(runtime, owner)| {
        CpuCooperationBudget::new(runtime.execution().clone(), owner.cancellation_token())
    });
    if let Some((runtime, owner)) = authority.filter(|(_, owner)| owner.is_managed()) {
        let bytes =
            StringArray::requested_bytes_for_new_dimensions(count, shape.len(), std::iter::empty())
                .map_err(|cause| error(cause.into()))?;
        let retained = HostAllocationPlan::retained_exact_output_bytes(
            u64::try_from(bytes).map_err(|_| error(HostAllocationError::Overflow))?,
            1 + usize::from(count != 0),
        )
        .map_err(error)?;
        let receipt = owner
            .admit(
                runtime,
                HostAllocationPlan::new(0, retained).map_err(error)?,
            )
            .map_err(error)?
            .ok_or_else(|| error(HostAllocationError::StaleAuthority))?;
        let permit = receipt.output_permit(runtime).map_err(error)?;
        let mut slots =
            ExactArrayStorage::try_begin(count, &permit).map_err(|cause| error(cause.into()))?;
        for text in texts {
            check()?;
            let output = selected_categorical_text(text, runtime, owner)?;
            slots.try_push(StringElement::Text(output)).map_err(|_| {
                invalid_variable("categorical dictionary slots exceeded their selected extent")
            })?;
            dictionary_turn(&mut cpu, Some(runtime)).await?;
            receipt.checkpoint(runtime).map_err(error)?;
        }
        let slots = slots
            .try_finish()
            .map_err(|_| invalid_variable("categorical dictionary slots are incomplete"))?;
        let shape = SharedShape::new_admitted_from_slice(&shape, &permit)
            .map_err(|cause| error(cause.into()))?;
        receipt.checkpoint(runtime).map_err(error)?;
        check()?;
        StringArray::from_admitted(slots, shape).map_err(invalid_variable)
    } else {
        let mut elements =
            runmat_value::exact_capacity_vec(count).map_err(|cause| error(cause.into()))?;
        for text in texts {
            check()?;
            if elements.len() == count {
                return Err(invalid_variable(
                    "categorical dictionary slots exceeded their selected extent",
                ));
            }
            elements.push(StringElement::Text(text.clone()));
            dictionary_turn(&mut cpu, runtime).await?;
        }
        check()?;
        StringArray::from_elements_unbounded(elements, shape.to_vec()).map_err(invalid_variable)
    }
}

async fn dictionary_turn(
    cpu: &mut Option<CpuCooperationBudget>,
    runtime: Option<&RuntimeContext>,
) -> BuiltinResult<()> {
    if let Some(cpu) = cpu {
        cpu.checkpoint(1)
            .await
            .map_err(|error| error.into_runtime_error_in_context(runtime))?;
    }
    Ok(())
}

/// Retain the interval order from a numeric bin plan, even when an interval
/// has no matching observation. The caller admits the unbounded bin plan.
pub(crate) fn categorical_bin_column(
    source: &Value,
    assignments: Vec<Option<usize>>,
    categories: Vec<String>,
) -> BuiltinResult<Value> {
    categorical_bin_column_with_shape(
        super::value_shape_or_column(source)?,
        assignments,
        categories,
    )
}

pub(crate) fn categorical_bin_column_with_shape(
    shape: Vec<usize>,
    assignments: Vec<Option<usize>>,
    categories: Vec<String>,
) -> BuiltinResult<Value> {
    let codes = assignments
        .into_iter()
        .map(|assignment| match assignment {
            None => Ok(f64::NAN),
            Some(index) if index < categories.len() => Ok((index + 1) as f64),
            Some(_) => Err(invalid_argument("categorical bin index is out of bounds")),
        })
        .collect::<BuiltinResult<Vec<_>>>()?;
    super::categorical_object_from_codes_with_shape(
        shape,
        codes,
        categories,
        CATEGORICAL_CLASS,
        true,
        false,
    )
}

/// The caller validates uniqueness/protection and retains the source and label.
/// Existing UTF-8 owners are promoted or retained rather than copied.
pub(crate) async fn append_categorical_category(
    runtime: Option<&RuntimeContext>,
    source: &StringArray,
    label: &Value,
) -> BuiltinResult<StringArray> {
    let error = |cause: HostAllocationError| {
        let mut error = host_allocation_runtime_error(
            runtime,
            "RunMat:categorical:AllocationFailed",
            "categorical dictionary extension admission failed",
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
    let count = source
        .data()
        .len()
        .checked_add(1)
        .ok_or_else(|| error(HostAllocationError::Overflow))?;
    let raw = ExactArrayStorage::<StringElement>::requested_bytes(count)
        .map_err(|cause| error(cause.into()))?
        .checked_add(SharedShape::requested_bytes_for_rank(2).map_err(|cause| error(cause.into()))?)
        .ok_or_else(|| error(HostAllocationError::Overflow))?;
    let retained = HostAllocationPlan::retained_exact_output_bytes(
        u64::try_from(raw).map_err(|_| error(HostAllocationError::Overflow))?,
        2,
    )
    .map_err(error)?;
    let receipt = HostAllocationReceipt::admit(
        runtime,
        HostAllocationPlan::new(0, retained).map_err(error)?,
    )
    .map_err(error)?;
    authority()?;
    let mut budget = runtime.map(RuntimeContext::cpu_cooperation);
    let shape = [1, count];
    let result = if let Some(receipt) = &receipt {
        let context = runtime.expect("receipt has runtime");
        let permit = receipt.output_permit(context).map_err(error)?;
        let mut values =
            ExactArrayStorage::try_begin(count, &permit).map_err(|cause| error(cause.into()))?;
        for index in 0..count {
            let value = if index == source.data().len() {
                crate::call::argument_text::convert(label, runtime)?
            } else {
                crate::call::argument_text::convert(
                    &Value::String(source.data()[index].clone()),
                    runtime,
                )?
            };
            values.try_push(StringElement::Text(value)).map_err(|_| {
                invalid_argument("categorical dictionary exceeded its admitted length")
            })?;
            if let Some(budget) = &mut budget {
                budget
                    .checkpoint(1)
                    .await
                    .map_err(|error| error.into_runtime_error_in_context(runtime))?;
            }
            receipt.checkpoint(context).map_err(error)?;
            authority()?;
        }
        let values = values
            .try_finish()
            .map_err(|_| invalid_argument("categorical dictionary is incomplete"))?;
        let shape = SharedShape::new_admitted_from_slice(&shape, &permit)
            .map_err(|cause| error(cause.into()))?;
        receipt.checkpoint(context).map_err(error)?;
        StringArray::from_admitted(values, shape).map_err(invalid_variable)?
    } else {
        let mut values = Vec::with_capacity(count);
        for value in source.data() {
            values.push(value.clone());
            if let Some(budget) = &mut budget {
                budget
                    .checkpoint(1)
                    .await
                    .map_err(|error| error.into_runtime_error_in_context(runtime))?;
            }
            authority()?;
        }
        values.push(StringElement::Text(crate::call::argument_text::convert(
            label, runtime,
        )?));
        StringArray::from_elements_unbounded(values, shape.to_vec()).map_err(invalid_variable)?
    };
    authority()?;
    Ok(result)
}
