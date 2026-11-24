//! Extend a trailing row axis through canonical string and text owners.
use super::*;
use crate::context::{
    host_allocation::{
        host_allocation_runtime_error, CapturedHostAllocation, HostAllocationError,
        HostAllocationPlan, HostAllocationPolicy, HostAllocationReceipt,
    },
    RuntimeContext,
};
use crate::execution::RootedValue;
use runmat_value::{ExactArrayStorage, SharedShape, StringElement};

fn labels(value: &Value) -> BuiltinResult<usize> {
    let (shape, count) = match value {
        Value::String(_) => return Ok(1),
        Value::StringArray(value) => {
            value.validate_layout().map_err(invalid_variable)?;
            (value.shape(), value.data().len())
        }
        Value::Cell(value) => {
            value.validate_layout().map_err(invalid_variable)?;
            (value.shape.as_slice(), value.data().len())
        }
        _ => return Err(invalid_variable("table: row names must be a text vector")),
    };
    if shape.iter().take(2).filter(|&&n| n > 1).count() > 1 || shape.iter().skip(2).any(|&n| n != 1)
    {
        return Err(invalid_variable("table: row names must be a text vector"));
    }
    Ok(count)
}
fn label(value: &Value, index: usize) -> BuiltinResult<Value> {
    match value {
        Value::String(_) if index == 0 => Ok(value.clone()),
        Value::StringArray(value) => value
            .data()
            .get(index)
            .cloned()
            .map(Value::String)
            .ok_or_else(|| invalid_variable("table: missing row-name slot")),
        Value::Cell(value) => value
            .get_column_major(index)
            .cloned()
            .ok_or_else(|| invalid_variable("table: missing row-name cell")),
        _ => Err(invalid_variable("table: missing row-name slot")),
    }
}

/// Select a row axis by ordinal, independently of legacy row/column storage.
/// New slots, shape and retained UTF-8 owners use the existing admitted owners.
pub(super) fn select_owned(
    runtime: Option<&RuntimeContext>,
    source: &Value,
    height: usize,
    rows: &[usize],
) -> BuiltinResult<RootedValue> {
    use crate::indexing::plan::admission;
    let owner = admission::Owner::new(runtime)?;
    let managed = HostAllocationReceipt::policy(runtime).map_err(|cause| {
        host_allocation_runtime_error(
            runtime,
            "RunMat:table:HostAllocation",
            "row-name selection authority failed",
            cause,
        )
    })? == HostAllocationPolicy::Managed;
    let source = RootedValue::in_optional_context(source.clone(), runtime)?;
    if labels(source.value())? != height {
        return Err(invalid_variable(
            "table: row names must match the source height",
        ));
    }
    let values = admission::array(runtime, rows.len(), |index| {
        let row = rows[index];
        if row >= height {
            return Err(invalid_index(
                "table: row-name selection exceeds source height",
            ));
        }
        let value = label(source.value(), row)?;
        if !matches!(
            value,
            Value::String(_) | Value::StringArray(_) | Value::CharArray(_)
        ) {
            return Err(invalid_variable(
                "table: row names must contain scalar text",
            ));
        }
        let text = crate::call::argument_text::convert(&value, runtime)?;
        if text.is_empty() {
            return Err(invalid_variable("table: row names must not be empty"));
        }
        Ok(StringElement::Text(text))
    })?;
    let shape = admission::shape(runtime, 2, |axis| {
        Ok(if axis == 0 { rows.len() } else { 1 })
    })?;
    let names = if managed {
        StringArray::from_admitted(values, shape)
    } else {
        StringArray::from_shared_storage(values, shape)
    }
    .map_err(invalid_variable)?;
    owner.check()?;
    RootedValue::in_optional_context(Value::StringArray(names), runtime)
}

/// R2026a's table append example uses Row4/Row5/Row6 at those output rows.
/// Only trailing extension with no generated-name collision is qualified here.
/// The returned axis is the sole replacement passed to the table transaction.
/// Extend a table row-name axis to `target` rows, keeping the source names
/// in order after `leading` new rows. A new row gets the default name
/// `RowN`, where N is its position in the result. A default name that equals
/// an existing name gets the first free `_1`, `_2`, ... suffix, as
/// `matlab.lang.makeUniqueStrings` does.
pub(crate) async fn extend_default_row_names(
    runtime: Option<&RuntimeContext>,
    source: &Value,
    rows: usize,
    target: usize,
    leading: usize,
    owner: Option<&CapturedHostAllocation>,
) -> BuiltinResult<RootedValue> {
    let allocation = |cause| {
        let mut error = host_allocation_runtime_error(
            runtime,
            "RunMat:paddata:AllocationFailed",
            "row-name extension admission failed",
            cause,
        );
        error.gpu_gather_retry = crate::GpuGatherRetry::Never;
        error
    };
    let authority = || match (runtime, owner) {
        (Some(runtime), Some(owner)) => owner.check(runtime).map_err(allocation),
        (None, None) => Ok(()),
        _ => Err(allocation(HostAllocationError::StaleAuthority)),
    };
    authority()?;
    let source = RootedValue::in_optional_context(source.clone(), runtime)?;
    if labels(source.value())? != rows || rows == 0 || target <= rows {
        return Err(invalid_variable("paddata: named-row extension requires a complete nonempty source axis and a larger target"));
    }
    let captured = runtime.zip(owner);
    let stage_text = |value: &Value| match captured {
        Some((runtime, owner)) => {
            crate::call::argument_text::convert_staged_captured(value, runtime, owner)
        }
        None => crate::call::argument_text::convert(value, None),
    };
    let raw = ExactArrayStorage::<StringElement>::requested_bytes(target)
        .map_err(|cause| allocation(cause.into()))?
        .checked_add(
            SharedShape::requested_bytes_for_rank(2).map_err(|cause| allocation(cause.into()))?,
        )
        .ok_or_else(|| allocation(HostAllocationError::Overflow))?;
    let retained = HostAllocationPlan::retained_exact_output_bytes(
        u64::try_from(raw).map_err(|_| allocation(HostAllocationError::Overflow))?,
        2,
    )
    .map_err(allocation)?;
    let plan = HostAllocationPlan::new(0, retained).map_err(allocation)?;
    let receipt = match runtime.zip(owner) {
        Some((runtime, owner)) => owner.admit(runtime, plan).map_err(allocation)?,
        None => None,
    };
    let permit = receipt
        .as_ref()
        .map(|receipt| receipt.output_permit(runtime.expect("receipt has runtime")))
        .transpose()
        .map_err(allocation)?;
    let mut exact = permit
        .as_ref()
        .map(|permit| ExactArrayStorage::try_begin(target, permit))
        .transpose()
        .map_err(|cause| allocation(cause.into()))?;
    let mut ordinary = if exact.is_none() {
        Some(runmat_value::exact_capacity_vec(target).map_err(|cause| allocation(cause.into()))?)
    } else {
        None
    };
    if leading > target - rows {
        return Err(invalid_variable(
            "paddata: leading row count exceeds the added rows",
        ));
    }
    // Source names that look like default names; only these can collide.
    let mut taken = std::collections::HashSet::new();
    for index in 0..rows {
        let value = label(source.value(), index)?;
        if let Value::String(text) = &value {
            if let Some(text) = text.as_str().filter(|text| text.starts_with("Row")) {
                taken.insert(text.to_string());
            }
        } else if let Value::CharArray(chars) = &value {
            if let Some(text) = chars.row_string().filter(|text| text.starts_with("Row")) {
                taken.insert(text);
            }
        }
    }
    let mut budget = runtime.map(RuntimeContext::cpu_cooperation);
    for index in 0..target {
        authority()?;
        let text = if (leading..leading + rows).contains(&index) {
            let value = label(source.value(), index - leading)?;
            if !matches!(
                value,
                Value::String(_) | Value::StringArray(_) | Value::CharArray(_)
            ) {
                return Err(invalid_variable(
                    "paddata: row names must contain scalar text",
                ));
            }
            let text = stage_text(&value)?;
            if text.is_empty() {
                return Err(invalid_variable("paddata: row names must not be empty"));
            }
            text
        } else {
            let number = u64::try_from(
                index
                    .checked_add(1)
                    .ok_or_else(|| allocation(HostAllocationError::Overflow))?,
            )
            .map_err(|_| allocation(HostAllocationError::Overflow))?;
            let digits = stage_text(&Value::Int(runmat_value::IntValue::U64(number)))?;
            let base = format!("Row{}", digits.as_str());
            let mut unique = base.clone();
            let mut suffix = 0usize;
            while taken.contains(&unique) {
                suffix += 1;
                unique = format!("{base}_{suffix}");
            }
            taken.insert(unique.clone());
            let parts = [unique.as_str()];
            match captured {
                Some((runtime, owner)) => {
                    crate::call::argument_text::copy_parts_captured(&parts, runtime, owner)?
                }
                None => crate::call::argument_text::copy_parts(&parts, None)?,
            }
        };
        let work = u64::try_from(text.len())
            .unwrap_or(u64::MAX)
            .saturating_add(1);
        let text = StringElement::Text(text);
        if let Some(exact) = &mut exact {
            exact
                .try_push(text)
                .map_err(|_| invalid_variable("row-name output exceeded its admitted length"))?;
        } else {
            ordinary
                .as_mut()
                .expect("ordinary row-name output")
                .push(text);
        }
        if let Some(budget) = &mut budget {
            budget
                .checkpoint(work)
                .await
                .map_err(|error| error.into_runtime_error_in_context(runtime))?;
        }
        if let Some(receipt) = &receipt {
            receipt
                .checkpoint(runtime.expect("receipt has runtime"))
                .map_err(allocation)?;
        }
        authority()?;
    }
    let shape = [target, 1];
    let names = if let Some(exact) = exact {
        let values = exact
            .try_finish()
            .map_err(|_| invalid_variable("row-name output is incomplete"))?;
        let shape = SharedShape::new_admitted_from_slice(
            &shape,
            permit.as_ref().expect("exact row-name permit"),
        )
        .map_err(|cause| allocation(cause.into()))?;
        StringArray::from_admitted(values, shape).map_err(invalid_variable)?
    } else {
        StringArray::from_elements_unbounded(
            ordinary.expect("ordinary row-name output"),
            shape.to_vec(),
        )
        .map_err(invalid_variable)?
    };
    authority()?;
    RootedValue::in_optional_context(Value::StringArray(names), runtime)
}
