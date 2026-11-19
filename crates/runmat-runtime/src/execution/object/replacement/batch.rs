//! Atomic multi-property snapshots retaining original class/native owners.
use super::*;
use crate::context::{host_allocation::CapturedHostAllocation, RuntimeContext};

/// The caller keeps both receiver and update Values independently rooted
/// through this synchronous operation. Replay never collects a second Value or
/// reference array. Duplicate update names retain their last supplied value.
pub(crate) fn replace_properties<'a, I>(
    runtime: Option<&RuntimeContext>,
    object: &mut ObjectInstance,
    updates: I,
    allocation_error: impl Fn(&'static str, HostAllocationError) -> crate::RuntimeError,
    presentation_error: impl Fn(String) -> crate::RuntimeError,
) -> Result<(), crate::RuntimeError>
where
    I: Iterator<Item = (&'a str, &'a Value)> + Clone,
{
    let captured = runtime
        .map(CapturedHostAllocation::capture)
        .transpose()
        .map_err(|source| {
            allocation_error("object snapshot authority is no longer current", source)
        })?;
    replace(
        runtime.zip(captured.as_ref()),
        object,
        updates,
        allocation_error,
        presentation_error,
    )
}

/// Batch-edit an already-rooted receiver without taking a replacement
/// allocation decision after its caller awaits or switches execution phases.
pub(crate) fn replace_properties_captured<'a, I>(
    runtime: &RuntimeContext,
    captured: &CapturedHostAllocation,
    object: &mut ObjectInstance,
    updates: I,
    allocation_error: impl Fn(&'static str, HostAllocationError) -> crate::RuntimeError,
    presentation_error: impl Fn(String) -> crate::RuntimeError,
) -> Result<(), crate::RuntimeError>
where
    I: Iterator<Item = (&'a str, &'a Value)> + Clone,
{
    replace(
        Some((runtime, captured)),
        object,
        updates,
        allocation_error,
        presentation_error,
    )
}

fn replace<'a, I>(
    authority: Option<(&RuntimeContext, &CapturedHostAllocation)>,
    object: &mut ObjectInstance,
    updates: I,
    allocation_error: impl Fn(&'static str, HostAllocationError) -> crate::RuntimeError,
    presentation_error: impl Fn(String) -> crate::RuntimeError,
) -> Result<(), crate::RuntimeError>
where
    I: Iterator<Item = (&'a str, &'a Value)> + Clone,
{
    let checkpoint = || {
        match authority {
            Some((runtime, captured)) => captured.check(runtime),
            None => HostAllocationReceipt::policy(None).and_then(|policy| {
                if policy == HostAllocationPolicy::Unbounded {
                    Ok(())
                } else {
                    Err(HostAllocationError::StaleAuthority)
                }
            }),
        }
        .map_err(|source| {
            allocation_error("object snapshot authority is no longer current", source)
        })
    };
    checkpoint()?;
    if updates.clone().next().is_none() {
        return Ok(());
    }
    if let Some((runtime, captured)) = authority.filter(|(_, captured)| captured.is_managed()) {
        // Only first occurrences absent from the source need a new admitted
        // key owner; replay avoids an unclaimed deduplication set.
        let new_keys = updates
            .clone()
            .enumerate()
            .filter_map(|(index, (name, _))| {
                (object.property(name).is_none()
                    && !updates.clone().take(index).any(|(prior, _)| prior == name))
                .then_some(name)
            });
        let added = new_keys
            .clone()
            .try_fold(0usize, |count, _| count.checked_add(1))
            .ok_or_else(|| {
                allocation_error(
                    "object snapshot key count overflow",
                    HostAllocationError::Overflow,
                )
            })?;
        let count = object.property_count().checked_add(added).ok_or_else(|| {
            allocation_error(
                "object snapshot property count overflow",
                HostAllocationError::Overflow,
            )
        })?;
        let shape = preparation::Shape {
            properties: count,
            dynamic: object.dynamic_property_count(),
            omission: preparation::Omission::None,
        };
        let receipt = preparation::admit_captured(
            runtime,
            captured,
            object,
            &shape,
            new_keys,
            &allocation_error,
        )?;
        let mut replacement = preparation::prepare(
            runtime,
            object,
            &shape,
            &receipt,
            &allocation_error,
            &presentation_error,
        )?;
        let permit = receipt.output_permit(runtime).map_err(|source| {
            allocation_error("object snapshot permit is no longer current", source)
        })?;
        for (index, (name, value)) in updates.clone().enumerate() {
            receipt.checkpoint(runtime).map_err(|source| {
                allocation_error("object snapshot was cancelled during preparation", source)
            })?;
            if object.property(name).is_some()
                || updates.clone().take(index).any(|(prior, _)| prior == name)
            {
                replacement
                    .try_replace_existing_property(name, value.clone())
                    .map_err(|_| {
                        presentation_error("object snapshot lost an existing property".to_owned())
                    })?;
            } else {
                let key = Utf8Text::try_copy_str_exact_with(name, &permit, |_| {
                    receipt.checkpoint(runtime)
                })
                .map_err(|source| match source {
                    runmat_value::ExactArrayInitializationError::Allocation(source) => {
                        allocation_error("object snapshot key allocation failed", source.into())
                    }
                    runmat_value::ExactArrayInitializationError::Element(source) => {
                        allocation_error("object snapshot key preparation was cancelled", source)
                    }
                })?;
                replacement
                    .try_insert_prepared(key, value.clone())
                    .map_err(|source| {
                        presentation_error(format!(
                            "object snapshot key insertion failed: {}",
                            source.into_parts().0
                        ))
                    })?;
            }
        }
        let replacement = preparation::finish(runtime, replacement, &receipt, &allocation_error)?;
        checkpoint()?;
        *object = replacement;
        Ok(())
    } else {
        if !object.permits_unbounded_edit() {
            return Err(presentation_error(
                "admitted object generation cannot enter an unbounded snapshot edit".to_owned(),
            ));
        }
        let mut replacement = object
            .clone()
            .into_unbounded_builder()
            .expect("ordinary copy eligibility was checked");
        for (name, value) in updates {
            replacement.insert(name.to_owned(), value.clone());
        }
        let replacement = replacement.finish();
        checkpoint()?;
        *object = replacement;
        Ok(())
    }
}
