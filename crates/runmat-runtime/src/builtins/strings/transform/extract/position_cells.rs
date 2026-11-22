//! Select characters into cell storage on the caller's original budget.

use super::{
    allocation, invalid, reserved, text_match, BuiltinResult, RuntimeContext, TextArray, Work, NAME,
};
use crate::builtins::common::character_output::{self, CharacterBuildErrors};
use crate::context::host_allocation::{HostAllocationError, HostAllocationPlan};
use runmat_value::{CellArray, CharArray, OutputListStorage, SharedShape, Utf16CodeUnit, Value};

pub(super) async fn extract(
    text: &TextArray<'_>,
    shape: &[usize],
    count: usize,
    repeat_text: bool,
    position_at: impl Fn(usize) -> BuiltinResult<usize>,
    runtime: Option<&RuntimeContext>,
) -> BuiltinResult<Value> {
    let normalized;
    let shape = match shape {
        [] => &[0, 0],
        [length] => {
            normalized = [1, *length];
            &normalized
        }
        _ => shape,
    };
    let mut work = Work::new(NAME, runtime)?;
    let failed = |cause| text_match::allocation(NAME, runtime, cause);
    let physical = OutputListStorage::requested_bytes(count)
        .map_err(|cause| failed(cause.into()))?
        .checked_add(
            SharedShape::requested_bytes_for_rank(shape.len())
                .map_err(|cause| failed(cause.into()))?,
        )
        .ok_or_else(|| failed(HostAllocationError::Overflow))?;
    let retained = HostAllocationPlan::retained_exact_output_bytes(
        u64::try_from(physical).map_err(|_| failed(HostAllocationError::Overflow))?,
        usize::from(count != 0) + 1,
    )
    .map_err(failed)?;
    let plan = HostAllocationPlan::new(0, retained).map_err(failed)?;
    let receipt = work.admit(plan)?;
    let mut exact = match (receipt.as_ref(), runtime) {
        (Some(receipt), Some(runtime)) => Some((
            receipt
                .with_output_allocation(runtime, |permit| {
                    SharedShape::new_admitted_from_slice(shape, permit)
                })
                .map_err(failed)?,
            receipt
                .with_output_allocation(runtime, |permit| {
                    OutputListStorage::try_begin(count, permit)
                })
                .map_err(failed)?,
            runtime,
        )),
        _ => None,
    };
    let mut ordinary = if exact.is_none() {
        reserved(count)?
    } else {
        Vec::new()
    };
    let repeated = if repeat_text && count != 0 {
        text.at_selected(0, &work)?
    } else {
        None
    };
    // Cells and character arrays share the same row-major page layout.
    // Read MATLAB-visible inputs in the order of the final physical slots.
    for physical in 0..count {
        let index = CharArray::column_major_position(shape[0], shape[1], physical)
            .ok_or_else(|| invalid("invalid output cell page geometry"))?;
        let position = position_at(index)?;
        let selected = if let Some(repeated) = repeated.as_ref() {
            select_character(repeated.as_str(), position, &mut work).await?
        } else {
            let element = text
                .at_selected(index, &work)?
                .ok_or_else(|| invalid("cell results must contain character vectors"))?;
            select_character(element.as_str(), position, &mut work).await?
        };
        if let Some((_, data, runtime)) = &mut exact {
            let captured = work
                .captured_host_allocation()?
                .ok_or_else(|| failed(HostAllocationError::MissingManagedOwner))?;
            let mut buffer = [0; 2];
            let units = selected.encode_utf16(&mut buffer);
            let value = character_output::build_captured(
                runtime,
                captured,
                2,
                units.len(),
                0,
                |axis| Ok([1, units.len()][axis]),
                |data, _, _| {
                    for (slot, &unit) in data.iter_mut().zip(units.iter()) {
                        *slot = Utf16CodeUnit::from_raw(unit);
                    }
                    Ok(())
                },
                CharacterBuildErrors {
                    admission: allocation,
                    invalid: |detail| invalid(&detail),
                },
            )?;
            data.try_push(Value::CharArray(value))
                .map_err(|_| invalid("cell output exceeded its admitted size"))?;
        } else {
            let mut buffer = [0; 4];
            ordinary.push(Value::CharArray(CharArray::new_row(
                selected.encode_utf8(&mut buffer),
            )));
        }
    }
    let result = if let Some((shape, data, _)) = exact {
        let data = data
            .try_finish()
            .map_err(|_| invalid("cell output did not fill its admitted size"))?;
        CellArray::from_admitted(data, shape)
    } else {
        CellArray::new_with_shape(ordinary, shape.to_vec())
    }
    .map_err(|error| invalid(&error))?;
    work.check()?;
    Ok(Value::Cell(result))
}

async fn select_character(
    source: &str,
    position: usize,
    work: &mut Work<'_>,
) -> BuiltinResult<char> {
    let mut chars = source.chars();
    let mut remaining = position - 1;
    const CHUNK: usize = 256;
    while remaining >= CHUNK {
        work.checkpoint(CHUNK as u64).await?;
        if chars.nth(CHUNK - 1).is_none() {
            return Err(invalid("a position exceeds the text length"));
        }
        remaining -= CHUNK;
    }
    work.checkpoint(remaining as u64 + 1).await?;
    chars
        .nth(remaining)
        .ok_or_else(|| invalid("a position exceeds the text length"))
}
