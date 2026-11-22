//! Build variable-length matches on the original bounded allocation owner.

use super::literal::ResultShape;
use super::{
    allocation, invalid, match_width, BuiltinResult, Matcher, RuntimeContext, TextArray, Work,
};
use crate::builtins::common::character_output::{self, CharacterBuildErrors};
use crate::context::host_allocation::{CapturedHostAllocation, HostAllocationError};
use runmat_value::{
    CellArray, CharArray, ExactArrayStorage, SharedShape, StringArray, StringElement,
    Utf16CodeUnit, Value,
};

pub(super) async fn extract(
    text: &TextArray<'_>,
    matcher: &mut Matcher<'_>,
    cell_output: bool,
    runtime: &RuntimeContext,
    work: &mut Work<'_>,
) -> BuiltinResult<Value> {
    let captured = work
        .captured_host_allocation()?
        .filter(|owner| owner.is_managed())
        .cloned()
        .ok_or_else(|| allocation(runtime, HostAllocationError::MissingManagedOwner))?;
    let width = match_width(text, matcher, work).await?;
    let size = text
        .len
        .checked_mul(width)
        .ok_or_else(|| invalid("match array size exceeds platform limits"))?;
    let selection = Selection {
        text,
        width,
        size,
        shape: ResultShape::new(text, width, cell_output),
    };
    if cell_output {
        let (shape, data) = build(
            selection,
            matcher,
            work,
            runtime,
            Value::Bool(false),
            |shape, logical| CharArray::row_major_position(shape[0], shape[1], logical),
            |matched| character(runtime, &captured, matched).map(Value::CharArray),
        )
        .await?;
        return CellArray::from_admitted(data, shape)
            .map(Value::Cell)
            .map_err(|detail| invalid(&detail));
    }
    let string = |matched: &str| {
        crate::call::argument_text::copy_parts_captured(&[matched], runtime, &captured)
            .map(StringElement::Text)
    };
    if text.len == 1 && width == 1 {
        let mut output = None;
        fill(text, matcher, work, width, |_, matched| {
            output = Some(string(matched)?);
            Ok(())
        })
        .await?;
        return output
            .map(Value::String)
            .ok_or_else(|| invalid("expected one match"));
    }
    let (shape, data) = build(
        selection,
        matcher,
        work,
        runtime,
        StringElement::Missing,
        |_, logical| Some(logical),
        string,
    )
    .await?;
    StringArray::from_admitted(data, shape)
        .map(Value::StringArray)
        .map_err(|detail| invalid(&detail))
}

struct Selection<'a, 'value> {
    text: &'a TextArray<'value>,
    shape: ResultShape<'value>,
    width: usize,
    size: usize,
}

// Write each match directly to a slot in the precharged final array. The
// visitor checks the width on its second pass before the output can escape.
async fn build<T: Clone>(
    selection: Selection<'_, '_>,
    matcher: &mut Matcher<'_>,
    work: &mut Work<'_>,
    runtime: &RuntimeContext,
    placeholder: T,
    position: impl Fn(&SharedShape, usize) -> Option<usize>,
    convert: impl Fn(&str) -> BuiltinResult<T>,
) -> BuiltinResult<(SharedShape, ExactArrayStorage<T>)> {
    let Selection {
        text,
        shape,
        width,
        size,
    } = selection;
    let failed = |cause| allocation(runtime, cause);
    let receipt = work
        .admit(shape.plan::<T>(size, Some(runtime))?)?
        .ok_or_else(|| failed(HostAllocationError::MissingManagedOwner))?;
    let shape = shape.admitted(runtime, &receipt)?;
    let mut data = receipt
        .with_output_allocation(runtime, |permit| ExactArrayStorage::try_begin(size, permit))
        .map_err(failed)?;
    for index in 0..size {
        if index.is_multiple_of(256) {
            work.checkpoint(256).await?;
        }
        data.try_push(placeholder.clone())
            .map_err(|_| invalid("match array exceeds admission"))?;
    }
    fill(text, matcher, work, width, |logical, matched| {
        receipt.checkpoint(runtime).map_err(failed)?;
        let physical =
            position(&shape, logical).ok_or_else(|| invalid("invalid match array geometry"))?;
        let slot = data
            .initialized_mut()
            .get_mut(physical)
            .ok_or_else(|| invalid("match array exceeds admission"))?;
        *slot = convert(matched)?;
        Ok(())
    })
    .await?;
    let data = data
        .try_finish()
        .map_err(|_| invalid("match array did not fill admission"))?;
    receipt.checkpoint(runtime).map_err(failed)?;
    Ok((shape, data))
}

async fn fill(
    text: &TextArray<'_>,
    matcher: &mut Matcher<'_>,
    work: &mut Work<'_>,
    width: usize,
    mut put: impl FnMut(usize, &str) -> BuiltinResult<()>,
) -> BuiltinResult<()> {
    for index in 0..text.len {
        let subject = text
            .at_selected(index, work)?
            .ok_or_else(|| invalid("pattern extraction from missing text is not supported"))?;
        let source = subject.as_str();
        let mut ordinal = 0usize;
        matcher
            .visit(source, work, |span| {
                if ordinal >= width {
                    return Err(invalid("match count changed during assembly"));
                }
                let logical = ordinal
                    .checked_mul(text.len)
                    .and_then(|offset| offset.checked_add(index))
                    .ok_or_else(|| invalid("match array index exceeds platform limits"))?;
                put(logical, &source[span])?;
                ordinal += 1;
                Ok(())
            })
            .await?;
        if ordinal != width {
            return Err(invalid("match count changed during assembly"));
        }
        work.checkpoint(1).await?;
    }
    Ok(())
}

fn character(
    runtime: &RuntimeContext,
    captured: &CapturedHostAllocation,
    text: &str,
) -> BuiltinResult<CharArray> {
    let failed = |cause| allocation(runtime, cause);
    let mut count = 0usize;
    for (index, unit) in text.chars().enumerate() {
        if index.is_multiple_of(256) {
            captured.check(runtime).map_err(failed)?;
        }
        count = count
            .checked_add(unit.len_utf16())
            .ok_or_else(|| invalid("match is too long"))?;
    }
    character_output::build_captured(
        runtime,
        captured,
        2,
        count,
        0,
        |axis| Ok([1, count][axis]),
        |data, _, receipt| {
            for (index, (slot, unit)) in data.iter_mut().zip(text.encode_utf16()).enumerate() {
                if index.is_multiple_of(256) {
                    receipt.checkpoint(runtime).map_err(failed)?;
                }
                *slot = Utf16CodeUnit::from_raw(unit);
            }
            Ok(())
        },
        CharacterBuildErrors {
            admission: allocation,
            invalid: |detail| invalid(&detail),
        },
    )
}
