//! Evaluate retained row partitions under the original gather invocation.
use super::*;
use crate::indexing::{plan::build_row_span_plan, value::read_with_plan_in_context};
use std::num::NonZeroUsize;

pub(crate) async fn extract_retained_rows(
    runtime: &RuntimeContext,
    subject: &Value,
    selector: &Value,
    partition_rows: Option<NonZeroUsize>,
) -> BuiltinResult<Value> {
    let text = TextArray::new(NAME, subject)?;
    let rows = text.shape.first().copied().unwrap_or(1);
    let partition_rows = partition_rows.map_or(rows, NonZeroUsize::get);
    if rows <= partition_rows || text.len == 0 {
        return extract_materialized(Some(runtime), subject, selector).await;
    }
    if !text.len.is_multiple_of(rows) {
        return Err(invalid(
            "retained text storage does not match its row shape",
        ));
    }
    let lanes = text.len / rows;
    let cell_output = matches!(subject, Value::Cell(_));
    let (numeric, slice_selector) = match selector {
        Value::Num(_) | Value::Int(_) => (true, false),
        Value::Tensor(positions) => {
            let slice = positions.len() != 1;
            if slice && positions.shape() != text.shape {
                return Err(invalid(
                    "positions must be scalar or match the text array size",
                ));
            }
            (true, slice)
        }
        _ => (false, false),
    };
    let mut work = Work::new(NAME, Some(runtime))?;
    let mut layout = None;
    let mut strings = Vec::new();
    let mut cells = Vec::new();
    for start in (0..rows).step_by(partition_rows) {
        work.check()?;
        let end = start.saturating_add(partition_rows).min(rows);
        let chunk_rows = end - start;
        let plan = build_row_span_plan(Some(runtime), text.shape, start..end)?;
        let chunk = read_with_plan_in_context(Some(runtime), subject.clone(), &plan)?;
        let chunk_selector = if slice_selector {
            Some(read_with_plan_in_context(
                Some(runtime),
                selector.clone(),
                &plan,
            )?)
        } else {
            None
        };
        let result = extract_materialized(
            Some(runtime),
            &chunk,
            chunk_selector.as_ref().unwrap_or(selector),
        )
        .await?;
        work.check()?;
        let output = match &result {
            Value::String(value) if !cell_output => {
                ChunkOutput::String(std::slice::from_ref(value))
            }
            Value::StringArray(array) if !cell_output => ChunkOutput::String(array.data()),
            Value::Cell(array) if cell_output => ChunkOutput::Cell(array),
            _ => {
                return Err(invalid(
                    "retained extraction produced an unexpected result class",
                ))
            }
        };
        let elements = chunk_rows * lanes;
        let count = output.len();
        let chunk_width = count / elements;
        if !count.is_multiple_of(elements) || (numeric && chunk_width != 1) {
            return Err(invalid(
                "retained extraction produced unexpected result dimensions",
            ));
        }
        match &layout {
            Some((width, _)) if *width != chunk_width => {
                return Err(invalid(
                    "pattern extraction requires the same number of matches in each element",
                ));
            }
            Some(_) => {}
            None => {
                let shape = if numeric {
                    text.shape.to_vec()
                } else {
                    literal::ResultShape::new(&text, chunk_width, cell_output).to_vec()
                };
                // Match the ordinary Cell constructor's minimum rank before
                // mapping logical indices into final row-major page storage.
                let shape = match (cell_output, shape.as_slice()) {
                    (true, [length]) => vec![1, *length],
                    _ => shape,
                };
                let size = text
                    .len
                    .checked_mul(chunk_width)
                    .ok_or_else(|| invalid("match array size exceeds platform limits"))?;
                if cell_output {
                    cells = result_slots(&mut work, size, Value::Bool(false)).await?;
                } else {
                    strings = result_slots(&mut work, size, StringElement::missing()).await?;
                }
                layout = Some((chunk_width, shape));
            }
        }
        // Ordinary extraction lays out each match lane contiguously in
        // subject order. Reassemble each lane over the original rows; a
        // singleton chunk's special result orientation cannot change that.
        let (_, shape) = layout.as_ref().expect("the first row chunk sets the layout");
        let logical = |index| (index / chunk_rows) * rows + start + index % chunk_rows;
        match output {
            ChunkOutput::String(values) => {
                write_chunk(
                    &mut work,
                    &mut strings,
                    values.iter(),
                    count,
                    |index| Some(logical(index)),
                )
                .await?;
            }
            ChunkOutput::Cell(values) => {
                write_chunk(
                    &mut work,
                    &mut cells,
                    values.iter_column_major(),
                    count,
                    |index| CharArray::row_major_position(shape[0], shape[1], logical(index)),
                )
                .await?;
            }
        }
    }
    let (_, shape) = layout.expect("nonempty retained input has at least one row chunk");
    work.check()?;
    if cell_output {
        CellArray::new_with_shape(cells, shape)
            .map(Value::Cell)
            .map_err(|cause| invalid(&cause))
    } else {
        finish(strings, shape, false)
    }
}

enum ChunkOutput<'a> {
    String(&'a [StringElement]),
    Cell(&'a CellArray),
}

impl ChunkOutput<'_> {
    fn len(&self) -> usize {
        match self {
            Self::String(values) => values.len(),
            Self::Cell(values) => values.data().len(),
        }
    }
}

async fn result_slots<T: Clone>(
    work: &mut Work<'_>,
    size: usize,
    placeholder: T,
) -> BuiltinResult<Vec<T>> {
    let mut slots = reserved(size)?;
    let mut remaining = size;
    while remaining != 0 {
        let block = remaining.min(256);
        work.checkpoint(block as u64).await?;
        slots.resize(slots.len() + block, placeholder.clone());
        remaining -= block;
    }
    Ok(slots)
}

async fn write_chunk<'a, T: Clone + 'a>(
    work: &mut Work<'_>,
    destination: &mut [T],
    values: impl Iterator<Item = &'a T>,
    count: usize,
    position: impl Fn(usize) -> Option<usize>,
) -> BuiltinResult<()> {
    for (index, value) in values.enumerate() {
        if index.is_multiple_of(256) {
            work.checkpoint((count - index).min(256) as u64).await?;
        }
        let slot = position(index)
            .and_then(|offset| destination.get_mut(offset))
            .ok_or_else(|| invalid("retained extraction produced invalid output geometry"))?;
        *slot = value.clone();
    }
    Ok(())
}
