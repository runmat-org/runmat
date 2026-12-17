//! Orchestration for cell-block concatenation.

use runmat_value::{Tensor, Value};

use super::error::{cell2mat_error_with_message, invalid_input, CELL2MAT_ERROR_INTERNAL};
use crate::BuiltinResult;

pub(super) async fn execute(value: Value) -> BuiltinResult<Value> {
    let Value::Cell(cells) = value else {
        return Err(invalid_input("expected a cell array input"));
    };
    if cells.data().is_empty() {
        return empty_double();
    }
    if cells
        .data()
        .iter()
        .all(|v| matches!(v, Value::Struct(_) | Value::StructArray(_)))
    {
        return concatenate_structures(&cells);
    }
    let (kind, entries) = super::input::gather(&cells).await?;
    let plan = super::plan::build(&cells.shape, &entries, kind)?;
    super::concatenate::assemble(kind, &entries, &plan)
}

fn empty_double() -> BuiltinResult<Value> {
    Tensor::new(Vec::new(), vec![0, 0])
        .map(Value::Tensor)
        .map_err(|error| {
            cell2mat_error_with_message(format!("cell2mat: {error}"), &CELL2MAT_ERROR_INTERNAL)
        })
}

// Each column-major run along the first remaining axis forms one
// block for the next axis. Preserve field checks and empty shapes.
fn concatenate_structures(cells: &runmat_value::CellArray) -> BuiltinResult<Value> {
    use super::error::CELL2MAT_ERROR_INVALID_CONTENTS;
    use crate::aggregate::structure::operations;
    let mut blocks = if cells.rows <= 1 || cells.cols <= 1 {
        std::borrow::Cow::Borrowed(cells.data())
    } else {
        std::borrow::Cow::Owned(cells.iter_column_major().cloned().collect::<Vec<_>>())
    };
    for (dimension, &extent) in cells.shape.iter().enumerate() {
        if extent <= 1 {
            continue;
        }
        let joined = blocks
            .chunks_exact(extent)
            .map(|group| {
                operations::concatenate(dimension, group).map_err(|error| {
                    operations::remap(error, |message| {
                        cell2mat_error_with_message(
                            format!("cell2mat: {message}"),
                            &CELL2MAT_ERROR_INVALID_CONTENTS,
                        )
                    })
                })
            })
            .collect::<BuiltinResult<Vec<_>>>()?;
        blocks = std::borrow::Cow::Owned(joined);
    }
    Ok(blocks[0].clone())
}
