//! `sort` of a cell array of character vectors (sort.html): elements sort
//! by UTF-16 code order, case-sensitive, stable for equal texts, along the
//! first non-singleton dimension or the requested one; `I` holds the
//! positions along that dimension.

use super::{
    default_dimension, dimension_length, sort_internal, sort_invalid_argument, stride_before,
    SortArgs, SortDirection, SortEvaluation,
};
use runmat_value::{CellArray, Tensor, Value};

/// The UTF-16 code units of every element when `cell` is a cell array of
/// character vectors (1-by-N rows or `''`).
fn cellstr_keys(cell: &CellArray) -> Option<Vec<Vec<u16>>> {
    cell.iter_column_major()
        .map(|value| match value {
            Value::CharArray(chars) if chars.is_text_row() || chars.data().is_empty() => {
                Some(chars.data().iter().map(|unit| unit.raw()).collect())
            }
            _ => None,
        })
        .collect()
}

pub(super) fn sort_cellstr(
    cell: CellArray,
    args: &SortArgs,
) -> crate::BuiltinResult<SortEvaluation> {
    let keys = cellstr_keys(&cell).ok_or_else(|| {
        sort_invalid_argument("sort: a cell array input must contain only character vectors")
    })?;
    let shape = cell.shape().to_vec();
    let dim = args.dimension.unwrap_or_else(|| default_dimension(&shape));
    let length = dimension_length(&shape, dim);
    let before = stride_before(&shape, dim);
    let total = keys.len();
    let values = cell.to_column_major();
    let mut sorted = vec![Value::Num(0.0); total];
    let mut indices = vec![0.0; total];
    if length > 0 && total > 0 {
        let groups = total / length;
        let mut order: Vec<usize> = Vec::with_capacity(length);
        for group in 0..groups {
            let (inner, outer) = (group % before, group / before);
            let base = inner + outer * before * length;
            order.clear();
            order.extend(0..length);
            order.sort_by(|&a, &b| {
                let (left, right) = (&keys[base + a * before], &keys[base + b * before]);
                match args.direction {
                    SortDirection::Ascend => left.cmp(right),
                    SortDirection::Descend => right.cmp(left),
                }
            });
            for (target, &source) in order.iter().enumerate() {
                let position = base + target * before;
                sorted[position] = values[base + source * before].clone();
                indices[position] = (source + 1) as f64;
            }
        }
    }
    let sorted = CellArray::from_column_major(sorted, shape.clone())
        .map_err(|e| sort_internal(format!("sort: {e}")))?;
    let indices = Tensor::new(indices, shape).map_err(|e| sort_internal(format!("sort: {e}")))?;
    Ok(SortEvaluation {
        sorted: Value::Cell(sorted),
        indices: Value::Tensor(indices),
    })
}
