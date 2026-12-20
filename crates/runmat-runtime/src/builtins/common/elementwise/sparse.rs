//! Coordinate-preserving operations over compressed sparse columns.
use runmat_value::{LogicalArray, SparseTensor, Value};

/// Store only matching coordinates when the predicate rejects zero.
/// Otherwise every implicit zero contributes a true bit to a full mask.
pub(crate) fn predicate(
    matrix: &SparseTensor,
    zero: bool,
    mut matches: impl FnMut(usize) -> Result<bool, String>,
) -> Result<Value, String> {
    let (rows, cols) = (matrix.rows, matrix.cols);
    if zero {
        let len = rows
            .checked_mul(cols)
            .ok_or("logical output size overflow")?;
        let mut bits = Vec::new();
        bits.try_reserve_exact(len).map_err(|e| e.to_string())?;
        bits.resize(len, 1);
        for col in 0..cols {
            for k in matrix.col_ptrs[col]..matrix.col_ptrs[col + 1] {
                bits[col * rows + matrix.row_indices[k]] = u8::from(matches(k)?);
            }
        }
        return LogicalArray::new(bits, vec![rows, cols]).map(Value::LogicalArray);
    }
    let mut ptrs = vec![0];
    let mut indices = Vec::new();
    for col in 0..cols {
        for k in matrix.col_ptrs[col]..matrix.col_ptrs[col + 1] {
            if matches(k)? {
                indices.push(matrix.row_indices[k]);
            }
        }
        ptrs.push(indices.len());
    }
    SparseTensor::new_logical(rows, cols, ptrs, indices).map(Value::SparseTensor)
}
