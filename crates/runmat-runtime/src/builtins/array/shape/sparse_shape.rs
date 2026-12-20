use runmat_value::{SparseTensor, Value};

/// Rotate columns and split each sorted row list at the wrap point.
/// The triangular masks use the same traversal with zero shifts.
pub(super) fn transform(
    s: SparseTensor,
    shift: [isize; 2],
    keep: impl Fn(usize, usize) -> bool,
) -> Result<Value, String> {
    if s.rows == 0 || s.cols == 0 {
        return Ok(Value::SparseTensor(s));
    }
    let dr = (shift[0] as i128).rem_euclid(s.rows as i128) as usize;
    let dc = (shift[1] as i128).rem_euclid(s.cols as i128) as usize;
    let mut ptr = Vec::with_capacity(s.cols + 1);
    let mut idx = Vec::with_capacity(s.nnz());
    let mut order = Vec::with_capacity(s.nnz());
    ptr.push(0);
    let wrap = s.rows - dr;
    for col in 0..s.cols {
        let src = if col >= dc {
            col - dc
        } else {
            s.cols - (dc - col)
        };
        let start = s.col_ptrs[src];
        let end = s.col_ptrs[src + 1];
        let split = start + s.row_indices[start..end].partition_point(|&r| r < wrap);
        for k in (split..end).chain(start..split) {
            let r = s.row_indices[k];
            let row = if r >= wrap { r - wrap } else { r + dr };
            if keep(row, col) {
                idx.push(row);
                order.push(k);
            }
        }
        ptr.push(idx.len());
    }
    let (m, n) = (s.rows, s.cols);
    let out = if s.is_logical() {
        SparseTensor::new_logical(m, n, ptr, idx)
    } else if let Some(a) = s.integer_storage() {
        let values = a.reorder(|v| Ok(order.iter().map(|&k| v[k].clone()).collect()))?;
        SparseTensor::new_integer(m, n, ptr, idx, values)
    } else if s.is_complex() {
        let v = s.materialize_complex_f64()?;
        s.new_complex_like(m, n, ptr, idx, order.iter().map(|&k| v[k]).collect())
    } else if let Some(v) = s.as_f32_slice() {
        SparseTensor::new_f32(m, n, ptr, idx, order.iter().map(|&k| v[k]).collect())
    } else {
        let v = s.as_f64_slice().ok_or("unknown sparse storage")?;
        SparseTensor::new(m, n, ptr, idx, order.iter().map(|&k| v[k]).collect())
    };
    out.map(Value::SparseTensor)
}
