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

/// Transform stored entries for functions with f(0) = 0. Drop zeros
/// after rounding to the output precision, including underflow to zero.
pub(crate) fn map_stored(
    matrix: &SparseTensor,
    op: impl Fn(f64, f64, bool, bool) -> (f64, f64),
) -> Result<Value, String> {
    let single = matrix.numeric_dtype() == Some(runmat_value::NumericDType::F32);
    let mut complex = matrix.is_complex();
    let mut ptrs = vec![0];
    let mut indices = Vec::new();
    let mut data = Vec::new();
    for col in 0..matrix.cols {
        for i in matrix.col_ptrs[col]..matrix.col_ptrs[col + 1] {
            let (r, j) = if let Some(z) = matrix.complex_value_at(i) {
                (z.0, z.1)
            } else {
                (
                    matrix
                        .numeric_value_at(i)
                        .ok_or("invalid sparse numeric storage")?
                        .materialize_f64(),
                    0.,
                )
            };
            let (r, j) = op(r, j, matrix.is_complex(), single);
            let (r, j) = if single {
                (f64::from(r as f32), f64::from(j as f32))
            } else {
                (r, j)
            };
            complex |= j != 0.;
            if r != 0. || j != 0. {
                indices.push(matrix.row_indices[i]);
                data.push((r, j));
            }
        }
        ptrs.push(indices.len());
    }
    assemble(
        matrix.rows,
        matrix.cols,
        ptrs,
        indices,
        data,
        complex,
        single,
    )
}
pub(crate) fn assemble(
    m: usize,
    n: usize,
    ptrs: Vec<usize>,
    indices: Vec<usize>,
    data: Vec<(f64, f64)>,
    complex: bool,
    single: bool,
) -> Result<Value, String> {
    match (complex, single) {
        (true, true) => SparseTensor::new_complex_f32(
            m,
            n,
            ptrs,
            indices,
            data.into_iter()
                .map(|(r, j)| (r as f32, j as f32))
                .collect(),
        ),
        (true, false) => SparseTensor::new_complex(m, n, ptrs, indices, data),
        (false, true) => SparseTensor::new_f32(
            m,
            n,
            ptrs,
            indices,
            data.into_iter().map(|z| z.0 as f32).collect(),
        ),
        (false, false) => {
            SparseTensor::new(m, n, ptrs, indices, data.into_iter().map(|z| z.0).collect())
        }
    }
    .map(Value::SparseTensor)
}
