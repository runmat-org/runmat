use super::*;
use runmat_value::{NumericDType, SparseTensor};
use std::collections::BTreeMap;

pub(super) fn evaluate(
    matrix: SparseTensor,
    args: &SortArgs,
    permutation: bool,
) -> crate::BuiltinResult<(Value, Option<Value>)> {
    let (m, n) = (matrix.rows, matrix.cols);
    let shape = vec![m, n];
    let dim = args.dimension.unwrap_or_else(|| default_dimension(&shape));
    if dim == 0 {
        return Err(sort_invalid_argument("sort: dimension must be >= 1"));
    }
    if matrix.integer_storage().is_some() {
        return Err(sort_invalid_argument(
            "sort: sparse integer storage is unsupported",
        ));
    }
    let vertical = dim == 1;
    let length = if vertical { m } else { n };
    let mut indices = Vec::new();
    if permutation {
        let count = m
            .checked_mul(n)
            .ok_or_else(|| sort_internal("sort: index size overflow"))?;
        indices
            .try_reserve_exact(count)
            .map_err(|e| sort_internal(e.to_string()))?;
        // Empty lines retain the identity permutation.
        if count != 0 {
            indices.extend((0..count).map(|k| {
                (match dim {
                    1 => k % m,
                    2 => k / m,
                    _ => 0,
                } + 1) as f64
            }));
        }
    }
    let indices_value = |indices: Vec<f64>| -> crate::BuiltinResult<Option<Value>> {
        if permutation {
            Tensor::new(indices, shape)
                .map(tensor::tensor_into_value)
                .map(Some)
                .map_err(sort_internal)
        } else {
            Ok(None)
        }
    };
    if dim > 2 {
        return Ok((Value::SparseTensor(matrix), indices_value(indices)?));
    }
    type SparseEntry = (usize, (f64, f64));
    let mut lines: BTreeMap<usize, Vec<SparseEntry>> = BTreeMap::new();
    for col in 0..n {
        for k in matrix.col_ptrs[col]..matrix.col_ptrs[col + 1] {
            let row = matrix.row_indices[k];
            let z = if let Some(z) = matrix.complex_value_at(k) {
                (z.0, z.1)
            } else {
                (
                    matrix
                        .numeric_value_at(k)
                        .ok_or_else(|| sort_internal("sort: invalid sparse entry"))?
                        .materialize_f64(),
                    0.,
                )
            };
            if z == (0., 0.) {
                continue;
            }
            let (key, pos) = if vertical { (col, row) } else { (row, col) };
            lines.entry(key).or_default().push((pos, z));
        }
    }
    let compare = |a: (f64, f64), b: (f64, f64)| {
        if matrix.is_complex() {
            compare_complex_values(a, b, args)
        } else {
            compare_real_values(a.0, b.0, args)
        }
    };
    let mut entries = Vec::with_capacity(matrix.nnz());
    for (key, mut line) in lines {
        let offset = |pos| {
            if vertical {
                key * m + pos
            } else {
                pos * m + key
            }
        };
        // Insert one gap for the implicit zeros. For a requested index
        // output, list their source positions in the original order.
        let first_zero = line
            .iter()
            .filter(|(_, v)| compare(*v, (0., 0.)) == Ordering::Less)
            .count();
        let zeros = length - line.len();
        if permutation {
            let mut occupied = line.iter().map(|v| v.0).peekable();
            let mut dest = first_zero;
            for src in 0..length {
                if occupied.peek() == Some(&src) {
                    occupied.next();
                } else {
                    indices[offset(dest)] = (src + 1) as f64;
                    dest += 1;
                }
            }
        }
        line.sort_by(|a, b| compare(a.1, b.1));
        for (i, (src, z)) in line.into_iter().enumerate() {
            let dest = if i < first_zero { i } else { i + zeros };
            if permutation {
                indices[offset(dest)] = (src + 1) as f64;
            }
            let (col, row) = if vertical { (key, dest) } else { (dest, key) };
            entries.push((col, row, z));
        }
    }
    if !vertical {
        entries.sort_unstable_by_key(|e| (e.0, e.1));
    }
    let mut ptrs = vec![0; n + 1];
    let mut rows = Vec::with_capacity(entries.len());
    let mut data = Vec::with_capacity(entries.len());
    for (col, row, z) in entries {
        ptrs[col + 1] += 1;
        rows.push(row);
        data.push(z);
    }
    for col in 0..n {
        ptrs[col + 1] += ptrs[col];
    }
    let sorted = if matrix.is_logical() {
        SparseTensor::new_logical(m, n, ptrs, rows).map(Value::SparseTensor)
    } else {
        crate::builtins::common::elementwise::sparse::assemble(
            m,
            n,
            ptrs,
            rows,
            data,
            matrix.is_complex(),
            matrix.numeric_dtype() == Some(NumericDType::F32),
        )
    }
    .map_err(sort_internal)?;
    Ok((sorted, indices_value(indices)?))
}
