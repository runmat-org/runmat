use super::*;
use runmat_value::{NumericDType, SparseTensor};

/// Keep both ends of the implicit zero group. The ordinary unique owner
/// then selects the first or last occurrence and determines stable order.
pub(super) fn elements(
    matrix: &SparseTensor,
    opts: &UniqueOptions,
    inverse: bool,
) -> crate::BuiltinResult<UniqueEvaluation> {
    if matrix.integer_storage().is_some() || opts.rows {
        return Err(unique_error_with(
            &UNIQUE_ERROR_UNSUPPORTED_INPUT_TYPE,
            "unique: sparse input requires floating or logical element selection",
        ));
    }
    let total = matrix
        .rows
        .checked_mul(matrix.cols)
        .ok_or_else(|| unique_internal_error("unique: size overflow"))?;
    let mut entries = Vec::with_capacity(matrix.nnz());
    let mut next = 0;
    let mut first = None;
    let mut last = None;
    for col in 0..matrix.cols {
        for k in matrix.col_ptrs[col]..matrix.col_ptrs[col + 1] {
            let pos = col * matrix.rows + matrix.row_indices[k];
            if pos > next {
                first.get_or_insert((entries.len(), next));
                last = Some((entries.len(), pos - 1));
            }
            next = pos + 1;
            let z = if let Some(z) = matrix.complex_value_at(k) {
                (z.0, z.1)
            } else {
                (
                    matrix
                        .numeric_value_at(k)
                        .ok_or_else(|| unique_internal_error("invalid sparse entry"))?
                        .materialize_f64(),
                    0.,
                )
            };
            entries.push((pos, z));
        }
    }
    if next < total {
        first.get_or_insert((entries.len(), next));
        last = Some((entries.len(), total - 1));
    }
    if let (Some((i, p)), Some((j, q))) = (first, last) {
        if p != q {
            entries.insert(j, (q, (0., 0.)));
        }
        entries.insert(i, (p, (0., 0.)));
    }
    let single = matrix.numeric_dtype() == Some(NumericDType::F32);
    let shape = unique_element_values_shape(&[matrix.rows, matrix.cols], entries.len());
    let mut result = match (matrix.is_complex(), single) {
        (true, true) => unique_floating_complex(
            entries
                .iter()
                .map(|&(_, (r, i))| (r as f32, i as f32))
                .collect::<Vec<_>>(),
            shape.into(),
            opts,
        ),
        (true, false) => unique_floating_complex(
            entries.iter().map(|e| e.1).collect::<Vec<_>>(),
            shape.into(),
            opts,
        ),
        (false, true) => unique_floating_elements(
            entries.iter().map(|&(_, (r, _))| r as f32).collect(),
            shape,
            opts,
        ),
        (false, false) => {
            unique_floating_elements(entries.iter().map(|&(_, (r, _))| r).collect(), shape, opts)
        }
    }?;
    if matrix.is_logical() {
        result = result.into_logical_values()?;
    }
    let ia = result
        .ia
        .materialize_f64()
        .into_iter()
        .map(|k| (entries[k as usize - 1].0 + 1) as f64)
        .collect();
    result.ia = Tensor::new(ia, vec![result.ia.len(), 1]).map_err(unique_internal_error)?;
    if inverse {
        if let Some((i, _)) = first {
            let compact = result.ic.materialize_f64();
            let mut ic = Vec::new();
            ic.try_reserve_exact(total)
                .map_err(|e| unique_internal_error(e.to_string()))?;
            ic.resize(total, compact[i]);
            for ((pos, _), k) in entries.into_iter().zip(compact) {
                ic[pos] = k;
            }
            result.ic = Tensor::new(ic, vec![total, 1]).map_err(unique_internal_error)?;
        }
    }
    Ok(result)
}
