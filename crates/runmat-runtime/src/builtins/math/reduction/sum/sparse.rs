use super::*;
use runmat_value::SparseTensor;
use std::collections::BTreeMap;

// Accumulate in CSC order. In particular, a tall sparse matrix may have
// more rows than can be represented by a dense scratch vector.
pub(super) fn reduce(
    runtime: Option<&RuntimeContext>,
    matrix: &SparseTensor,
    parsed: &ParsedArguments,
) -> BuiltinResult<Value> {
    crate::context::host_allocation::require_unbounded_workspace(
        runtime,
        "sparse sum",
        "sparse column accumulation requires host workspace",
    )?;
    let dims = resolve_dims(&matrix.shape(), &parsed.selection)?.dims_in_bounds;
    let reduce_rows = dims.contains(&0);
    let reduce_cols = dims.contains(&1);
    let rows = if reduce_rows { 1 } else { matrix.rows };
    let cols = if reduce_cols { 1 } else { matrix.cols };
    let single = matrix.numeric_dtype() == Some(NumericDType::F32)
        && parsed.output != OutputTemplate::Double;
    let native = parsed.output == OutputTemplate::Native;
    if native && matrix.integer_storage().is_some() {
        return Err(sum_invalid_input(
            "native sparse integer summation requires integer storage arithmetic",
        ));
    }
    let complex = matrix.is_complex();
    let values = if complex {
        matrix
            .materialize_complex_f64()
            .map_err(sum_invalid_input)?
    } else {
        matrix
            .materialize_real_f64()
            .map_err(sum_invalid_input)?
            .into_iter()
            .map(|x| (x, 0.0))
            .collect()
    };
    let mut ptrs = vec![0];
    let mut indices = Vec::new();
    let mut totals = Vec::new();
    let mut sums = BTreeMap::<usize, (f64, f64)>::new();
    for col in 0..matrix.cols {
        for i in matrix.col_ptrs[col]..matrix.col_ptrs[col + 1] {
            let (re, im) = values[i];
            if matches!(parsed.nan_mode, ReductionNaN::Omit) && (re.is_nan() || im.is_nan()) {
                continue;
            }
            let row = if reduce_rows {
                0
            } else {
                matrix.row_indices[i]
            };
            let sum = sums.entry(row).or_default();
            sum.0 += re;
            sum.1 += im;
        }
        if !reduce_cols || col + 1 == matrix.cols {
            for (row, (re, im)) in std::mem::take(&mut sums) {
                let nonzero = if single {
                    re as f32 != 0.0 || im as f32 != 0.0
                } else {
                    re != 0.0 || im != 0.0
                };
                if nonzero {
                    indices.push(row);
                    totals.push((re, im));
                }
            }
            ptrs.push(indices.len());
        }
    }
    if matrix.cols == 0 && reduce_cols {
        ptrs.push(0);
    }
    let result = if native && matrix.is_logical() {
        SparseTensor::new_logical(rows, cols, ptrs, indices)
    } else if complex && single {
        SparseTensor::new_complex_f32(
            rows,
            cols,
            ptrs,
            indices,
            totals
                .into_iter()
                .map(|(x, y)| (x as f32, y as f32))
                .collect(),
        )
    } else if complex {
        SparseTensor::new_complex(rows, cols, ptrs, indices, totals)
    } else if single {
        SparseTensor::new_f32(
            rows,
            cols,
            ptrs,
            indices,
            totals.into_iter().map(|(x, _)| x as f32).collect(),
        )
    } else {
        SparseTensor::new(
            rows,
            cols,
            ptrs,
            indices,
            totals.into_iter().map(|(x, _)| x).collect(),
        )
    };
    result.map(Value::SparseTensor).map_err(sum_internal_error)
}
