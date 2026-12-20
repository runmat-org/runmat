use super::*;
use runmat_value::{NumericDType, SparseTensor};
use std::collections::BTreeMap;

// Implicit zeros are valid neighbors. Only materialize a line when it
// contains a missing entry and the method needs its neighboring values.
pub(in crate::builtins::missing::domain) fn fill(
    matrix: SparseTensor,
    options: &FillOptions,
    need_mask: bool,
) -> BuiltinResult<(Value, Option<LogicalArray>)> {
    let (rows, cols) = (matrix.rows, matrix.cols);
    let mut mask = if need_mask {
        let n = rows
            .checked_mul(cols)
            .ok_or_else(|| internal_error("fillmissing: mask size overflow"))?;
        let mut flags = Vec::new();
        flags
            .try_reserve_exact(n)
            .map_err(|e| internal_error(e.to_string()))?;
        flags.resize(n, 0u8);
        Some(flags)
    } else {
        None
    };
    if matrix.is_logical() || matrix.integer_storage().is_some() {
        return Ok((
            Value::SparseTensor(matrix),
            mask.map(|m| LogicalArray::new(m, vec![rows, cols]))
                .transpose()
                .map_err(internal_error)?,
        ));
    }
    if matrix.is_complex() {
        return Err(unsupported_type(
            "fillmissing: complex arrays are not supported yet",
        ));
    }
    let axis = options.dim.unwrap_or(if rows == 1 { 2 } else { 1 });
    let (len, line_axis) = match axis {
        1 => (rows, 1),
        2 => (cols, 2),
        _ => (1, 1),
    };
    let constant = match &options.method {
        FillMethod::Constant(value) => Some(numeric_scalar(value, "fillmissing constant")?),
        _ => None,
    };
    let mut data = Vec::with_capacity(matrix.nnz());
    let mut groups: BTreeMap<usize, Vec<(usize, usize)>> = BTreeMap::new();
    for col in 0..cols {
        for k in matrix.col_ptrs[col]..matrix.col_ptrs[col + 1] {
            let row = matrix.row_indices[k];
            let x = matrix
                .numeric_value_at(k)
                .ok_or_else(|| internal_error("invalid sparse value"))?
                .materialize_f64();
            data.push(x);
            if let Some(c) = constant {
                if x.is_nan() {
                    data[k] = c;
                }
            } else if axis <= 2 {
                let (key, pos) = if axis == 1 { (col, row) } else { (row, col) };
                groups.entry(key).or_default().push((pos, k));
            }
        }
    }
    for entries in groups.values() {
        if !entries.iter().any(|&(_, k)| data[k].is_nan()) {
            continue;
        }
        let mut line = Vec::new();
        line.try_reserve_exact(len)
            .map_err(|e| internal_error(e.to_string()))?;
        line.resize(len, 0.);
        for &(p, k) in entries {
            line[p] = data[k];
        }
        let shape = if line_axis == 1 {
            vec![len, 1]
        } else {
            vec![1, len]
        };
        let tensor = Tensor::new(line, shape).map_err(internal_error)?;
        let (Value::Tensor(result), _) = fill_missing_tensor(tensor, options)? else {
            return Err(internal_error("unexpected fill result"));
        };
        let filled = tensor_utils::tensor_into_values_f64(result);
        for &(p, k) in entries {
            data[k] = filled[p];
        }
    }
    let mut ptrs = vec![0];
    let mut indices = Vec::new();
    let mut values = Vec::new();
    let single = matrix.numeric_dtype() == Some(NumericDType::F32);
    for col in 0..cols {
        for k in matrix.col_ptrs[col]..matrix.col_ptrs[col + 1] {
            let row = matrix.row_indices[k];
            let x = if single {
                f64::from(data[k] as f32)
            } else {
                data[k]
            };
            if let Some(flags) = &mut mask {
                flags[col * rows + row] = u8::from(
                    !x.is_nan()
                        && matrix
                            .numeric_value_at(k)
                            .is_some_and(|v| v.materialize_f64().is_nan()),
                );
            }
            if x != 0. {
                indices.push(row);
                values.push((x, 0.));
            }
        }
        ptrs.push(values.len());
    }
    let value = crate::builtins::common::elementwise::sparse::assemble(
        rows, cols, ptrs, indices, values, false, single,
    )
    .map_err(internal_error)?;
    Ok((
        value,
        mask.map(|m| LogicalArray::new(m, vec![rows, cols]))
            .transpose()
            .map_err(internal_error)?,
    ))
}
