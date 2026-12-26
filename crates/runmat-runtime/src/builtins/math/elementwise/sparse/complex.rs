//! Element-wise sparse arithmetic with at least one complex operand.
use runmat_value::{ComplexTensor, NumericDType, SparseTensor, Value};

use super::*;

type Complex = (f64, f64);

pub(super) fn sparse_entries(sparse: &SparseTensor) -> BuiltinResult<Vec<Complex>> {
    if sparse.is_complex() {
        return sparse
            .materialize_complex_f64()
            .map_err(|err| map_internal_error("sparse", err));
    }
    Ok(sparse
        .materialize_f64()
        .into_iter()
        .map(|value| (value, 0.0))
        .collect())
}

fn entry_or_zero(scalar: &SparseTensor) -> BuiltinResult<Complex> {
    Ok(sparse_entries(scalar)?
        .first()
        .copied()
        .unwrap_or((0.0, 0.0)))
}

fn dtype_of(sparse: &SparseTensor) -> NumericDType {
    if sparse.as_complex_f32_slice().is_some() {
        return NumericDType::F32;
    }
    sparse_floating_dtype(sparse.numeric_dtype())
}

/// The operation and the storage of its operands: a real operand scales both parts.
#[derive(Clone, Copy)]
struct Kernel {
    op: SparseBinaryOp,
    lhs_real: bool,
    rhs_real: bool,
}

impl Kernel {
    fn apply(self, a: Complex, b: Complex) -> Complex {
        match self.op {
            SparseBinaryOp::Add => (a.0 + b.0, a.1 + b.1),
            SparseBinaryOp::Sub => (a.0 - b.0, a.1 - b.1),
            SparseBinaryOp::Mul if self.rhs_real => (a.0 * b.0, a.1 * b.0),
            SparseBinaryOp::Mul if self.lhs_real => (a.0 * b.0, a.0 * b.1),
            SparseBinaryOp::Mul => (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0),
        }
    }
}

fn is_zero(value: Complex) -> bool {
    value.0 == 0.0 && value.1 == 0.0
}

fn is_finite(value: Complex) -> bool {
    value.0.is_finite() && value.1.is_finite()
}

/// Build a sparse result; all-zero imaginary parts give real storage.
pub(super) fn sparse_from_complex(
    rows: usize,
    cols: usize,
    col_ptrs: Vec<usize>,
    row_indices: Vec<usize>,
    values: Vec<Complex>,
    dtype: NumericDType,
    builtin: &'static str,
) -> BuiltinResult<Value> {
    if values.iter().all(|value| value.1 == 0.0) {
        let values = values.into_iter().map(|value| value.0).collect();
        return sparse_from_f64_values(rows, cols, col_ptrs, row_indices, values, dtype, builtin);
    }
    if dtype == NumericDType::F32 {
        let values = values
            .into_iter()
            .map(|value| (value.0 as f32, value.1 as f32))
            .collect();
        SparseTensor::new_complex_f32(rows, cols, col_ptrs, row_indices, values)
    } else {
        SparseTensor::new_complex(rows, cols, col_ptrs, row_indices, values)
    }
    .map(Value::SparseTensor)
    .map_err(|err| map_internal_error(builtin, err))
}

fn full_from_complex(
    values: Vec<Complex>,
    shape: Vec<usize>,
    dtype: NumericDType,
    builtin: &'static str,
) -> BuiltinResult<Value> {
    if values.iter().all(|value| value.1 == 0.0) {
        let values = values.into_iter().map(|value| value.0).collect();
        return dense_from_f64_values(values, shape, dtype, builtin);
    }
    ComplexTensor::from_f64_values_with_dtype(values, shape, dtype)
        .map(complex_tensor_into_value)
        .map_err(|err| map_internal_error(builtin, err))
}

fn dense_values(sparse: &SparseTensor) -> BuiltinResult<Vec<Complex>> {
    let entries = sparse_entries(sparse)?;
    let mut out = vec![(0.0, 0.0); sparse.rows * sparse.cols];
    for col in 0..sparse.cols {
        for index in sparse.col_ptrs[col]..sparse.col_ptrs[col + 1] {
            out[col * sparse.rows + sparse.row_indices[index]] = entries[index];
        }
    }
    Ok(out)
}

/// Keep the sparse pattern and map each stored entry with its linear index.
fn map_entries(
    sparse: &SparseTensor,
    dtype: NumericDType,
    builtin: &'static str,
    map: impl Fn(Complex, usize) -> Complex,
) -> BuiltinResult<Value> {
    let entries = sparse_entries(sparse)?;
    let mut col_ptrs = Vec::with_capacity(sparse.cols.saturating_add(1));
    let mut row_indices = Vec::with_capacity(entries.len());
    let mut values = Vec::with_capacity(entries.len());
    col_ptrs.push(0);
    for col in 0..sparse.cols {
        for index in sparse.col_ptrs[col]..sparse.col_ptrs[col + 1] {
            let row = sparse.row_indices[index];
            let value = map(entries[index], col * sparse.rows + row);
            if !is_zero(value) {
                row_indices.push(row);
                values.push(value);
            }
        }
        col_ptrs.push(values.len());
    }
    sparse_from_complex(
        sparse.rows,
        sparse.cols,
        col_ptrs,
        row_indices,
        values,
        dtype,
        builtin,
    )
}

fn sparse_from_dense(
    values: &[Complex],
    shape: &[usize],
    dtype: NumericDType,
    builtin: &'static str,
) -> BuiltinResult<Value> {
    let (rows, cols) = (shape[0], shape[1]);
    let mut col_ptrs = vec![0];
    let (mut row_indices, mut kept) = (Vec::new(), Vec::new());
    for col in 0..cols {
        for row in 0..rows {
            let value = values[col * rows + row];
            if !is_zero(value) {
                row_indices.push(row);
                kept.push(value);
            }
        }
        col_ptrs.push(kept.len());
    }
    sparse_from_complex(rows, cols, col_ptrs, row_indices, kept, dtype, builtin)
}

fn broadcast(
    (lhs, lhs_shape): (&[Complex], &[usize]),
    (rhs, rhs_shape): (&[Complex], &[usize]),
    kernel: Kernel,
    builtin: &'static str,
) -> BuiltinResult<(Vec<Complex>, Vec<usize>)> {
    let shape = checked_broadcast_shape(lhs_shape, rhs_shape, builtin, "sparse and complex sizes")?;
    checked_len(&shape, builtin)?;
    let plan = BroadcastPlan::new(lhs_shape, rhs_shape)
        .map_err(|err| shape_error(builtin, err.to_string()))?;
    let mut out = vec![(0.0, 0.0); plan.len()];
    for (index, left, right) in plan.iter() {
        out[index] = kernel.apply(lhs[left], rhs[right]);
    }
    Ok((out, shape))
}

pub(super) fn sparse_sparse_complex(
    lhs: &SparseTensor,
    rhs: &SparseTensor,
    op: SparseBinaryOp,
    builtin: &'static str,
) -> BuiltinResult<Value> {
    let dtype = combined_floating_dtype(dtype_of(lhs), dtype_of(rhs));
    let kernel = Kernel {
        op,
        lhs_real: !lhs.is_complex(),
        rhs_real: !rhs.is_complex(),
    };
    if (lhs.rows, lhs.cols) != (rhs.rows, rhs.cols) {
        if matches!(op, SparseBinaryOp::Mul) {
            if is_sparse_scalar(rhs) {
                let scalar = entry_or_zero(rhs)?;
                if is_finite(scalar) {
                    return map_entries(lhs, dtype, builtin, |value, _| {
                        kernel.apply(value, scalar)
                    });
                }
            } else if is_sparse_scalar(lhs) {
                let scalar = entry_or_zero(lhs)?;
                if is_finite(scalar) {
                    return map_entries(rhs, dtype, builtin, |value, _| {
                        kernel.apply(scalar, value)
                    });
                }
            }
        }
        if matches!(op, SparseBinaryOp::Add | SparseBinaryOp::Sub) {
            if is_sparse_scalar(rhs) && is_zero(entry_or_zero(rhs)?) {
                return map_entries(lhs, dtype, builtin, |value, _| value);
            }
            if is_sparse_scalar(lhs) && is_zero(entry_or_zero(lhs)?) {
                return map_entries(rhs, dtype, builtin, |value, _| {
                    kernel.apply((0.0, 0.0), value)
                });
            }
        }
        checked_len(&sparse_shape(lhs), builtin)?;
        checked_len(&sparse_shape(rhs), builtin)?;
        let (values, shape) = broadcast(
            (&dense_values(lhs)?, &sparse_shape(lhs)),
            (&dense_values(rhs)?, &sparse_shape(rhs)),
            kernel,
            builtin,
        )?;
        return sparse_from_dense(&values, &shape, dtype, builtin);
    }
    let (left, right) = (sparse_entries(lhs)?, sparse_entries(rhs)?);
    let mut col_ptrs = Vec::with_capacity(lhs.cols.saturating_add(1));
    let (mut row_indices, mut values) = (Vec::new(), Vec::new());
    col_ptrs.push(0);
    for col in 0..lhs.cols {
        let (mut l, l_end) = (lhs.col_ptrs[col], lhs.col_ptrs[col + 1]);
        let (mut r, r_end) = (rhs.col_ptrs[col], rhs.col_ptrs[col + 1]);
        while l < l_end || r < r_end {
            let l_row = if l < l_end {
                lhs.row_indices[l]
            } else {
                usize::MAX
            };
            let r_row = if r < r_end {
                rhs.row_indices[r]
            } else {
                usize::MAX
            };
            let row = l_row.min(r_row);
            let (mut a, mut b) = ((0.0, 0.0), (0.0, 0.0));
            if l_row == row {
                a = left[l];
                l += 1;
            }
            if r_row == row {
                b = right[r];
                r += 1;
            }
            let value = kernel.apply(a, b);
            if !is_zero(value) {
                row_indices.push(row);
                values.push(value);
            }
        }
        col_ptrs.push(values.len());
    }
    sparse_from_complex(
        lhs.rows,
        lhs.cols,
        col_ptrs,
        row_indices,
        values,
        dtype,
        builtin,
    )
}

/// Combine a sparse matrix with a full array; products stay sparse, as in MATLAB.
pub(super) fn sparse_full_complex(
    sparse: &SparseTensor,
    full: &ComplexTensor,
    full_is_real: bool,
    op: SparseBinaryOp,
    sparse_is_lhs: bool,
    builtin: &'static str,
) -> BuiltinResult<Value> {
    let dtype = combined_floating_dtype(dtype_of(sparse), floating_dtype(full.numeric_dtype()));
    let shape = sparse_shape(sparse);
    let values = full.materialize_f64();
    let kernel = if sparse_is_lhs {
        Kernel {
            op,
            lhs_real: !sparse.is_complex(),
            rhs_real: full_is_real,
        }
    } else {
        Kernel {
            op,
            lhs_real: full_is_real,
            rhs_real: !sparse.is_complex(),
        }
    };
    let ordered = |stored: Complex, other: Complex| {
        if sparse_is_lhs {
            kernel.apply(stored, other)
        } else {
            kernel.apply(other, stored)
        }
    };
    let scalar = (full.len() == 1).then(|| values[0]);
    let keeps_pattern = match op {
        SparseBinaryOp::Mul => values.iter().all(|value| is_finite(*value)),
        SparseBinaryOp::Add | SparseBinaryOp::Sub => scalar.is_some_and(is_zero),
    };
    if keeps_pattern {
        if let Some(scalar) = scalar {
            return map_entries(sparse, dtype, builtin, |value, _| ordered(value, scalar));
        }
        if full.shape() == shape {
            return map_entries(sparse, dtype, builtin, |value, index| {
                ordered(value, values[index])
            });
        }
    }
    checked_len(&shape, builtin)?;
    let stored = dense_values(sparse)?;
    let sparse_side = (stored.as_slice(), shape.as_slice());
    let full_side = (values.as_ref(), full.shape());
    let (out, out_shape) = if sparse_is_lhs {
        broadcast(sparse_side, full_side, kernel, builtin)?
    } else {
        broadcast(full_side, sparse_side, kernel, builtin)?
    };
    if matches!(op, SparseBinaryOp::Mul) && out_shape.len() == 2 {
        return sparse_from_dense(&out, &out_shape, dtype, builtin);
    }
    full_from_complex(out, out_shape, dtype, builtin)
}
