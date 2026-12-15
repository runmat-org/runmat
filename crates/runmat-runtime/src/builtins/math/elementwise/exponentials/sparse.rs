use runmat_value::{SparseTensor, Value};

use crate::BuiltinResult;

use super::operation::ExponentialOperation;

pub(super) fn evaluate(
    operation: ExponentialOperation,
    sparse: SparseTensor,
) -> BuiltinResult<Value> {
    if operation.preserves_sparse_zeros() {
        preserve_sparse(operation, sparse)
    } else {
        expand_pattern(operation, sparse)
    }
}

fn preserve_sparse(operation: ExponentialOperation, sparse: SparseTensor) -> BuiltinResult<Value> {
    let rows = sparse.rows;
    let cols = sparse.cols;
    let col_ptrs = sparse.col_ptrs.clone();
    let row_indices = sparse.row_indices.clone();
    let output = if let Some(values) = sparse.as_f64_slice() {
        SparseTensor::new(
            rows,
            cols,
            col_ptrs,
            row_indices,
            values
                .iter()
                .map(|&value| operation.apply_f64(value))
                .collect(),
        )
    } else if let Some(values) = sparse.as_f32_slice() {
        SparseTensor::new_f32(
            rows,
            cols,
            col_ptrs,
            row_indices,
            values
                .iter()
                .map(|&value| operation.apply_f32(value))
                .collect(),
        )
    } else if sparse.is_logical() {
        SparseTensor::new(
            rows,
            cols,
            col_ptrs,
            row_indices,
            vec![operation.apply_f64(1.0); sparse.nnz()],
        )
    } else if let Some(storage) = sparse.integer_storage() {
        super::host::ensure_exact_integer(operation, storage)?;
        SparseTensor::new(
            rows,
            cols,
            col_ptrs,
            row_indices,
            storage
                .to_f64_vec()
                .into_iter()
                .map(|value| operation.apply_f64(value))
                .collect(),
        )
    } else {
        return Err(super::errors::invalid(
            operation,
            "unsupported sparse storage",
        ));
    };
    output
        .map(Value::SparseTensor)
        .map_err(|error| super::errors::internal(operation, error))
}

// exp(0) is one. Publish these entries in CSC order, omitting stored
// values whose exponential underflows to zero.
fn expand_pattern(operation: ExponentialOperation, sparse: SparseTensor) -> BuiltinResult<Value> {
    let (rows, cols) = (sparse.rows, sparse.cols);
    let output = if let Some(values) = sparse.as_f32_slice() {
        expand(
            operation,
            &sparse,
            values,
            |x| operation.apply_f32(x),
            |p, r, v| SparseTensor::new_f32(rows, cols, p, r, v),
        )
    } else {
        if sparse.is_complex() {
            return Err(super::errors::invalid(
                operation,
                "unsupported sparse storage",
            ));
        }
        if let Some(storage) = sparse.integer_storage() {
            super::host::ensure_exact_integer(operation, storage)?;
        }
        let values;
        let slice = if let Some(slice) = sparse.as_f64_slice() {
            slice
        } else {
            values = sparse
                .materialize_real_f64()
                .map_err(|err| super::errors::internal(operation, err))?;
            &values
        };
        expand(
            operation,
            &sparse,
            slice,
            |x| operation.apply_f64(x),
            |p, r, v| SparseTensor::new(rows, cols, p, r, v),
        )
    }?;
    Ok(Value::SparseTensor(output))
}

fn expand<T: Copy + Default + PartialEq>(
    operation: ExponentialOperation,
    sparse: &SparseTensor,
    values: &[T],
    apply: impl Fn(T) -> T,
    finish: impl FnOnce(Vec<usize>, Vec<usize>, Vec<T>) -> Result<SparseTensor, String>,
) -> BuiltinResult<SparseTensor> {
    let invalid = || super::errors::internal(operation, "invalid sparse input or output too large");
    let capacity = sparse.rows.checked_mul(sparse.cols).ok_or_else(invalid)?;
    let mut pointers = Vec::new();
    let mut indices = Vec::new();
    let mut output = Vec::new();
    pointers
        .try_reserve_exact(sparse.cols.checked_add(1).ok_or_else(invalid)?)
        .map_err(|_| invalid())?;
    indices.try_reserve_exact(capacity).map_err(|_| invalid())?;
    output.try_reserve_exact(capacity).map_err(|_| invalid())?;
    let implicit = apply(T::default());
    pointers.push(0);
    for column in 0..sparse.cols {
        let mut pos = sparse.col_ptrs[column];
        let end = sparse.col_ptrs[column + 1];
        for row in 0..sparse.rows {
            let value = if pos < end && sparse.row_indices.get(pos) == Some(&row) {
                let result = apply(*values.get(pos).ok_or_else(invalid)?);
                pos += 1;
                result
            } else {
                implicit
            };
            if value != T::default() {
                indices.push(row);
                output.push(value);
            }
        }
        if pos != end {
            return Err(invalid());
        }
        pointers.push(output.len());
    }
    finish(pointers, indices, output).map_err(|err| super::errors::internal(operation, err))
}
