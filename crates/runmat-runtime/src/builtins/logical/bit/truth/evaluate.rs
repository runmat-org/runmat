use runmat_builtins::LogicalBinaryOperator;

use crate::builtins::common::broadcast::{broadcast_index, compute_strides};
use crate::builtins::common::tensor;

use super::operand::LogicalBuffer;

pub(super) fn binary(
    left: &LogicalBuffer,
    right: &LogicalBuffer,
    shape: &[usize],
    operation: LogicalBinaryOperator,
) -> Vec<u8> {
    let total = tensor::element_count(shape);
    let left_strides = compute_strides(&left.shape);
    let right_strides = compute_strides(&right.shape);
    (0..total)
        .map(|linear| {
            let left = expanded_bit(left, &left_strides, shape, linear);
            let right = expanded_bit(right, &right_strides, shape, linear);
            u8::from(apply(operation, left, right))
        })
        .collect()
}

fn expanded_bit(
    buffer: &LogicalBuffer,
    strides: &[usize],
    output_shape: &[usize],
    linear: usize,
) -> bool {
    if buffer.data.is_empty() {
        return false;
    }
    let index = broadcast_index(linear, output_shape, &buffer.shape, strides);
    buffer.data.get(index).is_some_and(|bit| *bit != 0)
}

pub(super) fn apply(operation: LogicalBinaryOperator, left: bool, right: bool) -> bool {
    match operation {
        LogicalBinaryOperator::And => left && right,
        LogicalBinaryOperator::Or => left || right,
        LogicalBinaryOperator::Xor => left ^ right,
    }
}

/// Visit only stored entries for intersection. Union and exclusive-or
/// start with the full operand's broadcast values at implicit zeros.
pub(super) fn mixed(
    matrix: &runmat_value::SparseTensor,
    dense: &LogicalBuffer,
    shape: &[usize],
    operation: LogicalBinaryOperator,
) -> Result<runmat_value::Value, String> {
    use runmat_value::{LogicalArray, SparseTensor, Value};
    let &[rows, cols] = shape else {
        return Err("sparse logical operations require two dimensions".into());
    };
    let len = rows
        .checked_mul(cols)
        .ok_or("logical output size overflow")?;
    let strides = compute_strides(&dense.shape);
    let bit = |i| expanded_bit(dense, &strides, shape, i);
    let sparse = matches!(operation, LogicalBinaryOperator::And) || dense.data.as_slice() == [0];
    let mut ptr = Vec::new();
    let mut indices = Vec::new();
    let mut data = Vec::new();
    if sparse {
        ptr.try_reserve_exact(cols.checked_add(1).ok_or("column count overflow")?)
            .map_err(|e| e.to_string())?;
        ptr.push(0);
    } else {
        data.try_reserve_exact(len).map_err(|e| e.to_string())?;
        data.extend((0..len).map(|i| u8::from(bit(i))));
    }
    for col in 0..cols {
        let source = if matrix.cols == 1 { 0 } else { col };
        for k in matrix.col_ptrs[source]..matrix.col_ptrs[source + 1] {
            let truth = if let Some(v) = matrix.numeric_value_at(k) {
                !v.is_zero()
            } else if let Some(z) = matrix.complex_value_at(k) {
                z.0 != 0. || z.1 != 0.
            } else {
                return Err("invalid sparse value storage".into());
            };
            if !truth {
                continue;
            }
            let start = matrix.row_indices[k];
            let end = if matrix.rows == 1 { rows } else { start + 1 };
            for row in start..end {
                let i = col * rows + row;
                let result = apply(operation, true, bit(i));
                if sparse {
                    if result {
                        indices.try_reserve(1).map_err(|e| e.to_string())?;
                        indices.push(row);
                    }
                } else {
                    data[i] = u8::from(result);
                }
            }
        }
        if sparse {
            ptr.push(indices.len());
        }
    }
    if sparse {
        SparseTensor::new_logical(rows, cols, ptr, indices).map(Value::SparseTensor)
    } else {
        LogicalArray::new(data, shape.to_vec()).map(Value::LogicalArray)
    }
}
