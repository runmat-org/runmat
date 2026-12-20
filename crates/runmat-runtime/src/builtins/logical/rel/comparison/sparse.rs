//! Compare the union of stored coordinates and a single implicit zero.
//! The dense comparison owner retains integer precision and complex semantics.
use super::{evaluate_host, runtime_error, ComparisonError, RelationalOperator};
use crate::BuiltinResult;
use runmat_value::{ComplexTensor, LogicalArray, NumericStorage, SparseTensor, Tensor, Value};

fn compact(matrix: &SparseTensor, positions: &[Option<usize>]) -> Result<Value, String> {
    let shape = vec![positions.len(), 1];
    if matrix.is_complex() {
        let values = positions
            .iter()
            .map(|p| {
                p.and_then(|i| matrix.complex_value_at(i))
                    .map_or((0., 0.), |z| (z.0, z.1))
            })
            .collect();
        return ComplexTensor::new(values, shape).map(Value::ComplexTensor);
    }
    if matrix.is_logical() {
        let bits = positions.iter().map(|p| u8::from(p.is_some())).collect();
        return LogicalArray::new(bits, shape).map(Value::LogicalArray);
    }
    let mut values = NumericStorage::zeros(
        matrix
            .numeric_dtype()
            .ok_or("missing sparse numeric class")?,
        positions.len(),
    );
    for (i, p) in positions.iter().enumerate() {
        if let Some(j) = p {
            values.set_value(
                i,
                matrix.numeric_value_at(*j).ok_or("missing sparse value")?,
            )?;
        }
    }
    Tensor::from_numeric_storage(values, shape).map(Value::Tensor)
}

fn matrix(v: &Value) -> Option<&SparseTensor> {
    match v {
        Value::SparseTensor(s) => Some(s),
        _ => None,
    }
}
fn scalar(v: &Value) -> bool {
    match v {
        Value::Num(_) | Value::Bool(_) | Value::Int(_) | Value::Complex(..) => true,
        Value::Tensor(t) => t.len() == 1,
        Value::ComplexTensor(t) => t.len() == 1,
        Value::LogicalArray(t) => t.data.len() == 1,
        _ => false,
    }
}

pub(super) fn compare(lhs: Value, rhs: Value, op: RelationalOperator) -> BuiltinResult<Value> {
    let invalid = |_: String| runtime_error(op, ComparisonError::InvalidInput);
    let size = || runtime_error(op, ComparisonError::SizeMismatch);
    let dense = |v: Value| -> Result<Value, String> {
        match v {
            Value::SparseTensor(s) if s.is_complex() => {
                s.to_dense_complex().map(Value::ComplexTensor)
            }
            Value::SparseTensor(s) if s.is_logical() => {
                s.to_dense_logical().map(Value::LogicalArray)
            }
            Value::SparseTensor(s) => s.to_dense().map(Value::Tensor),
            other => Ok(other),
        }
    };
    let a = matrix(&lhs);
    let b = matrix(&rhs);
    let base = a.or(b).ok_or_else(size)?;
    let (rows, cols) = (base.rows, base.cols);
    if a.zip(b)
        .is_some_and(|(x, y)| x.rows != y.rows || x.cols != y.cols)
    {
        if a.is_some_and(|s| s.rows == 1 && s.cols == 1) {
            return compare(dense(lhs).map_err(invalid)?, rhs, op);
        }
        if b.is_some_and(|s| s.rows == 1 && s.cols == 1) {
            return compare(lhs, dense(rhs).map_err(invalid)?, op);
        }
        return Err(size());
    }
    if a.is_none() && !scalar(&lhs) || b.is_none() && !scalar(&rhs) {
        return evaluate_host(
            dense(lhs).map_err(invalid)?,
            dense(rhs).map_err(invalid)?,
            op,
        );
    }
    let mut ap = vec![None];
    let mut bp = vec![None];
    let mut pointers = vec![0];
    let mut indices = Vec::new();
    for col in 0..cols {
        let range = |s: &SparseTensor| s.col_ptrs[col]..s.col_ptrs[col + 1];
        let mut left = a.map_or(0..0, range).peekable();
        let mut right = b.map_or(0..0, range).peekable();
        loop {
            let x = left
                .peek()
                .zip(a)
                .map_or(usize::MAX, |(&i, s)| s.row_indices[i]);
            let y = right
                .peek()
                .zip(b)
                .map_or(usize::MAX, |(&i, s)| s.row_indices[i]);
            let row = x.min(y);
            if row == usize::MAX {
                break;
            }
            indices.push(row);
            if a.is_some() {
                ap.push(if x == row { left.next() } else { None })
            }
            if b.is_some() {
                bp.push(if y == row { right.next() } else { None })
            }
        }
        pointers.push(indices.len());
    }
    let pack = |value: Value, positions: &[Option<usize>]| match value {
        Value::SparseTensor(s) => compact(&s, positions).map_err(invalid),
        other => Ok(other),
    };
    let result = evaluate_host(pack(lhs, &ap)?, pack(rhs, &bp)?, op)?;
    let bits = match result {
        Value::Bool(v) => vec![u8::from(v)],
        Value::LogicalArray(v) => v.data.to_vec(),
        _ => return Err(runtime_error(op, ComparisonError::InvalidInput)),
    };
    if bits.len() != indices.len() + 1 {
        return Err(size());
    }
    if bits[0] != 0 {
        let len = rows.checked_mul(cols).ok_or_else(size)?;
        let mut data = Vec::new();
        data.try_reserve_exact(len).map_err(|_| size())?;
        data.resize(len, 1);
        for col in 0..cols {
            for k in pointers[col]..pointers[col + 1] {
                data[col * rows + indices[k]] = bits[k + 1];
            }
        }
        return LogicalArray::new(data, vec![rows, cols])
            .map(Value::LogicalArray)
            .map_err(invalid);
    }
    let mut kept = 0;
    let mut start = 0;
    for end in pointers.iter_mut().skip(1) {
        for k in start..*end {
            if bits[k + 1] != 0 {
                indices[kept] = indices[k];
                kept += 1;
            }
        }
        start = *end;
        *end = kept;
    }
    indices.truncate(kept);
    SparseTensor::new_logical(rows, cols, pointers, indices)
        .map(Value::SparseTensor)
        .map_err(invalid)
}
