//! Structural CSC traversal shared by sparse matrix metadata queries.
//!
//! The sparse tensor has already validated its column pointers and row indices.
//! Read its authoritative typed values: a floating mirror of wide integers is
//! not a valid source of zero/nonzero facts.

use runmat_value::{ComplexElement, SparseTensor};

pub(super) fn for_each_nonzero(sparse: &SparseTensor, mut visit: impl FnMut(usize, usize)) {
    for col in 0..sparse.cols {
        for index in sparse.col_ptrs[col]..sparse.col_ptrs[col + 1] {
            let nonzero = if sparse.is_logical() {
                true
            } else if let Some(values) = sparse.as_complex_f64_slice() {
                let ComplexElement(real, imaginary) = values[index];
                real != 0.0 || imaginary != 0.0
            } else if let Some(values) = sparse.as_complex_f32_slice() {
                let ComplexElement(real, imaginary) = values[index];
                real != 0.0 || imaginary != 0.0
            } else {
                sparse
                    .numeric_value_at(index)
                    .is_some_and(|value| !value.is_zero())
            };
            if nonzero {
                visit(sparse.row_indices[index], col);
            }
        }
    }
}

use runmat_value::Value;

pub(super) fn columns(matrix: &Value) -> Result<(usize, Vec<Vec<usize>>), &'static str> {
    let sparse_dims;
    let shape = match matrix {
        Value::SparseTensor(s) => {
            sparse_dims = [s.rows, s.cols];
            &sparse_dims[..]
        }
        Value::Tensor(t) => t.shape(),
        Value::ComplexTensor(t) => t.shape(),
        Value::LogicalArray(a) => &a.shape[..],
        Value::Num(x) => return Ok((1, vec![if *x != 0.0 { vec![0] } else { vec![] }])),
        Value::Complex(x, y) => {
            return Ok((
                1,
                vec![if *x != 0.0 || *y != 0.0 {
                    vec![0]
                } else {
                    vec![]
                }],
            ))
        }
        Value::Bool(b) => return Ok((1, vec![if *b { vec![0] } else { vec![] }])),
        Value::Int(i) => return Ok((1, vec![if i.to_f64() != 0.0 { vec![0] } else { vec![] }])),
        _ => return Err("expected a numeric or logical matrix"),
    };
    if shape.iter().skip(2).any(|&d| d != 1) {
        return Err("expected a two-dimensional matrix");
    }
    let rows = shape.first().copied().unwrap_or(1);
    let cols = shape.get(1).copied().unwrap_or(1);
    if rows == 0 || cols == 0 {
        return Ok((rows, vec![Vec::new(); cols]));
    }
    let mut edges = vec![Vec::new(); cols];
    if let Value::SparseTensor(s) = matrix {
        super::sparse_pattern::for_each_nonzero(s, |r, c| edges[c].push(r));
    } else {
        for (col, neighbors) in edges.iter_mut().enumerate() {
            for row in 0..rows {
                let i = row + col * rows;
                let present = match matrix {
                    Value::Tensor(t) => t.numeric_value_at(i).is_some_and(|v| !v.is_zero()),
                    Value::LogicalArray(a) => a.data[i] != 0,
                    Value::ComplexTensor(t) => t
                        .numeric_value_at(i)
                        .is_some_and(|(x, y)| !x.is_zero() || !y.is_zero()),
                    _ => unreachable!(),
                };
                if present {
                    neighbors.push(row)
                }
            }
        }
    }

    Ok((rows, edges))
}
