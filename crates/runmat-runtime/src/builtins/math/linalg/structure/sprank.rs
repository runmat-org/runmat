//! Structural rank via a maximum matching of the nonzero pattern.
use crate::{context::RuntimeContext, BuiltinResult, RuntimeError};
use runmat_value::Value;
use std::collections::{HashMap, VecDeque};

fn invalid(detail: &str) -> RuntimeError {
    crate::build_runtime_error(format!("sprank: {detail}"))
        .with_identifier("RunMat:sprank:InvalidInput")
        .build()
}
#[runmat_macros::runtime_builtin(
    name = "sprank",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::math::linalg::structure::sprank"
)]
async fn sprank_builtin(runtime: Option<RuntimeContext>, value: Value) -> BuiltinResult<Value> {
    crate::context::host_allocation::require_unbounded_workspace(
        runtime.as_ref(),
        "sprank",
        "matching requires host storage",
    )?;
    let entry = &runmat_builtins::SPRANK_CATALOG_ENTRY;
    crate::output_count::validate_fixed_outputs(
        entry.descriptor,
        &entry.descriptor.errors[1],
        "sprank",
    )?;
    let value = if matches!(value, Value::GpuTensor(_)) {
        crate::gather_if_needed_async(&value).await?
    } else {
        value
    };
    Ok(Value::Num(structural_rank(&value, runtime.as_ref())? as f64))
}
pub(super) fn structural_rank(
    matrix: &Value,
    runtime: Option<&RuntimeContext>,
) -> BuiltinResult<usize> {
    let sparse_dims;
    let shape = match matrix {
        Value::SparseTensor(s) => {
            sparse_dims = [s.rows, s.cols];
            &sparse_dims[..]
        }
        Value::Tensor(t) => t.shape(),
        Value::ComplexTensor(t) => t.shape(),
        Value::LogicalArray(a) => &a.shape[..],
        Value::Num(x) => return Ok(usize::from(*x != 0.0)),
        Value::Complex(x, y) => return Ok(usize::from(*x != 0.0 || *y != 0.0)),
        Value::Bool(b) => return Ok(usize::from(*b)),
        Value::Int(i) => return Ok(usize::from(i.to_f64() != 0.0)),
        _ => return Err(invalid("expected a numeric or logical matrix")),
    };
    if shape.iter().skip(2).any(|&d| d != 1) {
        return Err(invalid("expected a two-dimensional matrix"));
    }
    let rows = shape.first().copied().unwrap_or(1);
    let cols = shape.get(1).copied().unwrap_or(1);
    if rows == 0 || cols == 0 {
        return Ok(0);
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
    // Walk alternating paths without recursion or a dense rows-by-cols workspace.
    let mut owner: HashMap<usize, usize> = HashMap::new();
    let mut parent = vec![None; cols];
    let mut seen = vec![0; cols];
    let mut queue = VecDeque::new();
    for start in 0..cols {
        if owner.len() == rows {
            break;
        }
        if runtime.is_some_and(RuntimeContext::is_cancelled) {
            return Err(invalid("matching cancelled"));
        }
        queue.clear();
        queue.push_back(start);
        seen[start] = start + 1;
        'search: while let Some(col) = queue.pop_front() {
            for &row in &edges[col] {
                if let Some(&other) = owner.get(&row) {
                    if seen[other] != start + 1 {
                        parent[other] = Some((col, row));
                        seen[other] = start + 1;
                        queue.push_back(other);
                    }
                } else {
                    let (mut c, mut r) = (col, row);
                    loop {
                        owner.insert(r, c);
                        if c == start {
                            break;
                        }
                        (c, r) = parent[c].expect("visited columns have a parent");
                    }
                    break 'search;
                }
            }
        }
    }
    Ok(owner.len())
}
