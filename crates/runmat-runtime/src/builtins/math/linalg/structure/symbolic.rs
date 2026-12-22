//! Structural Cholesky analysis using elimination paths, without forming a Gram matrix.
use crate::builtins::common::validation::value_text_scalar_string;
use crate::{context::RuntimeContext, BuiltinResult, RuntimeError};
use runmat_value::{SparseTensor, Tensor, Value};
use std::collections::HashMap;

fn invalid(name: &'static str, detail: impl std::fmt::Display) -> RuntimeError {
    crate::build_runtime_error(format!("{name}: {detail}"))
        .with_builtin(name)
        .with_identifier(format!("RunMat:{name}:InvalidInput"))
        .build()
}
fn transpose(rows: usize, cols: &[Vec<usize>]) -> Vec<Vec<usize>> {
    let mut t = vec![vec![]; rows];
    for (c, col) in cols.iter().enumerate() {
        for &r in col {
            t[r].push(c);
        }
    }
    t
}

// Each row induces a clique on the columns that contain it. At the next
// occurrence only the most recent column is needed. Its elimination path
// already reaches the other earlier columns containing that row.
fn upper(name: &'static str, matrix: &Value, kind: &str) -> BuiltinResult<Vec<Vec<usize>>> {
    let (m, mut cols) = super::sparse_pattern::columns(matrix).map_err(|e| invalid(name, e))?;
    match kind {
        "row" | "col" => {
            if kind == "row" {
                cols = transpose(m, &cols);
            }
            let mut previous = HashMap::new();
            for (k, col) in cols.iter_mut().enumerate() {
                *col = col.iter().filter_map(|&r| previous.insert(r, k)).collect();
            }
        }
        "sym" | "lo" => {
            if cols.len() != m {
                return Err(invalid(name, "expected square matrix"));
            }
            if kind == "lo" {
                cols = transpose(m, &cols);
            }
            for (k, col) in cols.iter_mut().enumerate() {
                col.retain(|&i| i < k);
            }
        }
        _ => return Err(invalid(name, "expected sym, lo, row or col")),
    }
    Ok(cols)
}

fn postorder(parent: &[usize]) -> (usize, Vec<usize>) {
    let n = parent.len();
    let mut children = vec![vec![]; n + 1];
    for (i, &p) in parent.iter().enumerate() {
        children[p].push(i);
    }
    let mut stack = vec![(n, 0)];
    let mut post = Vec::with_capacity(n);
    let mut height = 0;
    while let Some((i, child)) = stack.pop() {
        if child < children[i].len() {
            stack.push((i, child + 1));
            height = height.max(stack.len());
            stack.push((children[i][child], 0));
        } else if i != n {
            post.push(i);
        }
    }
    (height, post)
}

async fn analyze(
    name: &'static str,
    runtime: Option<RuntimeContext>,
    a: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    let symbolic = name == "symbfact";
    let outputs = crate::output_count::current_output_count().unwrap_or(1);
    if rest.len() > if symbolic { 2 } else { 1 } || outputs > if symbolic { 5 } else { 2 } {
        return Err(invalid(name, "incorrect number of inputs or outputs"));
    }
    let option = |v: &Value| {
        value_text_scalar_string(v)
            .map(|s| s.to_ascii_lowercase())
            .ok_or_else(|| invalid(name, "expected a text scalar"))
    };
    let kind = rest.first().map(option).transpose()?;
    let lower = rest.len() == 2;
    if lower && option(&rest[1])? != "lower" {
        return Err(invalid(name, "expected lower"));
    }
    crate::context::host_allocation::require_unbounded_workspace(
        runtime.as_ref(),
        name,
        "symbolic analysis requires host storage",
    )?;
    let a = if matches!(a, Value::GpuTensor(_)) {
        crate::gather_if_needed_async(&a).await?
    } else {
        a
    };
    let cols = upper(name, &a, kind.as_deref().unwrap_or("sym"))?;
    let n = cols.len();
    let mut parent = vec![n; n];
    let mut ancestor = vec![n; n];
    let mut count = vec![1.; n];
    let mut factor = if outputs == 5 {
        (0..n).map(|i| vec![i]).collect::<Vec<_>>()
    } else {
        vec![]
    };
    for (k, col) in cols.iter().enumerate() {
        if runtime.as_ref().is_some_and(RuntimeContext::is_cancelled) {
            return Err(invalid(name, "analysis cancelled"));
        }
        for &start in col {
            let mut i = start;
            while i < k && ancestor[i] != k {
                // For the tree alone compress paths to the current column. For
                // counts, visit each filled entry once, stopping at marked paths.
                let next = if symbolic { parent[i] } else { ancestor[i] };
                ancestor[i] = k;
                if parent[i] == n {
                    parent[i] = k;
                }
                if symbolic {
                    count[i] += 1.;
                    if outputs == 5 {
                        factor[i].push(k);
                    }
                }
                i = next;
            }
        }
    }
    if outputs == 0 {
        return Ok(Value::output_list(vec![]));
    }
    let row = |data: Vec<f64>| {
        Tensor::new(data, vec![1, n])
            .map(Value::Tensor)
            .map_err(|e| invalid(name, e))
    };
    let mut out = vec![];
    if symbolic {
        out.push(row(count)?);
    }
    if outputs > out.len() {
        let (height, post) = postorder(&parent);
        if symbolic {
            out.push(Value::Num(height as f64));
        }
        if outputs > out.len() {
            out.push(row(parent
                .into_iter()
                .map(|p| if p == n { 0. } else { (p + 1) as f64 })
                .collect())?);
        }
        if outputs > out.len() {
            out.push(row(post.into_iter().map(|p| (p + 1) as f64).collect())?);
        }
        if outputs == 5 {
            if !lower {
                factor = transpose(n, &factor);
            }
            let mut ptr = vec![0];
            let mut rows = vec![];
            for col in factor {
                rows.extend(col);
                ptr.push(rows.len());
            }
            out.push(Value::SparseTensor(
                SparseTensor::new_logical(n, n, ptr, rows).map_err(|e| invalid(name, e))?,
            ));
        }
    }
    if outputs == 1 {
        Ok(out.remove(0))
    } else {
        Ok(Value::output_list(out))
    }
}

#[runmat_macros::runtime_builtin(
    name = "etree",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::math::linalg::structure::symbolic"
)]
async fn etree_builtin(
    runtime: Option<RuntimeContext>,
    matrix: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    analyze("etree", runtime, matrix, rest).await
}

#[runmat_macros::runtime_builtin(
    name = "symbfact",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::math::linalg::structure::symbolic"
)]
pub(super) async fn symbfact_builtin(
    runtime: Option<RuntimeContext>,
    matrix: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    analyze("symbfact", runtime, matrix, rest).await
}
