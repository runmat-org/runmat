//! Sparse permutations for square and rectangular matrices.
use super::sparse_pattern::columns;
use crate::builtins::common::tensor::{scalar_f64_from_host_value, tensor_values_f64};
use crate::{context::RuntimeContext, BuiltinResult, RuntimeError};
use faer::{
    dyn_stack::{MemBuffer, MemStack},
    sparse::{linalg::amd, SymbolicSparseColMatRef},
};
use runmat_value::{Tensor, Value};

fn invalid(name: &'static str, reason: impl std::fmt::Display) -> RuntimeError {
    crate::build_runtime_error(format!("{name}: {reason}"))
        .with_builtin(name)
        .with_identifier(format!("RunMat:{name}:InvalidInput"))
        .build()
}
fn scalar(name: &'static str, v: &Value) -> BuiltinResult<f64> {
    scalar_f64_from_host_value(v)
        .map_err(|e| invalid(name, e))?
        .filter(|x| x.is_finite())
        .ok_or_else(|| invalid(name, "expected a finite scalar"))
}
fn vector(name: &'static str, v: &Value) -> BuiltinResult<Vec<f64>> {
    if let Value::Tensor(t) = v {
        if t.shape().iter().skip(2).any(|&d| d != 1)
            || t.shape().iter().filter(|&&d| d != 1).count() > 1
        {
            return Err(invalid(name, "expected a vector"));
        }
        let data = tensor_values_f64(t);
        if !data.iter().all(|x| x.is_finite()) {
            return Err(invalid(name, "nonfinite vector entry"));
        }
        return Ok(data);
    }
    Ok(vec![scalar(name, v)?])
}
fn minimum_degree(cols: Vec<Vec<usize>>, opts: Option<&Value>) -> BuiltinResult<Vec<usize>> {
    let mut control = amd::Control::default();
    if let Some(v) = opts {
        let Value::Struct(s) = v else {
            return Err(invalid("amd", "expected an options structure"));
        };
        for (key, value) in &s.fields {
            let x = scalar("amd", value)?;
            match key {
                "dense" if x >= 0. => control.dense = x,
                "aggressive" => control.aggressive = x != 0.,
                _ => {
                    return Err(invalid(
                        "amd",
                        "expected nonnegative dense or scalar aggressive",
                    ))
                }
            }
        }
    }
    let n = cols.len();
    let mut ptr = vec![0];
    let mut rows = vec![];
    for col in cols {
        rows.extend(col);
        ptr.push(rows.len());
    }
    let input = SymbolicSparseColMatRef::new_checked(n, n, &ptr, None, &rows);
    let mut buf = MemBuffer::new(amd::order_scratch::<usize>(n, rows.len()));
    let mut p = vec![0; n];
    amd::order(
        &mut p,
        &mut vec![0; n],
        input,
        control,
        MemStack::new(&mut buf),
    )
    .map_err(|_| invalid("amd", "ordering failed"))?;
    Ok(p)
}
pub(super) const STATS: usize = 20;

// Both public orderings use the same COLAMD implementation as sparse LU.
// faer 0.24.4 multiplies its controls by the dimension directly. Convert
// the public square-root thresholds before passing them to the kernel.
pub(super) fn order_pattern(
    m: usize,
    cols: Vec<Vec<usize>>,
    knobs: [f64; 2],
) -> Result<(Vec<usize>, [i64; STATS]), &'static str> {
    use faer::sparse::linalg::colamd;
    let n = cols.len();
    let mut stats = [0; STATS];
    if cols.iter().all(Vec::is_empty) {
        stats[0] = m as i64;
        stats[1] = n as i64;
        return Ok(((0..n).collect(), stats));
    }
    let scale = |factor: f64, dim: usize| {
        if factor < 0. {
            -1.
        } else {
            let limit = (factor * (dim as f64).sqrt()).floor();
            (limit + 0.5) / dim as f64
        }
    };
    let control = colamd::Control {
        dense_row: scale(knobs[0], n),
        dense_col: scale(knobs[1], m.min(n)),
        aggressive: true,
    };
    // Count removed columns before computing row degrees, then include
    // columns made empty by removal of dense rows.
    let threshold = |factor: f64, dim: usize, full: usize| {
        if factor < 0. {
            full - 1
        } else {
            16.max((factor * dim as f64) as usize)
        }
    };
    let row_limit = threshold(control.dense_row, n, n);
    let col_limit = threshold(control.dense_col, m.min(n), m);
    let mut degrees = vec![0usize; m];
    let mut ptr = Vec::with_capacity(n + 1);
    let mut rows = Vec::new();
    ptr.push(0);
    for col in cols {
        if col.len() <= col_limit {
            for &r in &col {
                degrees[r] += 1;
            }
        }
        rows.extend(col);
        ptr.push(rows.len());
    }
    stats[0] = degrees.iter().filter(|&&d| d == 0 || d > row_limit).count() as i64;
    stats[1] = ptr
        .windows(2)
        .filter(|p| {
            p[1] - p[0] > col_limit || rows[p[0]..p[1]].iter().all(|&r| degrees[r] > row_limit)
        })
        .count() as i64;
    let input = SymbolicSparseColMatRef::new_checked(m, n, &ptr, None, &rows);
    let mut scratch = MemBuffer::new(colamd::order_scratch::<usize>(m, n, rows.len()));
    let mut perm = vec![0; n];
    colamd::order(
        &mut perm,
        &mut vec![0; n],
        input,
        control,
        MemStack::new(&mut scratch),
    )
    .map_err(|_| "ordering failed")?;
    Ok((perm, stats))
}

fn column_order(
    m: usize,
    cols: Vec<Vec<usize>>,
    opts: Option<&Value>,
) -> BuiltinResult<(Vec<usize>, Vec<f64>)> {
    let mut knobs = [10., 10.];
    let mut verbose = false;
    if let Some(v) = opts {
        let params = vector("colamd", v)?;
        if !(1..=3).contains(&params.len()) {
            return Err(invalid("colamd", "expected one to three knobs"));
        }
        knobs[0] = params[0];
        if let Some(&x) = params.get(1) {
            knobs[1] = x;
        }
        verbose = params.get(2).is_some_and(|&x| x != 0.);
    }
    let (perm, stats) = order_pattern(m, cols, knobs).map_err(|e| invalid("colamd", e))?;
    if verbose {
        crate::console::record_console_line(
            crate::console::ConsoleStream::Stdout,
            format!("colamd knobs {:?} stats {:?}", &knobs[..2], stats),
        )?;
    }
    Ok((perm, stats.into_iter().map(|v| v as f64).collect()))
}

async fn order(
    name: &'static str,
    runtime: Option<RuntimeContext>,
    a: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    let requested = crate::output_count::current_output_count().unwrap_or(1);
    let rectangular = name == "colamd";
    if requested > 1 + usize::from(rectangular) || (name != "dissect" && rest.len() > 1) {
        return Err(invalid(name, "incorrect number of inputs or outputs"));
    }
    crate::context::host_allocation::require_unbounded_workspace(
        runtime.as_ref(),
        name,
        "ordering requires host storage",
    )?;
    let a = if matches!(a, Value::GpuTensor(_)) {
        crate::gather_if_needed_async(&a).await?
    } else {
        a
    };
    let (m, cols) = columns(&a).map_err(|e| invalid(name, e))?;
    let n = cols.len();
    if !rectangular && m != n {
        return Err(invalid(name, "expected square matrix"));
    }
    let mut options = vec![];
    for v in rest.iter() {
        options.push(crate::gather_if_needed_async(v).await?);
    }
    let (p, stats) = match name {
        "amd" => (minimum_degree(cols, options.first())?, vec![]),
        "dissect" => (nested::dissect(cols, &options, runtime.as_ref())?, vec![]),
        _ => column_order(m, cols, options.first())?,
    };
    let mut seen = vec![false; n];
    if p.len() != n
        || p.iter()
            .any(|&i| i >= n || std::mem::replace(&mut seen[i], true))
    {
        return Err(invalid(name, "invalid permutation"));
    }
    let row = |data: Vec<f64>| {
        let len = data.len();
        Tensor::new(data, vec![1, len])
            .map(Value::Tensor)
            .map_err(|e| invalid(name, e))
    };
    let result = row(p.into_iter().map(|i| (i + 1) as f64).collect())?;
    match requested {
        0 => Ok(Value::output_list(vec![])),
        1 => Ok(result),
        _ => Ok(Value::output_list(vec![result, row(stats)?])),
    }
}

mod nested;

#[runmat_macros::runtime_builtin(
    name = "amd",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::math::linalg::structure::ordering"
)]
async fn amd_builtin(
    runtime: Option<RuntimeContext>,
    matrix: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    order("amd", runtime, matrix, rest).await
}

#[runmat_macros::runtime_builtin(
    name = "colamd",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::math::linalg::structure::ordering"
)]
async fn colamd_builtin(
    runtime: Option<RuntimeContext>,
    matrix: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    order("colamd", runtime, matrix, rest).await
}

#[runmat_macros::runtime_builtin(
    name = "dissect",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::math::linalg::structure::ordering"
)]
async fn dissect_builtin(
    runtime: Option<RuntimeContext>,
    matrix: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    order("dissect", runtime, matrix, rest).await
}
