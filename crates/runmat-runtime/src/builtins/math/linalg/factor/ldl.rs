//! Symmetric elimination in original coordinates. Only the selected triangle
//! enters the active graph. Store each off-diagonal edge in both directions
//! so a symmetric interchange never needs to scan unrelated sparse columns.
use crate::builtins::common::{gpu_helpers, tensor};
use crate::context::RuntimeContext;
use crate::{BuiltinResult, RuntimeError};
use num_complex::Complex64 as C;
use runmat_builtins::LdlOptions;
use runmat_value::{ComplexTensor, NumericDType, SparseTensor, Tensor, Value};
use std::collections::{BTreeMap, BTreeSet};

type Column = BTreeMap<usize, C>;
fn invalid(msg: impl std::fmt::Display) -> RuntimeError {
    crate::build_runtime_error(format!("ldl: {msg}"))
        .with_builtin("ldl")
        .with_identifier("RunMat:ldl:InvalidInput")
        .build()
}
fn put(col: &mut Column, row: usize, x: C) {
    if x == C::default() {
        col.remove(&row);
    } else {
        col.insert(row, x);
    }
}
fn assign(a: &mut [Column], i: usize, j: usize, x: C) -> BuiltinResult<()> {
    if !x.is_finite() {
        return Err(invalid("nonfinite matrix entry during factorization"));
    }
    if i == j {
        put(&mut a[j], i, C::from(x.re));
    } else {
        put(&mut a[j], i, x);
        put(&mut a[i], j, x.conj());
    }
    Ok(())
}
fn at(a: &[Column], i: usize, j: usize) -> C {
    a[j].get(&i).copied().unwrap_or_default()
}

struct Factors {
    order: Vec<usize>,
    lower: Vec<Column>,
    blocks: Vec<Column>,
}

async fn eliminate(
    mut a: Vec<Column>,
    tol: f64,
    runtime: &RuntimeContext,
) -> BuiltinResult<Factors> {
    let n = a.len();
    let mut order = Vec::with_capacity(n);
    let mut lower = vec![Column::new(); n];
    let mut blocks = vec![Column::new(); n];
    let mut live: BTreeSet<_> = (0..n).collect();
    let mut work = runtime.cpu_cooperation();
    while let Some(&first) = live.first() {
        work.checkpoint(1)
            .await
            .map_err(|e| e.into_runtime_error_in_context(Some(runtime)))?;
        let k = order.len();
        let mut p = first;
        let mut pair = None;
        // Bunch-Kaufman pivot search, with the requested sparse tolerance.
        if let Some((&q, &b)) = a[p]
            .iter()
            .filter(|(i, _)| **i != p)
            .max_by(|x, y| x.1.norm().total_cmp(&y.1.norm()))
        {
            let col = b.norm();
            let diag = at(&a, p, p).re.abs();
            if diag == 0.0 || diag < tol * col {
                let row = a[q]
                    .iter()
                    .filter(|(i, _)| **i != q)
                    .map(|(_, x)| x.norm())
                    .fold(0.0, f64::max);
                if diag == 0.0 || diag < tol * col * (col / row) {
                    let other = at(&a, q, q).re.abs();
                    if other > 0.0 && other >= tol * row {
                        p = q;
                    } else {
                        pair = Some(q);
                    }
                }
            }
        }
        let mut neighbors = BTreeSet::new();
        for (offset, j) in std::iter::once(p).chain(pair).enumerate() {
            live.remove(&j);
            order.push(j);
            lower[k + offset].insert(j, C::from(1.0));
            neighbors.extend(a[j].keys().copied());
        }
        neighbors.remove(&p);
        let d = at(&a, p, p).re;
        put(&mut blocks[k], k, C::from(d));
        if let Some(q) = pair {
            neighbors.remove(&q);
            let z = at(&a, q, p);
            let e = at(&a, q, q).re;
            assign(&mut blocks, k + 1, k, z)?;
            put(&mut blocks[k + 1], k + 1, C::from(e));
            // Normalize first to avoid squaring large or subnormal pivots.
            let scale = z.norm().max(d.abs()).max(e.abs());
            let (u, v, w) = (d / scale, z / scale, e / scale);
            let det = u * w - v.norm_sqr();
            if det == 0.0 {
                return Err(invalid("singular two-column pivot"));
            }
            for &i in &neighbors {
                let x = at(&a, i, p) / scale;
                let y = at(&a, i, q) / scale;
                put(&mut lower[k], i, (x * w - y * v) / det);
                put(&mut lower[k + 1], i, (y * u - x * v.conj()) / det);
            }
        } else {
            for &i in &neighbors {
                put(&mut lower[k], i, at(&a, i, p) / d);
            }
        }
        for &j in &neighbors {
            work.checkpoint(neighbors.len() as u64)
                .await
                .map_err(|e| e.into_runtime_error_in_context(Some(runtime)))?;
            for &i in neighbors.range(j..) {
                let mut x = at(&a, i, j) - at(&lower, i, k) * at(&a, j, p).conj();
                if let Some(q) = pair {
                    x -= at(&lower, i, k + 1) * at(&a, j, q).conj();
                }
                assign(&mut a, i, j, x)?;
            }
            a[j].remove(&p);
            if let Some(q) = pair {
                a[j].remove(&q);
            }
        }
        a[p].clear();
        if let Some(q) = pair {
            a[q].clear();
        }
    }
    Ok(Factors {
        order,
        lower,
        blocks,
    })
}

fn publish(cols: Vec<Column>, sparse: bool, single: bool) -> BuiltinResult<Value> {
    let n = cols.len();
    if sparse {
        let mut ptr = vec![0];
        let mut indices = Vec::new();
        let mut data = Vec::new();
        for col in cols {
            for (i, x) in col {
                indices.push(i);
                data.push(x.re);
            }
            ptr.push(indices.len());
        }
        let s = if single {
            SparseTensor::new_f32(
                n,
                n,
                ptr,
                indices,
                data.into_iter().map(|x| x as f32).collect(),
            )
        } else {
            SparseTensor::new(n, n, ptr, indices, data)
        }
        .map_err(invalid)?;
        return Ok(Value::SparseTensor(s));
    }
    let len = n
        .checked_mul(n)
        .ok_or_else(|| invalid("matrix size overflow"))?;
    if cols.iter().any(|c| c.values().any(|v| v.im != 0.0)) {
        let mut data = vec![(0.0, 0.0); len];
        for (j, col) in cols.into_iter().enumerate() {
            for (i, v) in col {
                data[i + j * n] = (v.re, v.im);
            }
        }
        let t = if single {
            ComplexTensor::from_f32(
                data.into_iter()
                    .map(|(x, y)| (x as f32, y as f32))
                    .collect(),
                vec![n, n],
            )
        } else {
            ComplexTensor::new(data, vec![n, n])
        }
        .map_err(invalid)?;
        Ok(Value::ComplexTensor(t))
    } else {
        let mut data = vec![0.0; len];
        for (j, col) in cols.into_iter().enumerate() {
            for (i, v) in col {
                data[i + j * n] = v.re;
            }
        }
        let t = if single {
            Tensor::from_f32(data.into_iter().map(|x| x as f32).collect(), vec![n, n])
        } else {
            Tensor::new(data, vec![n, n])
        }
        .map_err(invalid)?;
        Ok(Value::Tensor(t))
    }
}

#[runmat_macros::runtime_builtin(
    name = "ldl",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::math::linalg::factor::ldl"
)]
async fn ldl_builtin(
    runtime: Option<RuntimeContext>,
    value: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    let runtime = runtime
        .or_else(crate::context::legacy::active)
        .ok_or_else(|| invalid("missing runtime context"))?;
    let requested = crate::output_count::current_output_count();
    let count = requested.unwrap_or(1);
    let sparse = matches!(value, Value::SparseTensor(_));
    let args = rest.view();
    LdlOptions::validate(args.len() + 1, count, !sparse).map_err(invalid)?;
    crate::context::host_allocation::require_unbounded_workspace(
        Some(&runtime),
        "ldl",
        "symmetric pivoting requires host workspace for the changing sparsity pattern",
    )?;
    let mut options = LdlOptions::default();
    for (i, arg) in args.iter().enumerate() {
        if let Some(s) = crate::builtins::common::validation::value_text_scalar_string(arg) {
            options.flag(&s).map_err(invalid)?
        } else {
            let t = tensor::scalar_f64_from_value_async(arg)
                .await
                .map_err(invalid)?
                .ok_or_else(|| invalid("expected scalar tolerance"))?;
            options.threshold(t, i + 1, !sparse).map_err(invalid)?;
        }
    }
    let upper = options.upper.unwrap_or(false);
    let value = match value {
        Value::GpuTensor(h) => Value::Tensor(gpu_helpers::gather_tensor_async(&h).await?),
        x => x,
    };
    let (shape, dtype) = match &value {
        Value::Tensor(t) => (t.shape().to_vec(), t.numeric_dtype()),
        Value::ComplexTensor(t) => (t.shape().to_vec(), t.numeric_dtype()),
        Value::SparseTensor(s)
            if !s.is_logical()
                && !s.is_complex()
                && (s.as_f32_slice().is_some() || s.as_f64_slice().is_some()) =>
        {
            (vec![s.rows, s.cols], s.numeric_dtype().unwrap())
        }
        Value::Num(_) | Value::Complex(..) => (vec![1, 1], NumericDType::F64),
        _ => {
            return Err(invalid(
                "expected a full floating point or real sparse matrix",
            ))
        }
    };
    if shape.len() != 2
        || shape[0] != shape[1]
        || !matches!(dtype, NumericDType::F32 | NumericDType::F64)
    {
        return Err(invalid("expected a square floating point matrix"));
    }
    let single = dtype == NumericDType::F32;
    let n = shape[0];
    let mut work = runtime.cpu_cooperation();
    let mut a = vec![Column::new(); n];
    for j in 0..n {
        let entries = match &value {
            Value::SparseTensor(s) => s.col_ptrs[j + 1] - s.col_ptrs[j],
            _ if upper => j + 1,
            _ => n - j,
        };
        work.checkpoint(entries.max(1) as u64)
            .await
            .map_err(|e| e.into_runtime_error_in_context(Some(&runtime)))?;
        if let Value::SparseTensor(s) = &value {
            for k in s.col_ptrs[j]..s.col_ptrs[j + 1] {
                let i = s.row_indices[k];
                if (upper && i <= j) || (!upper && i >= j) {
                    let x = if let Some(v) = s.as_f64_slice() {
                        v[k]
                    } else {
                        f64::from(s.as_f32_slice().unwrap()[k])
                    };
                    assign(&mut a, i, j, C::from(x))?;
                }
            }
        } else {
            for i in if upper { 0..j + 1 } else { j..n } {
                let idx = i + n * j;
                let x = match &value {
                    Value::Tensor(t) => C::from(tensor::tensor_value_f64(t, idx)),
                    Value::ComplexTensor(t) => tensor::complex_tensor_value_complex64(t, idx),
                    Value::Num(x) => C::from(*x),
                    Value::Complex(x, y) => C::new(*x, *y),
                    _ => unreachable!(),
                };
                assign(&mut a, i, j, x)?;
            }
        }
    }
    let mut scaling = Vec::new();
    if count == 4 {
        let scale: Vec<_> = a
            .iter()
            .map(|col| {
                let peak = col.values().map(|x| x.norm()).fold(0.0, f64::max);
                if peak == 0.0 {
                    1.0
                } else {
                    1.0 / peak.sqrt()
                }
            })
            .collect();
        for (j, col) in a.iter_mut().enumerate() {
            scaling.push(Column::from([(j, C::from(scale[j]))]));
            for (&i, x) in col.iter_mut() {
                *x = (*x * scale[i]) * scale[j];
            }
        }
    }
    let tol = if sparse {
        options.tolerance.unwrap_or(0.01)
    } else {
        (1.0 + 17f64.sqrt()) / 8.0
    };
    let Factors {
        order,
        lower,
        blocks,
    } = eliminate(a, tol, &runtime).await?;
    if count == 0 {
        return Ok(Value::output_list(vec![]));
    }
    let mut rows: Vec<_> = (0..n).collect();
    if count >= 3 {
        for (k, &i) in order.iter().enumerate() {
            rows[i] = k;
        }
    }
    let mut l = vec![Column::new(); n];
    for (j, col) in lower.into_iter().enumerate() {
        for (i, x) in col {
            if upper {
                l[rows[i]].insert(j, x.conj());
            } else {
                l[j].insert(rows[i], x);
            }
        }
    }
    let first = publish(l, sparse, single)?;
    if requested.is_none() {
        return Ok(first);
    }
    let mut out = vec![first];
    if count >= 2 {
        out.push(publish(blocks, sparse, single)?)
    }
    if count >= 3 {
        out.push(if options.vector.unwrap_or(false) {
            Value::Tensor(
                Tensor::new(order.iter().map(|&i| (i + 1) as f64).collect(), vec![n, 1])
                    .map_err(invalid)?,
            )
        } else {
            publish(
                order
                    .into_iter()
                    .map(|i| Column::from([(i, C::from(1.0))]))
                    .collect(),
                sparse,
                single,
            )?
        })
    }
    if count == 4 {
        out.push(publish(scaling, true, single)?)
    }
    Ok(Value::output_list(out))
}
