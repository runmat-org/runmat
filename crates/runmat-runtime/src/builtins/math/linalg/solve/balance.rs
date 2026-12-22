//! Similarity balancing with isolated eigenvalue permutation and radix-two scaling.
use super::least_norm::{dims, entries, output, workspace};
use crate::{context::RuntimeContext, BuiltinResult, RuntimeError};
use num_complex::Complex64 as C;
use runmat_value::Value;

fn error(reason: impl std::fmt::Display) -> RuntimeError {
    crate::build_runtime_error(format!("balance: {reason}"))
        .with_builtin("balance")
        .with_identifier("RunMat:balance:InvalidInput")
        .build()
}

fn swap(a: &mut [C], p: &mut [usize], i: usize, j: usize) {
    if i == j {
        return;
    }
    let n = p.len();
    for k in 0..n {
        a.swap(i + n * k, j + n * k);
    }
    for k in 0..n {
        a.swap(k + n * i, k + n * j);
    }
    p.swap(i, j);
}
fn isolate(a: &mut [C], p: &mut [usize]) -> std::ops::Range<usize> {
    let n = p.len();
    let mut active = 0..n;
    // Move isolated rows to the end, then isolated columns to the front.
    while active.len() > 1 {
        let Some(i) = active.clone().rev().find(|&i| {
            active
                .clone()
                .all(|j| i == j || a[i + n * j] == C::default())
        }) else {
            break;
        };
        active.end -= 1;
        swap(a, p, i, active.end);
    }
    while active.len() > 1 {
        let Some(j) = active.clone().find(|&j| {
            active
                .clone()
                .all(|i| i == j || a[i + n * j] == C::default())
        }) else {
            break;
        };
        swap(a, p, j, active.start);
        active.start += 1;
    }
    active
}

fn scale(
    a: &mut [C],
    d: &mut [f64],
    active: std::ops::Range<usize>,
    single: bool,
    runtime: Option<&RuntimeContext>,
) -> BuiltinResult<()> {
    let n = d.len();
    let limit = if single { f32::MAX as f64 } else { f64::MAX };
    let safe = |x: f64| x.is_finite() && x.abs() <= limit;
    while active.len() > 1 {
        let mut changed = false;
        for i in active.clone() {
            if runtime.is_some_and(RuntimeContext::is_cancelled) {
                return Err(error("cancelled"));
            }
            let (mut row, mut col) = (0f64, 0f64);
            for j in active.clone() {
                if i != j {
                    row = row.hypot(a[i + n * j].norm());
                    col = col.hypot(a[j + n * i].norm());
                }
            }
            if row == 0. || col == 0. || !row.is_finite() || !col.is_finite() {
                continue;
            }
            let exponent = ((row.log2() - col.log2()) * 0.5)
                .round()
                .clamp(-1022., 1022.) as i32;
            if exponent == 0 {
                continue;
            }
            let f = 2f64.powi(exponent);
            // Each accepted step must reduce the off-diagonal norms and
            // preserve the representable nonzeros, including isolated blocks.
            if row / f + col * f >= 0.95 * (row + col) || !safe(d[i] * f) || d[i] * f < 1. / limit {
                continue;
            }
            let valid = |x: C, mul: f64| {
                [x.re, x.im].into_iter().all(|v| {
                    v == 0.
                        || (safe(v * mul) && v * mul != 0. && (!single || (v * mul) as f32 != 0.))
                })
            };
            if !(0..n).all(|j| i == j || (valid(a[i + n * j], 1. / f) && valid(a[j + n * i], f))) {
                continue;
            }
            for j in 0..n {
                if i != j {
                    a[i + n * j] /= f;
                    a[j + n * i] *= f;
                }
            }
            d[i] *= f;
            changed = true;
        }
        if !changed {
            break;
        }
    }
    Ok(())
}

#[runmat_macros::runtime_builtin(
    name = "balance",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::math::linalg::solve::balance"
)]
async fn balance_builtin(
    runtime: Option<RuntimeContext>,
    a: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    let count = crate::output_count::current_output_count().unwrap_or(1);
    if count > 3 || rest.len() > 1 {
        return Err(error("invalid argument count"));
    }
    if let Some(v) = rest.first() {
        if !crate::builtins::common::validation::value_text_scalar_string(v)
            .is_some_and(|s| s.eq_ignore_ascii_case("noperm"))
        {
            return Err(error("expected noperm"));
        }
    }
    crate::context::host_allocation::require_unbounded_workspace(
        runtime.as_ref(),
        "balance",
        "matrix balancing requires host storage",
    )?;
    let a = crate::gather_if_needed_async(&a).await?;
    let (n, m, single) = dims(&a).map_err(|_| error("expected floating point matrix"))?;
    if m != n {
        return Err(error("expected square input"));
    }
    let complex = matches!(&a, Value::Complex(..) | Value::ComplexTensor(_))
        || matches!(&a,Value::SparseTensor(s) if s.is_complex());
    let mut b = workspace(n, n).map_err(error)?;
    entries(&a, n, |i, j, x| b[i + n * j] = x).map_err(|_| error("expected finite values"))?;
    let mut p: Vec<_> = (0..n).collect();
    let mut d = vec![1.; n];
    let active = if rest.is_empty() {
        isolate(&mut b, &mut p)
    } else {
        0..n
    };
    scale(&mut b, &mut d, active, single, runtime.as_ref())?;
    let b = output(b, vec![n, n], single, complex).map_err(error)?;
    if count <= 1 {
        return Ok(b);
    }
    if count == 2 {
        let mut t = workspace(n, n).map_err(error)?;
        for (j, &i) in p.iter().enumerate() {
            t[i + n * j] = C::new(d[j], 0.);
        }
        return Ok(Value::output_list(vec![
            output(t, vec![n, n], single, false).map_err(error)?,
            b,
        ]));
    }
    let mut s = workspace(n, 1).map_err(error)?;
    let mut inverse = workspace(n, 1).map_err(error)?;
    for (j, &i) in p.iter().enumerate() {
        s[i] = C::new(d[j], 0.);
        inverse[i] = C::new((j + 1) as f64, 0.);
    }
    Ok(Value::output_list(vec![
        output(s, vec![n, 1], single, false).map_err(error)?,
        output(inverse, vec![n, 1], false, false).map_err(error)?,
        b,
    ]))
}
