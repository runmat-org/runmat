//! Block 1-norm inverse estimation from a single complete orthogonal factor.
use super::least_norm::{dims, entries, output, workspace};
use crate::builtins::math::linalg::ops::sparse_factor::SparseCompleteQr;
use crate::{context::RuntimeContext, BuiltinResult, RuntimeError};
use num_complex::Complex64 as C;
use runmat_value::{SparseTensor, Value};

fn error(reason: impl std::fmt::Display) -> RuntimeError {
    crate::build_runtime_error(format!("condest: {reason}"))
        .with_builtin("condest")
        .with_identifier("RunMat:condest:InvalidInput")
        .build()
}
fn norm(x: &[C]) -> f64 {
    x.iter().map(|v| v.norm()).sum()
}
async fn solve(
    factor: &SparseCompleteQr<faer::c64>,
    runtime: &RuntimeContext,
    input: &[C],
    width: usize,
    adjoint: bool,
) -> BuiltinResult<Vec<C>> {
    let mut result = workspace(input.len(), 1).map_err(error)?;
    factor
        .solve_optional_with_output(
            input,
            width,
            adjoint,
            Some(runtime),
            |x| x,
            |i, x| {
                result[i] = x;
                Ok(())
            },
        )
        .await
        .map_err(error)?;
    Ok(result)
}

async fn estimate(
    a: &SparseTensor,
    runtime: &RuntimeContext,
    t: usize,
    norm_a: f64,
) -> BuiltinResult<(f64, Vec<C>)> {
    let n = a.rows;
    if n == 0 {
        return Ok((0., vec![]));
    }
    let factor = SparseCompleteQr::<faer::c64>::factor(a, runtime)
        .await
        .map_err(error)?;
    if factor.rank() < n {
        // Project coordinate vectors onto the null space with I - A^+ A.
        // A zero column yields a witness without a solve.
        for j in 0..n {
            let mut column = workspace(n, 1)?;
            for i in a.col_ptrs[j]..a.col_ptrs[j + 1] {
                let runmat_value::ComplexElement(r, s) = a
                    .complex_value_at(i)
                    .ok_or_else(|| error("missing coefficient"))?;
                column[a.row_indices[i]] = C::new(r, s);
            }
            let mut witness = solve(&factor, runtime, &column, 1, false).await?;
            witness[j] -= C::new(1., 0.);
            let length = norm(&witness);
            if length > 0.5 / n as f64 {
                for x in &mut witness {
                    *x /= length;
                }
                return Ok((f64::INFINITY, witness));
            }
        }
        return Err(error("could not extract a null vector"));
    }
    let width = t.min(n);
    let mut x = workspace(n, width)?;
    let mut visited = vec![false; n];
    // Begin with a uniform column and deterministic orthogonal sign patterns.
    for (j, col) in x.chunks_mut(n).enumerate() {
        for (i, z) in col.iter_mut().enumerate() {
            z.re = if width == n {
                if i == j {
                    1.
                } else {
                    0.
                }
            } else if (i & j).count_ones() % 2 == 0 {
                1. / n as f64
            } else {
                -1. / n as f64
            };
        }
    }
    let mut best = 0.;
    let mut witness = vec![];
    for iteration in 0..6 {
        let mut y = solve(&factor, runtime, &x, x.len() / n, false).await?;
        let previous = best;
        for col in y.chunks_mut(n) {
            let length = norm(col);
            if length > best {
                best = length;
                witness = col.iter().map(|z| *z / length).collect();
            }
            for z in col {
                let magnitude = z.norm();
                *z = if magnitude == 0. {
                    C::new(1., 0.)
                } else {
                    *z / magnitude
                };
            }
        }
        if width == n || (iteration > 0 && best <= previous) {
            break;
        }
        let z = solve(&factor, runtime, &y, y.len() / n, true).await?;
        let mut scores = vec![0f64; n];
        for (k, v) in z.iter().enumerate() {
            scores[k % n] = scores[k % n].max(v.norm());
        }
        let mut indices: Vec<_> = (0..n).filter(|&i| !visited[i]).collect();
        if indices.is_empty() {
            break;
        }
        indices.sort_by(|&i, &j| scores[j].total_cmp(&scores[i]));
        x.fill(C::default());
        x.truncate(n * width.min(indices.len()));
        for (j, &i) in indices.iter().take(width).enumerate() {
            x[i + n * j] = C::new(1., 0.);
            visited[i] = true;
        }
    }
    if witness.len() != n {
        return Err(error("inverse norm estimate failed"));
    }
    Ok((norm_a * best, witness))
}

#[runmat_macros::runtime_builtin(
    name = "condest",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::math::linalg::solve::condest"
)]
async fn condest_builtin(
    runtime: Option<RuntimeContext>,
    a: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    let count = crate::output_count::current_output_count().unwrap_or(1);
    if count > 2 || rest.len() > 1 {
        return Err(error("invalid argument count"));
    }
    crate::context::host_allocation::require_unbounded_workspace(
        runtime.as_ref(),
        "condest",
        "inverse norm estimation requires host storage",
    )?;
    let runtime = runtime
        .as_ref()
        .ok_or_else(|| error("missing execution context"))?;
    let t = if let Some(v) = rest.first() {
        let v = crate::gather_if_needed_async(v).await?;
        crate::builtins::common::tensor::scalar_f64_from_host_value(&v)
            .map_err(error)?
            .filter(|x| x.is_finite() && *x >= 1. && x.fract() == 0.)
            .ok_or_else(|| error("expected positive integer block size"))? as usize
    } else {
        2
    };
    let a = crate::gather_if_needed_async(&a).await?;
    let (n, m, single) = dims(&a).map_err(|_| error("expected floating point matrix"))?;
    if m != n {
        return Err(error("expected square matrix"));
    }
    let mut ptr = vec![0usize; n + 1];
    let mut indices = vec![];
    let mut data = vec![];
    let mut sums = vec![0.; n];
    let mut complex = false;
    entries(&a, n, |i, j, x| {
        sums[j] += x.norm();
        ptr[j + 1] += 1;
        indices.push(i);
        data.push((x.re, x.im));
        complex |= x.im != 0.;
    })
    .map_err(|_| error("expected finite coefficients"))?;
    for j in 0..n {
        ptr[j + 1] += ptr[j];
    }
    let matrix = SparseTensor::new_complex(n, n, ptr, indices, data).map_err(error)?;
    let (bound, v) = estimate(&matrix, runtime, t, sums.into_iter().fold(0., f64::max)).await?;
    let c = if single {
        output(vec![C::new(bound, 0.)], vec![1, 1], true, false)?
    } else {
        Value::Num(bound)
    };
    if count == 2 {
        Ok(Value::output_list(vec![
            c,
            output(v, vec![n, 1], single, complex)?,
        ]))
    } else {
        Ok(c)
    }
}
