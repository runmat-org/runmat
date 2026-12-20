use super::*;
use crate::builtins::common::validation::value_is_float;
fn invalid(detail: &str) -> RuntimeError {
    build_runtime_error(format!("normest: {detail}"))
        .with_builtin("normest")
        .with_identifier("RunMat:normest:InvalidInput")
        .build()
}

#[runtime_builtin(
    name = "normest",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::math::linalg::solve::norm::estimate"
)]
async fn normest_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    a: Value,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    let outputs = crate::output_count::current_output_count().unwrap_or(1);
    if args.len() > 1 || outputs > 2 {
        return Err(invalid(
            "expected a matrix, optional tolerance and at most two outputs",
        ));
    }
    let tol = match args.get(0) {
        None => 1e-6,
        Some(x) => tensor::scalar_f64_from_host_value(x)
            .map_err(|_| invalid("invalid tolerance"))?
            .filter(|x| x.is_finite() && *x > 0.)
            .ok_or_else(|| invalid("expected positive finite tolerance"))?,
    };
    crate::context::host_allocation::require_unbounded_workspace(
        runtime.as_ref(),
        "normest",
        "power iteration requires host vectors",
    )?;
    let a = crate::gather_if_needed_async(&a).await?;
    if !value_is_float(&a) {
        return Err(invalid("expected a floating-point matrix"));
    }
    let (rows, cols, single) = match &a {
        Value::SparseTensor(s) => (s.rows, s.cols, s.numeric_dtype() == Some(NumericDType::F32)),
        Value::Tensor(t) if t.shape().len() == 2 => (
            t.shape()[0],
            t.shape()[1],
            t.numeric_dtype() == NumericDType::F32,
        ),
        Value::ComplexTensor(t) if t.shape().len() == 2 => (
            t.shape()[0],
            t.shape()[1],
            t.numeric_dtype() == NumericDType::F32,
        ),
        Value::Num(_) | Value::Complex(..) => (1, 1, false),
        _ => return Err(invalid("expected a two-dimensional matrix")),
    };
    let (estimate, count) = match &a {
        Value::SparseTensor(s) => iterate(rows, cols, tol, |visit| {
            for (j, w) in s.col_ptrs.windows(2).enumerate() {
                for k in w[0]..w[1] {
                    let z = if let Some(runmat_value::ComplexElement(r, i)) = s.complex_value_at(k)
                    {
                        Complex64::new(r, i)
                    } else {
                        Complex64::new(s.numeric_value_at(k).unwrap().materialize_f64(), 0.)
                    };
                    visit(s.row_indices[k], j, z);
                }
            }
        }),
        Value::Tensor(t) => {
            let data = tensor::tensor_values_f64_cow(t);
            iterate(rows, cols, tol, |visit| {
                for (k, &x) in data.iter().enumerate() {
                    visit(k % rows, k / rows, Complex64::new(x, 0.))
                }
            })
        }
        Value::ComplexTensor(t) => {
            let data = t.materialize_f64();
            iterate(rows, cols, tol, |visit| {
                for (k, &(r, i)) in data.iter().enumerate() {
                    visit(k % rows, k / rows, Complex64::new(r, i))
                }
            })
        }
        Value::Num(x) => Ok((x.abs(), usize::from(*x != 0.))),
        Value::Complex(x, y) => Ok((x.hypot(*y), usize::from(*x != 0. || *y != 0.))),
        _ => unreachable!(),
    }?;
    let result = norm_host_output(estimate, single)?;
    Ok(if outputs == 2 {
        Value::output_list(vec![result, Value::Num(count as f64)])
    } else {
        result
    })
}

// Visit stored entries for both products without building A'*A or expanding CSC.
fn iterate(
    rows: usize,
    cols: usize,
    tol: f64,
    each: impl Fn(&mut dyn FnMut(usize, usize, Complex64)),
) -> BuiltinResult<(f64, usize)> {
    let mut scale = 0_f64;
    let mut pivot = 0;
    let mut finite = true;
    each(&mut |_, j, z| {
        let size = z.re.abs().max(z.im.abs());
        finite &= z.re.is_finite() && z.im.is_finite();
        if size > scale {
            scale = size;
            pivot = j;
        }
    });
    if !finite {
        return Err(invalid("expected finite matrix entries"));
    }
    if scale == 0. {
        return Ok((0., 0));
    }
    let mut x = Vec::new();
    let mut y = Vec::new();
    x.try_reserve_exact(cols)
        .map_err(|_| invalid("column workspace too large"))?;
    y.try_reserve_exact(rows)
        .map_err(|_| invalid("row workspace too large"))?;
    y.resize(rows, Complex64::default());
    // A deterministic varied start avoids the constant null vector of difference matrices.
    let mut seed = 0x54a3_9c71_u32;
    x.resize_with(cols, || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        Complex64::new(seed as f64 / u32::MAX as f64 - 0.5, 0.)
    });
    let norm = |v: &[Complex64]| v.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
    let mut last = 0.;
    for k in 1..=1000 {
        let nx = norm(&x);
        if nx == 0. {
            x[pivot] = Complex64::new(1., 0.)
        } else {
            for z in &mut x {
                *z /= nx
            }
        }
        y.fill(Complex64::default());
        each(&mut |i, j, z| y[i] += (z / scale) * x[j]);
        let estimate = norm(&y);
        if estimate > 0. && (estimate - last).abs() <= tol * estimate && k > 1 {
            return Ok((estimate * scale, k));
        }
        last = estimate;
        x.fill(Complex64::default());
        each(&mut |i, j, z| x[j] += (z.conj() / scale) * y[i]);
    }
    Err(invalid("power iteration did not converge in 1000 steps"))
}
