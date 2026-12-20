//! Selected singular triplets. Use the thin factorization for small problems.
use super::*;
use crate::builtins::common::validation::{value_is_float, value_text_scalar_string};
fn invalid(detail: impl std::fmt::Display) -> RuntimeError {
    build_runtime_error(format!("svds: {detail}"))
        .with_identifier("RunMat:svds:InvalidInput")
        .build()
}
#[runtime_builtin(
    name = "svds",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::math::linalg::factor::svd::selected"
)]
async fn svds_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    value: Value,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    let count = crate::output_count::current_output_count().unwrap_or(1);
    if count > 4 || args.len() > 2 {
        return Err(invalid(
            "expected A, optional k and a selection with up to four outputs",
        ));
    }
    crate::context::host_allocation::require_unbounded_workspace(
        runtime.as_ref(),
        "svds",
        "thin factorization requires host storage",
    )?;
    let k = match args.get(0) {
        None => 6,
        Some(v) => {
            if let Some(i) = tensor::scalar_integer_value(v) {
                i.try_to_usize().ok_or_else(|| invalid("invalid count"))?
            } else {
                let x = tensor::scalar_f64_from_host_value(v)
                    .map_err(invalid)?
                    .ok_or_else(|| invalid("expected scalar k"))?;
                if !x.is_finite() || x.fract() != 0. || x < 0. || x >= usize::MAX as f64 {
                    return Err(invalid("expected nonnegative integer k"));
                }
                x as usize
            }
        }
    };
    let smallest = match args.get(1) {
        None => false,
        Some(v) => match value_text_scalar_string(v)
            .map(|s| s.to_ascii_lowercase())
            .as_deref()
        {
            Some("largest") => false,
            Some("smallest") => true,
            _ => return Err(invalid("expected largest or smallest")),
        },
    };
    if !value_is_float(&value) {
        return Err(invalid("expected floating point matrix"));
    }
    let value = if let Value::SparseTensor(s) = value {
        if s.rows.checked_mul(s.cols).is_none_or(|n| n > 4_194_304)
            || s.rows.max(s.cols) > 4_194_304
        {
            if !smallest && !s.is_complex() {
                return largest_sparse(&s, k, count, runtime.as_ref());
            }
            return Err(invalid(
                "sparse matrix exceeds the 4194304-element host factorization limit",
            ));
        }
        if s.is_complex() {
            Value::ComplexTensor(s.to_dense_complex().map_err(invalid)?)
        } else {
            Value::Tensor(s.to_dense().map_err(invalid)?)
        }
    } else {
        value
    };
    match value_to_numeric_matrix(value).await? {
        NumericMatrix::Real(m) => selected(m, k, smallest, count, matrix_real_to_value),
        NumericMatrix::Complex(m) => selected(m, k, smallest, count, matrix_complex_to_value),
    }
}
pub(super) fn selected<T: nalgebra::ComplexField<RealField = f64> + Copy>(
    matrix: DMatrix<T>,
    k: usize,
    smallest: bool,
    count: usize,
    convert: fn(&DMatrix<T>) -> BuiltinResult<Value>,
) -> BuiltinResult<Value> {
    if matrix.iter().any(|v| !(*v).modulus().is_finite()) {
        return Err(invalid("input must be finite"));
    }
    let (mut u, mut values, mut v) = factorize(matrix)?;
    ensure_descending(&mut u, &mut values, &mut v);
    let k = k.min(values.len());
    let start = if smallest { values.len() - k } else { 0 };
    let diag = &values.as_slice()[start..start + k];
    if count <= 1 {
        return singular_vector_value(diag);
    }
    outputs(
        &u.columns(start, k).into_owned(),
        diag,
        &v.columns(start, k).into_owned(),
        count,
        convert,
    )
}
fn outputs<T: nalgebra::ComplexField<RealField = f64> + Copy>(
    u: &DMatrix<T>,
    diag: &[f64],
    v: &DMatrix<T>,
    count: usize,
    convert: fn(&DMatrix<T>) -> BuiltinResult<Value>,
) -> BuiltinResult<Value> {
    if count <= 1 {
        return singular_vector_value(diag);
    }
    let k = diag.len();
    let mut outputs = vec![convert(u)?, diag_matrix_value(diag, k, k)?];
    if count >= 3 {
        outputs.push(convert(v)?)
    }
    if count == 4 {
        outputs.push(Value::Num(0.))
    }
    Ok(Value::output_list(outputs))
}

// Block orthogonal iteration. Only the two thin bases and the projected
// matrix are dense. Check both singular equations before returning a result.
pub(super) fn largest_sparse(
    a: &runmat_value::SparseTensor,
    k: usize,
    count: usize,
    runtime: Option<&crate::context::RuntimeContext>,
) -> BuiltinResult<Value> {
    let (m, n) = (a.rows, a.cols);
    let k = k.min(m.min(n));
    let width = if k == 0 {
        0
    } else {
        k.saturating_add(8).min(m.min(n))
    };
    if m.checked_add(n)
        .and_then(|d| d.checked_mul(width))
        .is_none_or(|d| d > 8_388_608)
    {
        return Err(invalid("requested subspace exceeds host workspace limit"));
    }
    let mut data = Vec::with_capacity(a.row_indices.len());
    let mut scale = 0_f64;
    for i in 0..a.row_indices.len() {
        let x = a
            .numeric_value_at(i)
            .ok_or_else(|| invalid("expected real values"))?
            .materialize_f64();
        if !x.is_finite() {
            return Err(invalid("input must be finite"));
        }
        scale = scale.max(x.abs());
        data.push(x);
    }
    if scale == 0. || k == 0 {
        return outputs(
            &DMatrix::identity(m, k),
            &vec![0.; k],
            &DMatrix::identity(n, k),
            count,
            matrix_real_to_value,
        );
    }
    for x in &mut data {
        *x /= scale;
    }
    let apply = |q: &DMatrix<f64>, transpose: bool| {
        let mut out = DMatrix::<f64>::zeros(if transpose { n } else { m }, q.ncols());
        for j in 0..n {
            for i in a.col_ptrs[j]..a.col_ptrs[j + 1] {
                let row = a.row_indices[i];
                let (dst, src) = if transpose { (j, row) } else { (row, j) };
                for c in 0..q.ncols() {
                    out[(dst, c)] += data[i] * q[(src, c)];
                }
            }
        }
        out
    };
    // Use a private reproducible starting basis without consuming session RNG.
    let mut seed = 0x4231_ac75_31aa_9341u64;
    let mut v = DMatrix::from_fn(n, width, |_, _| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        ((seed >> 11) as f64) * 2.0_f64.powi(-53) - 0.5
    })
    .qr()
    .q();
    for _ in 0..300 {
        if runtime.is_some_and(crate::context::RuntimeContext::is_cancelled) {
            return Err(invalid("iteration cancelled"));
        }
        let av = apply(&v, false);
        let u = av.clone().qr().q();
        let atu = apply(&u, true);
        let (left, s, right) = factorize(u.transpose() * &av)?;
        let left = left.columns(0, k);
        let right = right.columns(0, k);
        let x = &u * left;
        let y = &v * right;
        let d = DMatrix::from_diagonal(&s.rows(0, k));
        if (&av * right - &x * &d)
            .norm()
            .max((&atu * left - &y * &d).norm())
            <= 1e-11 * s[0].max(1.)
        {
            let values = s.iter().take(k).map(|x| x * scale).collect::<Vec<_>>();
            return outputs(&x, &values, &y, count, matrix_real_to_value);
        }
        v = atu.qr().q();
    }
    Err(build_runtime_error(
        "svds: sparse singular triplets failed the residual check after 300 iterations",
    )
    .with_identifier("RunMat:svds:NoConvergence")
    .build())
}
