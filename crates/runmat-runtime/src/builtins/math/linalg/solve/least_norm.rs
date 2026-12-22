//! Minimum norm least squares via complete orthogonal decomposition.
//! The augmented rows for Tikhonov regularization add only one entry per column.
use crate::builtins::common::{
    tensor::scalar_f64_from_host_value,
    validation::{value_is_float, value_text_scalar_string},
};
use crate::builtins::math::linalg::ops::sparse_factor::SparseCompleteQr;
use crate::{context::RuntimeContext, BuiltinResult, RuntimeError};
use num_complex::Complex64 as C;
use runmat_value::{
    ComplexElement, ComplexStorage, ComplexTensor, NumericDType, NumericStorage, SparseTensor,
    Tensor, Value,
};

fn error(reason: impl std::fmt::Display) -> RuntimeError {
    crate::build_runtime_error(format!("lsqminnorm: {reason}"))
        .with_builtin("lsqminnorm")
        .with_identifier("RunMat:lsqminnorm:InvalidInput")
        .build()
}
#[derive(Default)]
struct Options {
    tol: Option<f64>,
    alpha: f64,
    warn: bool,
}
fn nonnegative(v: &Value) -> BuiltinResult<f64> {
    scalar_f64_from_host_value(v)
        .map_err(error)?
        .filter(|x| x.is_finite() && *x >= 0.)
        .ok_or_else(|| error("expected finite nonnegative scalar"))
}
fn options(args: &[Value]) -> BuiltinResult<Options> {
    let mut options = Options::default();
    let mut rest = args;
    if let Some(v) = rest.first() {
        if value_text_scalar_string(v).is_none() {
            if !matches!(v,Value::Tensor(t) if t.shape().contains(&0)) {
                options.tol = Some(nonnegative(v)?);
            }
            rest = &rest[1..];
        }
    }
    if let Some(key) = rest.first().and_then(value_text_scalar_string) {
        match key.to_ascii_lowercase().as_str() {
            "warn" | "nowarn" => {
                options.warn = key.eq_ignore_ascii_case("warn");
                rest = &rest[1..];
            }
            _ => {}
        }
    }
    if let [key, v] = rest {
        if value_text_scalar_string(key)
            .is_some_and(|s| s.eq_ignore_ascii_case("RegularizationFactor"))
        {
            options.alpha = nonnegative(v)?;
            return Ok(options);
        }
    }
    if !rest.is_empty() {
        return Err(error(
            "expected tolerance, rank warning mode or RegularizationFactor",
        ));
    }
    Ok(options)
}

pub(super) fn dims(v: &Value) -> BuiltinResult<(usize, usize, bool)> {
    if !value_is_float(v) {
        return Err(error("expected floating point matrices"));
    }
    match v {
        Value::SparseTensor(s) => {
            Ok((s.rows, s.cols, s.numeric_dtype() == Some(NumericDType::F32)))
        }
        Value::Tensor(t) if t.shape().len() == 2 => Ok((
            t.shape()[0],
            t.shape()[1],
            t.numeric_dtype() == NumericDType::F32,
        )),
        Value::ComplexTensor(t) if t.shape().len() == 2 => Ok((
            t.shape()[0],
            t.shape()[1],
            t.numeric_dtype() == NumericDType::F32,
        )),
        Value::Num(_) | Value::Complex(..) => Ok((1, 1, false)),
        _ => Err(error("expected a matrix")),
    }
}

pub(super) fn entries(
    v: &Value,
    m: usize,
    mut add: impl FnMut(usize, usize, C),
) -> BuiltinResult<()> {
    let mut store = |r, c, z: C| -> BuiltinResult<()> {
        if !z.is_finite() {
            return Err(error("nonfinite matrix entry"));
        }
        if z != C::default() {
            add(r, c, z);
        }
        Ok(())
    };
    match v {
        Value::SparseTensor(s) => {
            for (j, col) in s.col_ptrs.windows(2).enumerate() {
                for k in col[0]..col[1] {
                    let z = if let Some(ComplexElement(re, im)) = s.complex_value_at(k) {
                        C::new(re, im)
                    } else {
                        C::new(
                            s.numeric_value_at(k)
                                .ok_or_else(|| error("missing sparse entry"))?
                                .materialize_f64(),
                            0.,
                        )
                    };
                    store(s.row_indices[k], j, z)?;
                }
            }
        }
        Value::Tensor(t) => {
            for (k, re) in t.materialize_f64().into_iter().enumerate() {
                store(k % m, k / m, C::new(re, 0.))?;
            }
        }
        Value::ComplexTensor(t) => {
            for (k, (re, im)) in t.materialize_f64().into_iter().enumerate() {
                store(k % m, k / m, C::new(re, im))?;
            }
        }
        Value::Num(x) => store(0, 0, C::new(*x, 0.))?,
        Value::Complex(x, y) => store(0, 0, C::new(*x, *y))?,
        _ => return Err(error("expected numeric matrix")),
    }
    Ok(())
}
pub(super) fn workspace(r: usize, c: usize) -> BuiltinResult<Vec<C>> {
    let len = r
        .checked_mul(c)
        .ok_or_else(|| error("matrix size overflow"))?;
    let mut v = Vec::new();
    v.try_reserve_exact(len).map_err(error)?;
    v.resize(len, C::default());
    Ok(v)
}
pub(super) fn output(
    values: Vec<C>,
    shape: Vec<usize>,
    single: bool,
    complex: bool,
) -> BuiltinResult<Value> {
    if complex {
        let data = if single {
            ComplexStorage::F32(
                values
                    .into_iter()
                    .map(|z| (z.re as f32, z.im as f32))
                    .collect::<Vec<_>>()
                    .into(),
            )
        } else {
            ComplexStorage::F64(
                values
                    .into_iter()
                    .map(|z| (z.re, z.im))
                    .collect::<Vec<_>>()
                    .into(),
            )
        };
        ComplexTensor::from_complex_storage(data, shape)
            .map(Value::ComplexTensor)
            .map_err(error)
    } else {
        let data = if single {
            NumericStorage::F32(values.into_iter().map(|z| z.re as f32).collect())
        } else {
            NumericStorage::F64(values.into_iter().map(|z| z.re).collect())
        };
        Tensor::from_numeric_storage(data, shape)
            .map(Value::Tensor)
            .map_err(error)
    }
}

#[runmat_macros::runtime_builtin(
    name = "lsqminnorm",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::math::linalg::solve::least_norm"
)]
async fn lsqminnorm_builtin(
    runtime: Option<RuntimeContext>,
    a: Value,
    b: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    if rest.len() > 4 || crate::output_count::current_output_count().unwrap_or(1) > 1 {
        return Err(error("invalid argument count"));
    }
    crate::context::host_allocation::require_unbounded_workspace(
        runtime.as_ref(),
        "lsqminnorm",
        "least squares conversion requires workspace",
    )?;
    let runtime = runtime
        .as_ref()
        .ok_or_else(|| error("missing execution context"))?;
    let mut args = vec![];
    for v in rest.iter() {
        args.push(crate::gather_if_needed_async(v).await?);
    }
    let opts = options(&args)?;
    let a = crate::gather_if_needed_async(&a).await?;
    let b = crate::gather_if_needed_async(&b).await?;
    let (m, n, sa) = dims(&a)?;
    let (mb, k, sb) = dims(&b)?;
    if m != mb {
        return Err(error("row counts must agree"));
    }
    let single = sa || sb;
    let complex = [&a, &b].iter().any(|v| {
        matches!(v, Value::Complex(..) | Value::ComplexTensor(_))
            || matches!(v,Value::SparseTensor(s) if s.is_complex())
    });
    let mut result = workspace(n, k)?;
    if n == 0 || k == 0 || m == 0 {
        return output(result, vec![n, k], single, complex);
    }
    let rows = m
        .checked_add(if opts.alpha > 0. { n } else { 0 })
        .ok_or_else(|| error("matrix size overflow"))?;
    let mut rhs = workspace(rows, k)?;
    entries(&b, m, |i, j, x| rhs[i + j * rows] = x)?;
    let mut ptr = vec![0];
    let mut indices = vec![];
    let mut data = vec![];
    let finish_column =
        |j: usize, ptr: &mut Vec<usize>, indices: &mut Vec<usize>, data: &mut Vec<C>| {
            if opts.alpha > 0. {
                indices.push(m + j);
                data.push(C::new(opts.alpha, 0.));
            }
            ptr.push(indices.len());
        };
    entries(&a, m, |i, j, z| {
        while ptr.len() <= j {
            finish_column(ptr.len() - 1, &mut ptr, &mut indices, &mut data);
        }
        indices.push(i);
        data.push(z);
    })?;
    while ptr.len() <= n {
        finish_column(ptr.len() - 1, &mut ptr, &mut indices, &mut data);
    }
    macro_rules! solve {
        ($t:ty,$new:ident,$convert:expr,$read:expr,$write:expr) => {{
            let matrix = SparseTensor::$new(
                rows,
                n,
                ptr,
                indices,
                data.into_iter().map($convert).collect(),
            )
            .map_err(error)?;
            let factor =
                SparseCompleteQr::<$t>::factor_for_decomposition(&matrix, opts.tol, true, runtime)
                    .await
                    .map_err(error)?;
            if opts.warn && factor.rank() < rows.min(n) {
                crate::warning_store::push(
                    "MATLAB:rankDeficientMatrix",
                    &format!("Matrix is rank deficient. Rank = {}", factor.rank()),
                );
            }
            factor
                .solve_with_output(&rhs, k, runtime, $read, |i, v| {
                    result[i] = ($write)(v);
                    Ok(())
                })
                .await
                .map_err(error)?;
        }};
    }
    match (complex, single) {
        (true, true) => solve!(
            faer::c32,
            new_complex_f32,
            |x: C| (x.re as f32, x.im as f32),
            |x: C| faer::c32::new(x.re as f32, x.im as f32),
            |x: faer::c32| C::new(x.re as f64, x.im as f64)
        ),
        (true, false) => solve!(
            faer::c64,
            new_complex,
            |x: C| (x.re, x.im),
            |x: C| x,
            |x: C| x
        ),
        (false, true) => solve!(
            f32,
            new_f32,
            |x: C| x.re as f32,
            |x: C| x.re as f32,
            |x: f32| C::new(x as f64, 0.)
        ),
        (false, false) => solve!(f64, new, |x: C| x.re, |x: C| x.re, |x: f64| C::new(x, 0.)),
    }
    output(result, vec![n, k], single, complex)
}
