use super::*;
use crate::builtins::common::linalg::{parse_tolerance_arg, svd_default_tolerance};
use crate::gather_if_needed_async;

const EXPM: SchurContext = SchurContext {
    name: "expm",
    invalid_identifier: "RunMat:expm:InvalidInput",
    argument_identifier: "RunMat:expm:InvalidArgument",
    numerical_identifier: "RunMat:expm:Numerical",
};
const SQRTM: SchurContext = SchurContext {
    name: "sqrtm",
    invalid_identifier: "RunMat:sqrtm:InvalidInput",
    argument_identifier: "RunMat:sqrtm:InvalidArgument",
    numerical_identifier: "RunMat:sqrtm:Numerical",
};
const ORTH: SchurContext = SchurContext {
    name: "orth",
    invalid_identifier: "RunMat:orth:InvalidInput",
    argument_identifier: "RunMat:orth:InvalidArgument",
    numerical_identifier: "RunMat:orth:Numerical",
};

#[runtime_builtin(
    name = "expm",
    binding_variant = "default",
    builtin_path = "crate::builtins::math::linalg::factor::schur::functions"
)]
pub(super) async fn expm_builtin(value: Value) -> BuiltinResult<Value> {
    let value = gather_if_needed_async(&value).await?;
    let dtype = precision(&value, EXPM)?;
    if matches!(value, Value::Complex(..) | Value::ComplexTensor(_)) {
        let a = complex_matrix(value, EXPM)?;
        return complex_value(&if a.is_empty() { a } else { a.exp() }, dtype, EXPM);
    }
    let a = real_matrix(value, EXPM)?;
    real_value(&if a.is_empty() { a } else { a.exp() }, dtype, EXPM)
}

// Solve R^2 = T in increasing superdiagonal order. Each entry then
// depends only on already computed entries closer to the diagonal.
fn triangular_root(mut t: DMatrix<Complex64>) -> BuiltinResult<DMatrix<Complex64>> {
    let n = t.nrows();
    for i in 0..n {
        let z = t[(i, i)];
        t[(i, i)] = if z.im == 0. && z.re < 0. {
            Complex64::new(0., (-z.re).sqrt())
        } else {
            z.sqrt()
        };
    }
    for gap in 1..n {
        for i in 0..n - gap {
            let j = i + gap;
            let mut rhs = t[(i, j)];
            for k in i + 1..j {
                rhs -= t[(i, k)] * t[(k, j)];
            }
            if rhs != Complex64::default() {
                let divisor = t[(i, i)] + t[(j, j)];
                if divisor == Complex64::default() {
                    return Err(failure(SQRTM, "singular triangular square root equation"));
                }
                t[(i, j)] = rhs / divisor;
            } else {
                t[(i, j)] = rhs;
            }
        }
    }
    Ok(t)
}

#[runtime_builtin(
    name = "sqrtm",
    binding_variant = "default",
    builtin_path = "crate::builtins::math::linalg::factor::schur::functions"
)]
pub(super) async fn sqrtm_builtin(value: Value) -> BuiltinResult<Value> {
    let value = gather_if_needed_async(&value).await?;
    let dtype = precision(&value, SQRTM)?;
    let real = !matches!(value, Value::Complex(..) | Value::ComplexTensor(_));
    let a = complex_matrix(value, SQRTM)?;
    let x = if a.is_empty() {
        a
    } else {
        let SchurForm::Complex {
            vectors,
            triangular,
        } = SchurForm::complex(a).map_err(|e| failure(SQRTM, e))?
        else {
            unreachable!()
        };
        &vectors * triangular_root(triangular)? * vectors.adjoint()
    };
    let limit = 32. * f64::EPSILON * x.iter().map(|z| z.re.abs()).fold(0., f64::max);
    if real
        && x.iter()
            .all(|z| z.im.abs() <= limit && (z.re != 0. || z.im == 0.))
    {
        real_value(&x.map(|z| z.re), dtype, SQRTM)
    } else {
        complex_value(&x, dtype, SQRTM)
    }
}

#[runtime_builtin(
    name = "orth",
    binding_variant = "default",
    builtin_path = "crate::builtins::math::linalg::factor::schur::functions"
)]
pub(super) async fn orth_builtin(
    value: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    let tol = parse_tolerance_arg("orth", rest.view()).map_err(|e| invalid_argument(ORTH, e))?;
    let value = gather_if_needed_async(&value).await?;
    let dtype = precision(&value, ORTH)?;
    let real = !matches!(value, Value::Complex(..) | Value::ComplexTensor(_));
    let a = match value {
        Value::Tensor(t) if t.shape().len() <= 2 => {
            DMatrix::from_column_slice(t.rows(), t.cols(), &t.materialize_f64())
                .map(|x| Complex64::new(x, 0.))
        }
        Value::ComplexTensor(t) if t.shape().len() <= 2 => DMatrix::from_iterator(
            t.rows(),
            t.cols(),
            t.materialize_f64()
                .iter()
                .map(|&(r, i)| Complex64::new(r, i)),
        ),
        v => complex_matrix(v, ORTH)?,
    };
    if a.iter().any(|z| !z.re.is_finite() || !z.im.is_finite()) {
        return Err(invalid(ORTH, "matrix coefficients must be finite"));
    }
    let (m, n) = a.shape();
    let q = if a.is_empty() {
        DMatrix::zeros(m, 0)
    } else {
        let svd = nalgebra::linalg::SVD::try_new(
            a,
            true,
            false,
            f64::EPSILON,
            1000usize.saturating_mul(m.max(n)),
        )
        .ok_or_else(|| failure(ORTH, "SVD did not converge"))?;
        let s = svd.singular_values.as_slice();
        let cutoff = tol.unwrap_or_else(|| {
            if dtype == NumericDType::F32 {
                let max = s[0] as f32;
                m.max(n) as f64 * (max.next_up() - max) as f64
            } else {
                svd_default_tolerance(s, m, n)
            }
        });
        let rank = s.iter().take_while(|&&x| x > cutoff).count();
        svd.u
            .ok_or_else(|| failure(ORTH, "missing left singular vectors"))?
            .columns(0, rank)
            .into_owned()
    };
    if real {
        real_value(&q.map(|z| z.re), dtype, ORTH)
    } else {
        complex_value(&q, dtype, ORTH)
    }
}
