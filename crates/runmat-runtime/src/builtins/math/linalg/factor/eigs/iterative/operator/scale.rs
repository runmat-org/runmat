//! Infinity norms of the original pencil at the selected solve precision.
use super::{
    BuiltinResult, Coefficient, Inverse, LinearOperator, Operator, PencilNorms, Scalar, Work,
};
use crate::builtins::math::linalg::ops::linear_operator::{SourceScalar, TypedLinearOperator};
use num_complex::Complex64;

impl<T: Scalar> Operator<'_, T> {
    pub async fn original_pencil_norms(
        &self,
        rows: &mut [Complex64],
        work: &mut Work<'_>,
    ) -> BuiltinResult<Option<PencilNorms>> {
        let Coefficient::Matrix(a) = &self.coefficient else {
            return Ok(None);
        };
        // A supplied Cholesky factor is not the original B. Verify its
        // action without materializing the product R'*R just for a norm.
        if matches!(&self.inverse, Inverse::Cholesky(_)) {
            return Ok(None);
        }
        let native_magnitude =
            |value| T::native(value).map_or(f64::INFINITY, |value| value.complex().norm());
        let a = norm_inf(a, rows, native_magnitude, work).await?;
        let b = match &self.b {
            Some(b) => norm_inf(b, rows, native_magnitude, work).await?,
            None => 1.0,
        };
        work.flush().await?;
        Ok((a.is_finite() && b.is_finite()).then_some(PencilNorms { a, b }))
    }
}

async fn norm_inf(
    matrix: &LinearOperator<'_>,
    rows: &mut [Complex64],
    magnitude: fn(Complex64) -> f64,
    work: &mut Work<'_>,
) -> BuiltinResult<f64> {
    match matrix {
        LinearOperator::RealF32(view) => norm_inf_typed(view, rows, magnitude, work).await,
        LinearOperator::RealF64(view) => norm_inf_typed(view, rows, magnitude, work).await,
        LinearOperator::ComplexF32(view) => norm_inf_typed(view, rows, magnitude, work).await,
        LinearOperator::ComplexF64(view) => norm_inf_typed(view, rows, magnitude, work).await,
    }
}

async fn norm_inf_typed<S: SourceScalar>(
    source: &TypedLinearOperator<'_, S>,
    rows: &mut [Complex64],
    magnitude: fn(Complex64) -> f64,
    work: &mut Work<'_>,
) -> BuiltinResult<f64> {
    for row in rows.iter_mut() {
        row.re = 0.0;
        work.tick().await?;
    }
    match source {
        TypedLinearOperator::Scalar(value) => return Ok(magnitude(value.complex())),
        TypedLinearOperator::Dense(matrix) => {
            for column in matrix.as_slice().chunks_exact(source.rows()) {
                for (sum, &value) in rows.iter_mut().zip(column) {
                    sum.re += magnitude(value.complex());
                    work.tick().await?;
                }
            }
        }
        TypedLinearOperator::Sparse(matrix) => {
            for column in 0..matrix.cols() {
                let (indices, values) = matrix.column(column);
                for (&row, &value) in indices.iter().zip(values) {
                    rows[row].re += magnitude(value.complex());
                    work.tick().await?;
                }
                work.tick().await?;
            }
        }
    }
    let mut largest = 0.0_f64;
    for sum in rows {
        if !sum.re.is_finite() {
            return Ok(f64::INFINITY);
        }
        largest = largest.max(sum.re);
        work.tick().await?;
    }
    Ok(largest)
}
