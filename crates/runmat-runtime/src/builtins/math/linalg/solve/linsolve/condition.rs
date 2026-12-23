//! Reciprocal 1-norm condition of a real square solve from retained factors.
//! The provider owns its QR/Cholesky result; this host adapter only consumes
//! borrowed, explicitly downloaded factors when the condition is requested.

use crate::builtins::common::{
    linalg::one_norm::{binary_lu_scale, reciprocal_one_norm_from_solves},
    tensor,
};
use crate::BuiltinResult;
use nalgebra::DVector;
use runmat_value::{NumericDType, Tensor};

pub enum ProviderSquareFactor<'a> {
    Qr { q: &'a Tensor, r: &'a Tensor },
    Cholesky { r: &'a Tensor },
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum FactorConditionState {
    Nonsingular,
    Singular,
}

/// Evaluate the same bounded inverse-1-norm estimator used by the LU host
/// route without recomputing a factorization, SVD, or full inverse.
pub fn square_factor_rcond_for_provider(
    effective_matrix: &Tensor,
    factor: ProviderSquareFactor<'_>,
) -> BuiltinResult<f64> {
    let order = effective_matrix.rows();
    validate_square(effective_matrix, order)?;
    if order == 0 {
        return Ok(f64::INFINITY);
    }
    let matrix = tensor::tensor_values_f64_cow(effective_matrix);
    if matrix.iter().any(|value| !value.is_finite()) {
        return Err(invalid_factor("nonfinite coefficient matrix"));
    }
    // Retained factors describe A, while the inverse-norm iteration should
    // operate on A / scale. This avoids overflowing finite column sums (and
    // overflowing inverse solves for very small A) without refactoring or
    // materializing a second matrix. A binary scale also preserves components
    // near unity that an arbitrary maximum could round differently.
    let maximum = matrix.iter().copied().map(f64::abs).fold(0.0_f64, f64::max);
    let scale = binary_lu_scale(maximum).unwrap_or(1.0);
    let matrix_norm = matrix
        .chunks_exact(order)
        .map(|column| column.iter().map(|value| value.abs() / scale).sum::<f64>())
        .fold(0.0_f64, f64::max);
    match factor {
        ProviderSquareFactor::Qr { q, r } => {
            validate_square(q, order)?;
            validate_square(r, order)?;
            let q = tensor::tensor_values_f64_cow(q);
            let r = tensor::tensor_values_f64_cow(r);
            if validate_factor(&q, &r, order)? == FactorConditionState::Singular {
                return Ok(0.0);
            }
            Ok(reciprocal_one_norm_from_solves(
                order,
                matrix_norm,
                |rhs| {
                    let projected = multiply_transposed(&q, rhs, order)?;
                    solve_upper(&r, &projected, order, scale)
                },
                |rhs| {
                    let projected = solve_upper_transposed(&r, rhs, order, scale)?;
                    multiply(&q, &projected, order)
                },
            ))
        }
        ProviderSquareFactor::Cholesky { r } => {
            validate_square(r, order)?;
            let r = tensor::tensor_values_f64_cow(r);
            if validate_upper(&r, order)? == FactorConditionState::Singular {
                return Ok(0.0);
            }
            let factor_scale = scale.sqrt();
            Ok(reciprocal_one_norm_from_solves(
                order,
                matrix_norm,
                |rhs| {
                    let projected = solve_upper_transposed(&r, rhs, order, factor_scale)?;
                    solve_upper(&r, &projected, order, factor_scale)
                },
                |rhs| {
                    let projected = solve_upper_transposed(&r, rhs, order, factor_scale)?;
                    solve_upper(&r, &projected, order, factor_scale)
                },
            ))
        }
    }
}

fn invalid_factor(message: &'static str) -> crate::RuntimeError {
    super::builtin_error(format!(
        "linsolve: invalid retained square factor ({message})"
    ))
}

fn validate_square(tensor: &Tensor, order: usize) -> BuiltinResult<()> {
    let expected_len = order
        .checked_mul(order)
        .ok_or_else(|| invalid_factor("shape exceeds addressable storage"))?;
    if tensor.shape().len() > 2
        || tensor.rows() != order
        || tensor.cols() != order
        || tensor.len() != expected_len
        || !matches!(
            tensor.numeric_dtype(),
            NumericDType::F32 | NumericDType::F64
        )
    {
        return Err(invalid_factor("shape or class"));
    }
    Ok(())
}

fn validate_factor(q: &[f64], r: &[f64], order: usize) -> BuiltinResult<FactorConditionState> {
    if q.iter().any(|value| !value.is_finite()) {
        return Err(invalid_factor("nonfinite QR factor"));
    }
    validate_upper(r, order)
}

fn validate_upper(r: &[f64], order: usize) -> BuiltinResult<FactorConditionState> {
    if r.len() != order * order || r.iter().any(|value| !value.is_finite()) {
        return Err(invalid_factor("nonfinite or malformed triangular factor"));
    }
    if (0..order).any(|index| r[index + index * order] == 0.0) {
        return Ok(FactorConditionState::Singular);
    }
    Ok(FactorConditionState::Nonsingular)
}

fn multiply(matrix: &[f64], rhs: &DVector<f64>, order: usize) -> Option<DVector<f64>> {
    let mut result = DVector::<f64>::zeros(order);
    for column in 0..order {
        for row in 0..order {
            result[row] += matrix[row + column * order] * rhs[column];
        }
    }
    result
        .iter()
        .all(|value| value.is_finite())
        .then_some(result)
}

fn multiply_transposed(matrix: &[f64], rhs: &DVector<f64>, order: usize) -> Option<DVector<f64>> {
    let mut result = DVector::<f64>::zeros(order);
    for column in 0..order {
        for row in 0..order {
            result[column] += matrix[row + column * order] * rhs[row];
        }
    }
    result
        .iter()
        .all(|value| value.is_finite())
        .then_some(result)
}

fn solve_upper(
    r: &[f64],
    rhs: &DVector<f64>,
    order: usize,
    factor_scale: f64,
) -> Option<DVector<f64>> {
    let mut result = rhs.clone();
    for row in (0..order).rev() {
        let mut value = result[row];
        for column in row + 1..order {
            value -= (r[row + column * order] / factor_scale) * result[column];
        }
        result[row] = value / (r[row + row * order] / factor_scale);
    }
    result
        .iter()
        .all(|value| value.is_finite())
        .then_some(result)
}

fn solve_upper_transposed(
    r: &[f64],
    rhs: &DVector<f64>,
    order: usize,
    factor_scale: f64,
) -> Option<DVector<f64>> {
    let mut result = rhs.clone();
    for row in 0..order {
        let mut value = result[row];
        for column in 0..row {
            value -= (r[column + row * order] / factor_scale) * result[column];
        }
        result[row] = value / (r[row + row * order] / factor_scale);
    }
    result
        .iter()
        .all(|value| value.is_finite())
        .then_some(result)
}

#[cfg(test)]
mod tests;
