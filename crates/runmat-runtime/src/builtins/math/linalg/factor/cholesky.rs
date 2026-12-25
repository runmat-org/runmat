//! Shared dense Cholesky kernel. Callers own value validation and triangle selection.

use num_complex::Complex64;

const EPS: f64 = 1.0e-12;

pub(super) struct CholeskyFactor {
    pub upper: Vec<Complex64>,
    pub info: usize,
}

#[derive(Debug, PartialEq, Eq)]
pub(super) enum CholeskyError {
    SizeOverflow,
    Allocation,
}

/// Factor a square Hermitian matrix supplied through borrowed indexed access.
///
/// The result is row-major upper triangular. A nonzero `info` identifies the
/// first failing leading minor, using one-based indexing. Empty input succeeds.
pub(super) fn factor_upper(
    order: usize,
    entry: impl Fn(usize, usize) -> Complex64,
) -> Result<CholeskyFactor, CholeskyError> {
    let len = order
        .checked_mul(order)
        .ok_or(CholeskyError::SizeOverflow)?;
    let mut upper = Vec::new();
    upper
        .try_reserve_exact(len)
        .map_err(|_| CholeskyError::Allocation)?;
    upper.resize(len, Complex64::new(0.0, 0.0));
    let mut info = 0;
    'columns: for j in 0..order {
        for i in 0..j {
            let a = entry(i, j);
            let b = entry(j, i);
            let scale = a.norm().max(b.norm()).max(1.0);
            let hermitian = (a - b.conj()).norm() <= EPS * scale;
            if !hermitian {
                info = j + 1;
                break 'columns;
            }
        }
        for i in 0..=j {
            let mut sum = entry(i, j);
            for k in 0..i {
                sum -= upper[k * order + i].conj() * upper[k * order + j];
            }
            if i == j {
                if !sum.re.is_finite()
                    || !sum.im.is_finite()
                    || sum.re <= 0.0
                    || sum.im.abs() > EPS * sum.re.abs().max(1.0)
                {
                    info = j + 1;
                    break 'columns;
                }
                upper[i * order + i] = Complex64::new(sum.re.sqrt(), 0.0);
            } else {
                let denominator = upper[i * order + i];
                // Earlier diagonal steps already proved this real pivot positive.
                // An absolute tolerance here rejects valid small-scale matrices.
                upper[i * order + j] = sum / denominator;
            }
        }
    }
    if info != 0 {
        for row in info.saturating_sub(1).min(order)..order {
            for col in row..order {
                upper[row * order + col] = Complex64::new(0.0, 0.0);
            }
        }
    }
    Ok(CholeskyFactor { upper, info })
}

#[cfg(test)]
mod tests;
