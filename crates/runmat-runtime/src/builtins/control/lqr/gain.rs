//! One in-place feedback-denominator solve for both allocation policies.

use super::{RiccatiApi, RiccatiIssue};
use crate::BuiltinResult;

/// Solve D*K=C in column-major caller-owned buffers. Partial pivoting avoids
/// constructing an inverse. Singularity is independent of memory policy;
/// the original-equation residual and stability checks certify the result.
pub(super) fn solve_in_place(
    denominator: &mut [f64],
    gain: &mut [f64],
    m: usize,
    n: usize,
    api: RiccatiApi,
    mut checkpoint: impl FnMut() -> BuiltinResult<()>,
) -> BuiltinResult<()> {
    if m == 0 || m.checked_mul(m) != Some(denominator.len()) || m.checked_mul(n) != Some(gain.len())
    {
        return Err(failed(api, "Riccati feedback dimensions are invalid"));
    }
    if denominator.iter().any(|value| !value.is_finite()) {
        return Err(failed(api, "Riccati feedback denominator is nonfinite"));
    }
    for k in 0..m {
        let mut pivot = k;
        for row in (k + 1)..m {
            checkpoint()?;
            if denominator[k * m + row].abs() > denominator[k * m + pivot].abs() {
                pivot = row;
            }
        }
        let diagonal = denominator[k * m + pivot];
        if !diagonal.is_finite() || diagonal == 0.0 {
            return Err(failed(api, "Riccati feedback denominator is singular"));
        }
        if pivot != k {
            for col in 0..m {
                checkpoint()?;
                denominator.swap(col * m + k, col * m + pivot);
            }
            for col in 0..n {
                checkpoint()?;
                gain.swap(col * m + k, col * m + pivot);
            }
        }
        for row in (k + 1)..m {
            let multiplier = denominator[k * m + row] / denominator[k * m + k];
            denominator[k * m + row] = 0.0;
            for col in (k + 1)..m {
                checkpoint()?;
                let prior = denominator[col * m + k];
                denominator[col * m + row] -= multiplier * prior;
            }
            for col in 0..n {
                checkpoint()?;
                let prior = gain[col * m + k];
                gain[col * m + row] -= multiplier * prior;
            }
        }
    }
    for row in (0..m).rev() {
        for col in 0..n {
            let mut value = gain[col * m + row];
            for k in (row + 1)..m {
                checkpoint()?;
                value -= denominator[k * m + row] * gain[col * m + k];
            }
            value /= denominator[row * m + row];
            if !value.is_finite() {
                return Err(failed(api, "Riccati feedback gain is nonfinite"));
            }
            gain[col * m + row] = value;
        }
    }
    checkpoint()
}

fn failed(api: RiccatiApi, message: &'static str) -> crate::RuntimeError {
    api.error(RiccatiIssue::SolverFailed, message)
}

#[cfg(test)]
mod tests;
