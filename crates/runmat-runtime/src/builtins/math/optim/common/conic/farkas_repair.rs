//! Exact repair of a numerical Farkas (primal infeasibility) certificate.
//!
//! The backend reports infeasibility of `A x + s = b, s in K` with a dual
//! vector `z` satisfying `A' z ≈ 0`, `b' z < 0`, `z in K*` only to floating
//! point accuracy. Rounding each component to a nearby rational fails as soon
//! as the certificate combines several rows with unequal weights (for example
//! `x1 + x2 = 3` with `0 <= x <= 1`). This module keeps the numerical support
//! of `z` on zero and nonnegative rows and solves `A_S' y = 0`, `b_S' y = -1`
//! exactly over the rationals, fixing any free coordinates at their rounded
//! numerical values. The result is only a proposal: the caller runs the same
//! full exact check (cone membership, `A' y = 0`, `b' y < 0`, original
//! domain) on it as on every other candidate.
use super::super::ScalarCooperation;
use super::{dimension, Model};
use crate::BuiltinResult;
use clarabel::solver::SupportedConeT;
use num_rational::{BigRational, Ratio};
use num_traits::{One, Signed, Zero};

/// Larger supports are left to the ordinary component recovery: exact
/// elimination is cubic in the support size.
const MAX_SUPPORT: usize = 512;
/// Relative magnitude below which a certificate entry is treated as zero.
const SUPPORT_TOLERANCE: f64 = 1e-8;

pub(super) async fn propose(
    model: &Model<'_>,
    z: &[f64],
    cooperation: &mut ScalarCooperation,
) -> BuiltinResult<Option<Vec<BigRational>>> {
    let m = model.b.len();
    if z.len() != m || !z.iter().all(|v| v.is_finite()) {
        return Ok(None);
    }
    let scale = z.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
    if scale == 0.0 {
        return Ok(None);
    }
    // Rows of zero and nonnegative cones only; a certificate that uses a
    // second-order cone block is not repaired here.
    let mut linear_row = vec![false; m];
    let mut offset = 0;
    for cone in model.cones {
        let Some(size) = dimension(cone) else {
            return Ok(None);
        };
        let linear = matches!(
            cone,
            SupportedConeT::ZeroConeT(_) | SupportedConeT::NonnegativeConeT(_)
        );
        for row in offset..offset + size {
            if linear {
                linear_row[row] = true;
            } else if z[row].abs() > SUPPORT_TOLERANCE * scale {
                return Ok(None);
            }
        }
        offset += size;
    }
    let support: Vec<usize> = (0..m)
        .filter(|&i| linear_row[i] && z[i].abs() > SUPPORT_TOLERANCE * scale)
        .collect();
    if support.is_empty() || support.len() > MAX_SUPPORT {
        return Ok(None);
    }
    let mut position = vec![usize::MAX; m];
    for (k, &row) in support.iter().enumerate() {
        position[row] = k;
    }
    let width = support.len();
    // Equations: one per column touching the support, then b_S' y = -1.
    let mut system: Vec<Vec<BigRational>> = Vec::new();
    let mut rhs: Vec<BigRational> = Vec::new();
    for col in 0..model.f.len() {
        let mut row = vec![BigRational::zero(); width];
        let mut touched = false;
        for entry in model.a.colptr[col]..model.a.colptr[col + 1] {
            let k = position[model.a.rowval[entry]];
            if k != usize::MAX {
                let Some(value) = BigRational::from_float(model.a.nzval[entry]) else {
                    return Ok(None);
                };
                row[k] += value;
                touched = true;
            }
        }
        if touched {
            system.push(row);
            rhs.push(BigRational::zero());
        }
        cooperation.completed(1).await?;
    }
    let mut normalization = vec![BigRational::zero(); width];
    for (k, &row) in support.iter().enumerate() {
        let Some(value) = BigRational::from_float(model.b[row]) else {
            return Ok(None);
        };
        normalization[k] = value;
    }
    system.push(normalization);
    rhs.push(-BigRational::one());
    // Gauss-Jordan elimination to reduced row echelon form.
    let mut pivots: Vec<(usize, usize)> = Vec::new();
    let mut r = 0;
    for c in 0..width {
        let Some(p) = (r..system.len()).find(|&i| !system[i][c].is_zero()) else {
            continue;
        };
        system.swap(r, p);
        rhs.swap(r, p);
        let inv = system[r][c].recip();
        for v in system[r].iter_mut() {
            *v *= &inv;
        }
        rhs[r] *= &inv;
        for i in 0..system.len() {
            if i == r || system[i][c].is_zero() {
                continue;
            }
            let factor = system[i][c].clone();
            let (pivot_row, pivot_rhs) = (system[r].clone(), rhs[r].clone());
            for (v, p) in system[i].iter_mut().zip(&pivot_row) {
                if !p.is_zero() {
                    *v -= &factor * p;
                }
            }
            rhs[i] -= &factor * &pivot_rhs;
        }
        pivots.push((r, c));
        r += 1;
        cooperation.completed(1).await?;
        if r == system.len() {
            break;
        }
    }
    // Inconsistent: a zero row with a nonzero right-hand side.
    if (r..system.len()).any(|i| !rhs[i].is_zero()) {
        return Ok(None);
    }
    // Free coordinates keep the numerical certificate, normalized so that
    // b' z = -1, rounded to a nearby small rational.
    let bz: f64 = support.iter().map(|&i| model.b[i] * z[i]).sum();
    if bz.is_nan() || bz >= 0.0 {
        return Ok(None);
    }
    let mut y: Vec<BigRational> = support
        .iter()
        .map(|&i| {
            let v = z[i] / -bz;
            Ratio::<i64>::approximate_float(v)
                .map(|r| BigRational::new((*r.numer()).into(), (*r.denom()).into()))
                .or_else(|| BigRational::from_float(v))
                .unwrap_or_else(BigRational::zero)
        })
        .collect();
    let pivot_columns: Vec<usize> = pivots.iter().map(|&(_, c)| c).collect();
    for &(row, c) in pivots.iter().rev() {
        let mut value = rhs[row].clone();
        for (k, coeff) in system[row].iter().enumerate() {
            if k != c && !coeff.is_zero() && !pivot_columns.contains(&k) {
                value -= coeff * &y[k];
            }
        }
        y[c] = value;
    }
    let mut candidate = vec![BigRational::zero(); m];
    for (k, &row) in support.iter().enumerate() {
        candidate[row] = y[k].clone();
    }
    // Nonnegative rows must stay in the dual cone; zero-cone rows are free.
    let mut offset = 0;
    for cone in model.cones {
        let size = dimension(cone).expect("checked above");
        if matches!(cone, SupportedConeT::NonnegativeConeT(_))
            && candidate[offset..offset + size]
                .iter()
                .any(|v| v.is_negative())
        {
            return Ok(None);
        }
        offset += size;
    }
    Ok(Some(candidate))
}
