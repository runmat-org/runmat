//! Passivity of a rational S-matrix: σ_max(S(iω)) ≤ 1 at every real frequency.
//!
//! The test is algebraic. With a real state-space form (A, B, C, D) and σ_max(D) < 1, the
//! frequencies where a singular value crosses one are the imaginary eigenvalues of the
//! Hamiltonian matrix (Boyd, Balakrishnan and Kabamba, 1989; Grivet-Talocia, IEEE T-CAS I
//! 51(9), 2004). Between crossings one evaluation decides.
use super::super::{c64, FullWaveError};
use super::fit::RationalNetwork;
use super::linalg::Dense;
use runmat_sparse_solvers::dense::{general_eigen, symmetric_eigen, DenseLu};

/// σ_max may exceed one by this much and still count as passive (rounding of the test).
const PASSIVITY_MARGIN: f64 = 1e-9;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PassivityReport {
    pub passive: bool,
    /// Largest singular value found, over all frequencies and infinity.
    pub largest_singular_value: f64,
    /// Where it occurs, Hz; infinite when D is the largest.
    pub at_hz: f64,
}

/// One singular value of S at a scaled frequency, with its vectors.
pub(super) struct Singular {
    pub omega: f64,
    pub sigma: f64,
    pub left: Vec<c64>,
    pub right: Vec<c64>,
}

pub(super) fn assess(network: &RationalNetwork) -> Result<PassivityReport, FullWaveError> {
    let peaks = peaks(network)?;
    let worst = peaks
        .iter()
        .max_by(|a, b| a.sigma.total_cmp(&b.sigma))
        .expect("infinity is always examined");
    Ok(PassivityReport {
        passive: worst.sigma <= 1.0 + PASSIVITY_MARGIN,
        largest_singular_value: worst.sigma,
        at_hz: worst.omega * network.scale_rad_per_s / (2.0 * std::f64::consts::PI),
    })
}

/// Singular values of S at ω with their vectors, from the eigenvectors of SᴴS, in
/// increasing order. Each value appears twice, with right vectors v and i·v or, when it is
/// repeated, with a basis of its space.
pub(super) fn singular_values(
    network: &RationalNetwork,
    omega: f64,
) -> Result<Vec<Singular>, FullWaveError> {
    let n = network.ports;
    let s = if omega.is_infinite() {
        let states = network.order();
        (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| c64::new(network.coefficients[i * n + j][states], 0.0))
                    .collect()
            })
            .collect::<Vec<Vec<c64>>>()
    } else {
        network.at_scaled(omega)
    };
    // SᴴS = X + iY is Hermitian; its real embedding [[X, −Y], [Y, X]] doubles each value.
    let mut gram = vec![0.0; 4 * n * n];
    for i in 0..n {
        for j in 0..n {
            let g: c64 = (0..n).map(|k| s[k][i].conj() * s[k][j]).sum();
            let m = 2 * n;
            gram[j * m + i] = g.re;
            gram[(j + n) * m + i + n] = g.re;
            gram[(j + n) * m + i] = -g.im;
            gram[j * m + i + n] = g.im;
        }
    }
    let (values, vectors) =
        symmetric_eigen(&gram, 2 * n).map_err(|e| FullWaveError::Solve(e.to_string()))?;
    Ok(values
        .iter()
        .zip(vectors.chunks_exact(2 * n))
        .map(|(value, vector)| {
            let right: Vec<c64> = (0..n).map(|i| c64::new(vector[i], vector[i + n])).collect();
            let sigma = value.max(0.0).sqrt();
            let left = s
                .iter()
                .map(|row| {
                    row.iter().zip(&right).map(|(a, b)| a * b).sum::<c64>()
                        / sigma.max(f64::MIN_POSITIVE)
                })
                .collect();
            Singular {
                omega,
                sigma,
                left,
                right,
            }
        })
        .collect())
}

fn top_singular(network: &RationalNetwork, omega: f64) -> Result<Singular, FullWaveError> {
    singular_values(network, omega)?
        .pop()
        .ok_or_else(|| FullWaveError::Solve("an S-matrix has no ports".into()))
}

/// Scaled frequencies at which some singular value of S equals one.
fn crossings(network: &RationalNetwork) -> Result<Vec<f64>, FullWaveError> {
    let ports = network.ports;
    let states = network.order();
    let n = states * ports;
    let failed = |e: runmat_sparse_solvers::error::SolverError| FullWaveError::Solve(e.to_string());
    // One copy of the pole block per input: x_j' = A0 x_j + b u_j, y_i = Σ_j c_ij x_j + D u.
    let mut a = Dense::zeros(n, n);
    let mut b = Dense::zeros(n, ports);
    let mut c = Dense::zeros(ports, n);
    let mut d = Dense::zeros(ports, ports);
    for j in 0..ports {
        let at = j * states;
        for (i, &p) in network.poles.real.iter().enumerate() {
            a.row_mut(at + i)[at + i] = p;
            b.row_mut(at + i)[j] = 1.0;
        }
        for (pair, &[re, im]) in network.poles.pairs.iter().enumerate() {
            let i = at + network.poles.real.len() + 2 * pair;
            a.row_mut(i)[i] = re;
            a.row_mut(i)[i + 1] = im;
            a.row_mut(i + 1)[i] = -im;
            a.row_mut(i + 1)[i + 1] = re;
            b.row_mut(i)[j] = 2.0;
        }
        for i in 0..ports {
            let e = &network.coefficients[i * ports + j];
            c.row_mut(i)[at..at + states].copy_from_slice(&e[..states]);
            d.row_mut(i)[j] = e[states];
        }
    }
    let product = |x: &Dense, y: &Dense, transpose_x: bool, transpose_y: bool| {
        let (rows, inner) = if transpose_x {
            (x.columns, x.rows)
        } else {
            (x.rows, x.columns)
        };
        let columns = if transpose_y { y.rows } else { y.columns };
        let mut out = Dense::zeros(rows, columns);
        for i in 0..rows {
            for j in 0..columns {
                out.row_mut(i)[j] = (0..inner)
                    .map(|k| {
                        let left = if transpose_x {
                            x.get(k, i)
                        } else {
                            x.get(i, k)
                        };
                        let right = if transpose_y {
                            y.get(j, k)
                        } else {
                            y.get(k, j)
                        };
                        left * right
                    })
                    .sum();
            }
        }
        out
    };
    // R = I − DᵀD and Q = I − DDᵀ. The Hamiltonian is
    // [ A + B R⁻¹ Dᵀ C        B R⁻¹ Bᵀ        ]
    // [ −Cᵀ Q⁻¹ C       −(A + B R⁻¹ Dᵀ C)ᵀ    ].
    let complement = |gram: Dense| {
        let mut out = gram;
        for value in &mut out.values {
            *value = -*value;
        }
        for i in 0..ports {
            out.row_mut(i)[i] += 1.0;
        }
        out
    };
    let solve = |matrix: &Dense, rhs: &Dense| -> Result<Dense, FullWaveError> {
        let lu = DenseLu::<f64>::from_row_major(&matrix.values, ports, 0.0).map_err(failed)?;
        let mut out = Dense::zeros(ports, rhs.columns);
        for j in 0..rhs.columns {
            let mut column: Vec<f64> = (0..ports).map(|i| rhs.get(i, j)).collect();
            lu.solve_in_place(&mut column).map_err(failed)?;
            for i in 0..ports {
                out.row_mut(i)[j] = column[i];
            }
        }
        Ok(out)
    };
    let r = complement(product(&d, &d, true, false));
    let q = complement(product(&d, &d, false, true));
    let dc = product(&d, &c, true, false);
    let mut bt = Dense::zeros(ports, n);
    for i in 0..n {
        for j in 0..ports {
            bt.row_mut(j)[i] = b.get(i, j);
        }
    }
    let feedback = product(&b, &solve(&r, &dc)?, false, false);
    let upper = product(&b, &solve(&r, &bt)?, false, false);
    let lower = product(&c, &solve(&q, &c)?, true, false);
    let m = 2 * n;
    let mut h = vec![c64::new(0.0, 0.0); m * m];
    for i in 0..n {
        for j in 0..n {
            let f = a.get(i, j) + feedback.get(i, j);
            h[j * m + i] = c64::new(f, 0.0);
            h[(i + n) * m + j + n] = c64::new(-f, 0.0);
            h[(j + n) * m + i] = c64::new(upper.get(i, j), 0.0);
            h[j * m + i + n] = c64::new(-lower.get(i, j), 0.0);
        }
    }
    let (values, _) = general_eigen(&h, m).map_err(failed)?;
    // Double eigenvalues at a touching point split off the axis by √ε, so take a wide band
    // around it: a false crossing only adds an evaluation.
    let mut out: Vec<f64> = values
        .iter()
        .filter(|z| z.im >= 0.0 && z.re.abs() <= 1e-6 * (1.0 + z.norm()))
        .map(|z| z.im)
        .collect();
    out.sort_by(f64::total_cmp);
    Ok(out)
}

/// The largest σ_max between consecutive crossings, plus zero, infinity and the poles.
pub(super) fn peaks(network: &RationalNetwork) -> Result<Vec<Singular>, FullWaveError> {
    let infinite = top_singular(network, f64::INFINITY)?;
    let mut brackets = vec![0.0];
    // The Hamiltonian needs σ_max(D) < 1; without it infinity is itself the violation.
    if infinite.sigma < 1.0 - 1e-12 {
        brackets.extend(crossings(network)?);
    }
    brackets.extend(network.poles.pairs.iter().map(|p| p[1]));
    brackets.sort_by(f64::total_cmp);
    brackets.push(2.0 * brackets.last().copied().unwrap_or(1.0).max(1.0));
    let mut out = vec![infinite, top_singular(network, 0.0)?];
    for pair in brackets.windows(2) {
        let (mut lo, mut hi) = (pair[0], pair[1]);
        if hi - lo <= 1e-14 * hi {
            continue;
        }
        // Golden-section search for the top of the arch between two crossings.
        let ratio = 0.5 * (5.0_f64.sqrt() - 1.0);
        let sigma = |w: f64| top_singular(network, w).map(|v| v.sigma);
        let (mut a, mut b) = (hi - ratio * (hi - lo), lo + ratio * (hi - lo));
        let (mut fa, mut fb) = (sigma(a)?, sigma(b)?);
        for _ in 0..40 {
            if fa > fb {
                (hi, b, fb) = (b, a, fa);
                a = hi - ratio * (hi - lo);
                fa = sigma(a)?;
            } else {
                (lo, a, fa) = (a, b, fb);
                b = lo + ratio * (hi - lo);
                fb = sigma(b)?;
            }
        }
        out.push(top_singular(network, 0.5 * (lo + hi))?);
    }
    Ok(out)
}
