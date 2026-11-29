//! The `lcprog` Portfolio solver: a linear complementarity solver using
//! Lemke's complementary pivoting.
//!
//! `setSolver(p, 'lcprog', ...)` selects it for the quadratic (minimum-risk)
//! problems; the documented controls are `MaxIter` (default `1 + n^3`),
//! `TieBreak` (`'first'`, `'last'` or `'random'`) and `TolPiv` (default
//! `1e-9`). See https://www.mathworks.com/help/finance/portfolio.setsolver.html.
//!
//! A convex quadratic program
//! `min ½x'Hx + c'x  s.t.  Ax <= b, Aeq x = beq, lb <= x <= ub`
//! becomes the linear complementarity problem of its KKT conditions after
//! shifting the variables onto `y >= 0`:
//! `w = M z + q, w >= 0, z >= 0, w'z = 0` with `M = [Hy -G'; G 0]`,
//! `q = [cy; -h]` and the constraints written as `G y >= h`.

/// How a tie among equally good pivot rows is broken.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TieBreak {
    First,
    Last,
    Random,
}

impl TieBreak {
    pub(super) fn parse(text: &str) -> Option<Self> {
        match text.to_ascii_lowercase().as_str() {
            "first" => Some(Self::First),
            "last" => Some(Self::Last),
            "random" => Some(Self::Random),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct LcpOptions {
    pub max_iter: usize,
    pub tie_break: TieBreak,
    pub tol_piv: f64,
}

/// How Lemke's method ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum LcpStatus {
    /// A complementary solution was found.
    Solved,
    /// `MaxIter` pivots were taken without reaching a solution.
    IterationLimit,
    /// Ray termination: no pivot row exists for the entering variable. For a
    /// positive semidefinite `M` this proves the LCP has no solution, so the
    /// underlying program is infeasible or unbounded.
    Ray,
}

#[derive(Clone, Debug)]
pub(super) struct LcpResult {
    pub z: Vec<f64>,
    pub status: LcpStatus,
    pub iterations: usize,
}

/// Small deterministic generator for the `'random'` tie break.
struct XorShift(u64);

impl XorShift {
    fn pick(&mut self, len: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % len as u64) as usize
    }
}

fn choose(ties: &[usize], rule: TieBreak, rng: &mut XorShift) -> usize {
    match rule {
        TieBreak::First => ties[0],
        TieBreak::Last => ties[ties.len() - 1],
        TieBreak::Random => ties[rng.pick(ties.len())],
    }
}

/// Solves `w = M z + q, w, z >= 0, w'z = 0` by Lemke's method with the
/// covering vector of ones. `m` is row-major `n x n`.
pub(super) fn lemke(m: &[f64], q: &[f64], opts: &LcpOptions) -> LcpResult {
    let n = q.len();
    let mut rng = XorShift(0x9E37_79B9_7F4A_7C15);
    if q.iter().all(|v| *v >= 0.0) {
        return LcpResult {
            z: vec![0.0; n],
            status: LcpStatus::Solved,
            iterations: 0,
        };
    }
    // Columns: w (0..n), z (n..2n), z0 (2n); tableau rows hold B^-1 [I -M -e].
    let cols = 2 * n + 1;
    let z0 = 2 * n;
    let mut t = vec![0.0; n * cols];
    let mut rhs = q.to_vec();
    for i in 0..n {
        t[i * cols + i] = 1.0;
        for j in 0..n {
            t[i * cols + n + j] = -m[i * n + j];
        }
        t[i * cols + z0] = -1.0;
    }
    let mut basis: Vec<usize> = (0..n).collect();
    let scale = 1.0 + q.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
    let pivot = |t: &mut [f64], rhs: &mut [f64], basis: &mut [usize], r: usize, c: usize| {
        let p = t[r * cols + c];
        for k in 0..cols {
            t[r * cols + k] /= p;
        }
        rhs[r] /= p;
        for i in 0..n {
            if i == r {
                continue;
            }
            let f = t[i * cols + c];
            if f != 0.0 {
                for k in 0..cols {
                    t[i * cols + k] -= f * t[r * cols + k];
                }
                rhs[i] -= f * rhs[r];
            }
        }
        basis[r] = c;
    };
    // z0 enters at the row of the most negative q.
    let qmin = q.iter().cloned().fold(f64::INFINITY, f64::min);
    let ties: Vec<usize> = (0..n)
        .filter(|&i| q[i] <= qmin + opts.tol_piv * scale)
        .collect();
    let mut row = choose(&ties, opts.tie_break, &mut rng);
    let mut leaving = basis[row];
    pivot(&mut t, &mut rhs, &mut basis, row, z0);
    let mut iterations = 1;
    let mut status = LcpStatus::IterationLimit;
    while iterations < opts.max_iter.max(1) {
        // The complement of the variable that just left enters.
        let entering = if leaving < n {
            leaving + n
        } else {
            leaving - n
        };
        let mut best = f64::INFINITY;
        for i in 0..n {
            let a = t[i * cols + entering];
            if a > opts.tol_piv {
                best = best.min(rhs[i].max(0.0) / a);
            }
        }
        if !best.is_finite() {
            status = LcpStatus::Ray;
            break;
        }
        let ties: Vec<usize> = (0..n)
            .filter(|&i| {
                let a = t[i * cols + entering];
                a > opts.tol_piv && rhs[i].max(0.0) / a <= best + opts.tol_piv * (1.0 + best)
            })
            .collect();
        // Prefer z0 leaving: that ends the method with a solution.
        row = match ties.iter().find(|&&i| basis[i] == z0) {
            Some(&i) => i,
            None => choose(&ties, opts.tie_break, &mut rng),
        };
        leaving = basis[row];
        pivot(&mut t, &mut rhs, &mut basis, row, entering);
        iterations += 1;
        if leaving == z0 {
            status = LcpStatus::Solved;
            break;
        }
    }
    let mut z = vec![0.0; n];
    for (i, &b) in basis.iter().enumerate() {
        if (n..2 * n).contains(&b) {
            z[b - n] = rhs[i].max(0.0);
        }
    }
    LcpResult {
        z,
        status,
        iterations,
    }
}

/// A dense convex quadratic program in MATLAB's quadprog form.
pub(super) struct Qp<'a> {
    /// Row-major `nv x nv` Hessian (symmetric positive semidefinite).
    pub h: &'a [f64],
    pub c: &'a [f64],
    pub ineq: &'a [(Vec<f64>, f64)],
    pub eq: &'a [(Vec<f64>, f64)],
    pub lb: &'a [f64],
    pub ub: &'a [f64],
}

/// Solves `qp` through its KKT linear complementarity problem. Returns the
/// solution `x` and the LCP status; `x` is meaningful only when solved.
pub(super) fn solve_qp(qp: &Qp<'_>, opts: &LcpOptions) -> (Vec<f64>, LcpStatus, usize) {
    let nv = qp.c.len();
    // x = x0 + T y with y >= 0. Each column of T is (variable, sign).
    let mut x0 = vec![0.0; nv];
    let mut tcols: Vec<(usize, f64)> = Vec::new();
    // Rows G y >= h, as (coefficients over y, h); built after T is known.
    let mut upper: Vec<(usize, f64)> = Vec::new();
    for i in 0..nv {
        let (l, u) = (qp.lb[i], qp.ub[i]);
        if l.is_finite() {
            x0[i] = l;
            tcols.push((i, 1.0));
            if u.is_finite() {
                upper.push((tcols.len() - 1, u - l));
            }
        } else if u.is_finite() {
            x0[i] = u;
            tcols.push((i, -1.0));
        } else {
            tcols.push((i, 1.0));
            tcols.push((i, -1.0));
        }
    }
    let ny = tcols.len();
    let map_row = |coeffs: &[f64]| -> Vec<f64> {
        tcols
            .iter()
            .map(|&(i, s)| s * coeffs.get(i).copied().unwrap_or(0.0))
            .collect()
    };
    let dot0 = |coeffs: &[f64]| -> f64 { coeffs.iter().zip(&x0).map(|(a, b)| a * b).sum() };
    let mut g: Vec<(Vec<f64>, f64)> = Vec::new();
    for (coeffs, b) in qp.ineq {
        let r = map_row(coeffs);
        g.push((r.iter().map(|v| -v).collect(), -(b - dot0(coeffs))));
    }
    for (coeffs, b) in qp.eq {
        let r = map_row(coeffs);
        let h = b - dot0(coeffs);
        g.push((r.iter().map(|v| -v).collect(), -h));
        g.push((r, h));
    }
    for &(k, width) in &upper {
        let mut r = vec![0.0; ny];
        r[k] = -1.0;
        g.push((r, -width));
    }
    // Hy = T' H T, cy = T'(c + H x0).
    let hx0: Vec<f64> = (0..nv)
        .map(|i| (0..nv).map(|j| qp.h[i * nv + j] * x0[j]).sum())
        .collect();
    let size = ny + g.len();
    let mut m = vec![0.0; size * size];
    let mut q = vec![0.0; size];
    for (a, &(i, si)) in tcols.iter().enumerate() {
        for (b, &(j, sj)) in tcols.iter().enumerate() {
            m[a * size + b] = si * sj * qp.h[i * nv + j];
        }
        q[a] = si * (qp.c[i] + hx0[i]);
    }
    for (r, (coeffs, h)) in g.iter().enumerate() {
        let row = ny + r;
        for (a, v) in coeffs.iter().enumerate() {
            m[row * size + a] = *v;
            m[a * size + row] = -*v;
        }
        q[row] = -h;
    }
    let result = lemke(&m, &q, opts);
    let mut x = x0;
    for (a, &(i, s)) in tcols.iter().enumerate() {
        x[i] += s * result.z[a];
    }
    (x, result.status, result.iterations)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn opts() -> LcpOptions {
        LcpOptions {
            max_iter: 1000,
            tie_break: TieBreak::First,
            tol_piv: 1e-9,
        }
    }

    #[test]
    fn lemke_solves_a_small_lcp() {
        // M = [2 1; 1 2], q = [-5; -6]: z = [4/3; 7/3], w = 0.
        let r = lemke(&[2.0, 1.0, 1.0, 2.0], &[-5.0, -6.0], &opts());
        assert_eq!(r.status, LcpStatus::Solved);
        assert!((r.z[0] - 4.0 / 3.0).abs() < 1e-12 && (r.z[1] - 7.0 / 3.0).abs() < 1e-12);
        // w = M z + q vanishes at this solution.
        assert!((2.0 * r.z[0] + r.z[1] - 5.0).abs() < 1e-12);
        assert!((r.z[0] + 2.0 * r.z[1] - 6.0).abs() < 1e-12);
    }

    #[test]
    fn lemke_reports_a_ray_for_an_infeasible_lcp() {
        // w = -z - 1 has no nonnegative solution.
        let r = lemke(&[-1.0], &[-1.0], &opts());
        assert_eq!(r.status, LcpStatus::Ray);
    }

    #[test]
    fn qp_with_budget_and_bounds_matches_the_closed_form() {
        // min x1^2 + 2 x2^2 s.t. x1 + x2 = 1, 0 <= x <= 1: x = [2/3; 1/3].
        let h = [2.0, 0.0, 0.0, 4.0];
        for tie_break in [TieBreak::First, TieBreak::Last, TieBreak::Random] {
            let o = LcpOptions {
                tie_break,
                ..opts()
            };
            let (x, status, _) = solve_qp(
                &Qp {
                    h: &h,
                    c: &[0.0, 0.0],
                    ineq: &[],
                    eq: &[(vec![1.0, 1.0], 1.0)],
                    lb: &[0.0, 0.0],
                    ub: &[1.0, 1.0],
                },
                &o,
            );
            assert_eq!(status, LcpStatus::Solved);
            assert!((x[0] - 2.0 / 3.0).abs() < 1e-10, "{x:?}");
            assert!((x[1] - 1.0 / 3.0).abs() < 1e-10, "{x:?}");
        }
    }

    #[test]
    fn qp_with_free_variables_and_an_active_inequality() {
        // min (x1-1)^2 + (x2-2)^2 s.t. x1 + x2 <= 1, x free: x = [0; 1].
        let (x, status, _) = solve_qp(
            &Qp {
                h: &[2.0, 0.0, 0.0, 2.0],
                c: &[-2.0, -4.0],
                ineq: &[(vec![1.0, 1.0], 1.0)],
                eq: &[],
                lb: &[f64::NEG_INFINITY; 2],
                ub: &[f64::INFINITY; 2],
            },
            &opts(),
        );
        assert_eq!(status, LcpStatus::Solved);
        assert!(x[0].abs() < 1e-10 && (x[1] - 1.0).abs() < 1e-10, "{x:?}");
    }

    #[test]
    fn infeasible_qp_ends_in_a_ray() {
        let (_, status, _) = solve_qp(
            &Qp {
                h: &[1.0, 0.0, 0.0, 1.0],
                c: &[0.0, 0.0],
                ineq: &[],
                eq: &[(vec![1.0, 1.0], 3.0)],
                lb: &[0.0, 0.0],
                ub: &[1.0, 1.0],
            },
            &opts(),
        );
        assert_eq!(status, LcpStatus::Ray);
    }

    #[test]
    fn iteration_limit_is_reported() {
        let o = LcpOptions {
            max_iter: 1,
            ..opts()
        };
        let r = lemke(&[2.0, 1.0, 1.0, 2.0], &[-5.0, -6.0], &o);
        assert_eq!(r.status, LcpStatus::IterationLimit);
    }
}
