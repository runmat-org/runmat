//! The coupled linearization against the residual whose convecting flux follows the iterate.
use super::super::qualification::fixture::{case, ReferenceCase};
use super::super::{pressure, CanonicalFluidPolicy, CanonicalFluidProblem};
use super::*;

/// Momentum rows at (u, p) with the convecting flux re-frozen at the flux of (u, p) under the
/// Rhie–Chow coefficients of `origin`: the residual the steady equations ask to vanish.
/// The momentum rows at (u, p) with the face flux following them; the convection limiter
/// factors stay the origin's, as the coupled step holds them (Picard in the limiter).
fn following(p: &CanonicalFluidProblem<'_>, origin: &Frozen<'_>, u: &[V], pv: &[f64]) -> Vec<f64> {
    let q = face_flux(p, origin, u, pv).unwrap();
    let refrozen =
        freeze_with_factors(p, u, pv, &q, None, Some(&origin.convection_factors)).unwrap();
    let mut rows = residual(p, &refrozen, u, pv).unwrap();
    rows.truncate(3 * u.len());
    rows
}

fn distance(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).fold(0.0f64, |s, (x, y)| s.hypot(x - y))
}

// A face whose flux changes sign between Picard steps switches its upwind cell every step:
// on a tetrahedral pipe at Re 40 the Picard iteration with exact linear steps cycled at a
// cell momentum residual of 4e-3 while one face flux alternated in sign with a growing
// amplitude; with the flux part of the linearization it reached 3e-10 in eight steps.
#[test]
fn coupled_linearization_is_the_derivative_of_the_flux_following_residual() {
    let mut f = case(4, ReferenceCase::Duct, false);
    f.policy = CanonicalFluidPolicy::default();
    let p = CanonicalFluidProblem::prepare(f.input()).unwrap();
    let n = p.topology.cells.len();
    let centroids = p
        .topology
        .cells
        .iter()
        .map(|c| c.centroid_m)
        .collect::<Vec<_>>();
    let (lo, hi) = centroids
        .iter()
        .fold(([f64::MAX; 3], [f64::MIN; 3]), |(lo, hi), x| {
            (
                std::array::from_fn(|k| lo[k].min(x[k])),
                std::array::from_fn(|k| hi[k].max(x[k])),
            )
        });
    let s = |x: V| -> V { std::array::from_fn(|k| (x[k] - lo[k]) / (hi[k] - lo[k]).max(1e-30)) };
    let u = centroids
        .iter()
        .map(|x| {
            let y = s(*x);
            [
                1.0 + 0.4 * (3.0 * y[1]).sin(),
                0.3 * (2.0 * y[0] + y[2]).cos(),
                -0.2 * (y[0] - 2.0 * y[1]).sin(),
            ]
        })
        .collect::<Vec<_>>();
    let pv = centroids
        .iter()
        .map(|x| 2.0 - 1.5 * s(*x)[0])
        .collect::<Vec<_>>();
    // Freeze where the convecting flux is the iterate's own Rhie–Chow flux, as in the solve
    // (the Rhie–Chow coefficients depend on the flux through the momentum diagonal).
    let mut q = pressure::h_flux(&p, &u, &vec![[0.0; 3]; n]).unwrap();
    let mut frozen = freeze(&p, &u, &pv, &q, None).unwrap();
    for _ in 0..50 {
        let next = face_flux(&p, &frozen, &u, &pv).unwrap();
        let change = distance(&next, &q);
        q = next;
        frozen = freeze(&p, &u, &pv, &q, None).unwrap();
        if change <= 1e-15 * q.iter().fold(0.0f64, |s, v| s.hypot(*v)) {
            break;
        }
    }
    let base_residual = residual(&p, &frozen, &u, &pv).unwrap();
    let base_flux = face_flux(&p, &frozen, &u, &pv).unwrap();
    assert!(distance(&base_flux, &q) <= 1e-13 * q.iter().fold(0.0f64, |s, v| s.hypot(*v)));
    let direction = centroids
        .iter()
        .map(|x| {
            let y = s(*x);
            [
                (2.0 * y[2]).sin(),
                (y[0] + y[1]).cos(),
                0.5 * y[1],
                0.7 * (y[2] - y[0]),
            ]
        })
        .collect::<Vec<_>>();
    let mut x = vec![0.0; 4 * n];
    for (c, d) in direction.iter().enumerate() {
        for k in 0..4 {
            x[k * n + c] = d[k];
        }
    }
    let action = linear_action(&p, &frozen, &u, &pv, &base_residual, &base_flux, &x).unwrap();
    // The assembled momentum block, J plus the velocity part of the flux Newton term, is the
    // operator's momentum rows on a velocity-only increment.
    let mut velocity_only = x.clone();
    velocity_only[3 * n..].fill(0.0);
    let rows = linear_action(
        &p,
        &frozen,
        &u,
        &pv,
        &base_residual,
        &base_flux,
        &velocity_only,
    )
    .unwrap();
    let mut block = super::super::jacobian::convection_newton(&p, &frozen.upwind).unwrap();
    block.add(&frozen.jacobian);
    let mut assembled = vec![0.0; 3 * n];
    block
        .view(&p.momentum_jacobian)
        .spmv(&velocity_only[..3 * n], &mut assembled);
    let rows_norm = rows[..3 * n].iter().fold(0.0f64, |s, v| s.hypot(*v));
    let block_error = distance(&assembled, &rows[..3 * n]) / rows_norm;
    assert!(
        block_error < 1e-10,
        "assembled momentum block error {block_error:e}"
    );
    // The flux-following momentum rows are bilinear in the velocity and the flux, so a central
    // difference is exact up to rounding once no face flux changes sign within ±ε.
    let epsilon = 1e-6;
    let at = |sign: f64| {
        let (du, dp) = split(&x, n);
        let tu = (0..n)
            .map(|c| add(u[c], scale(du[c], sign * epsilon)))
            .collect::<Vec<_>>();
        let tp = (0..n)
            .map(|c| pv[c] + sign * epsilon * dp[c])
            .collect::<Vec<_>>();
        following(&p, &frozen, &tu, &tp)
    };
    let derivative = at(1.0)
        .iter()
        .zip(at(-1.0))
        .map(|(a, b)| (a - b) / (2.0 * epsilon))
        .collect::<Vec<_>>();
    let scale_norm = derivative.iter().fold(0.0f64, |s, v| s.hypot(*v));
    let error = distance(&action[..3 * n], &derivative) / scale_norm;
    eprintln!("linearization error {error:e}");
    assert!(error < 1e-8, "coupled linearization error {error:e}");
    // The Picard rows alone (convecting flux held) miss the flux part by far more.
    let picard = residual(
        &p,
        &frozen,
        &(0..n)
            .map(|c| add(u[c], [x[c], x[n + c], x[2 * n + c]]))
            .collect::<Vec<_>>(),
        &(0..n).map(|c| pv[c] + x[3 * n + c]).collect::<Vec<_>>(),
    )
    .unwrap()
    .iter()
    .zip(&base_residual)
    .map(|(a, b)| a - b)
    .collect::<Vec<_>>();
    let picard_error = distance(&picard[..3 * n], &derivative) / scale_norm;
    assert!(picard_error > 1e-2, "Picard rows error {picard_error:e}");
}
