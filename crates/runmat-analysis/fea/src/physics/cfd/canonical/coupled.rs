//! Coupled pressure–velocity solve: convection linearized in both the convected velocity and
//! the convecting face flux (Newton in the flux, see [`convection_newton_rows`]), viscosity
//! Picard-lagged, then the whole momentum + continuity system for (u, p) at once by flexible
//! GMRES from the shared sparse layer, preconditioned by one SIMPLE sweep (momentum predictor,
//! a pressure Schur approximation — Rhie–Chow Laplacian plus the viscous term — by AMG,
//! velocity correction).
//! Pseudo-transient continuation globalizes the iteration from the Stokes start and an
//! Eisenstat–Walker forcing term sets each linear step's tolerance ([`continuation`]).
//! The discrete equations are exactly the segregated solver's: the same momentum operator,
//! the same Rhie–Chow face flux, the same physical acceptance; only the way the fixed point is
//! reached differs.
mod continuation;
#[cfg(test)]
mod rayleigh;
mod simple;
mod step;
#[cfg(test)]
mod tests;

#[cfg(test)]
pub(super) use rayleigh::schur_rayleigh_quotients;
pub(super) use step::solve_with_time;

use super::{
    geometry_ops::*, momentum, pressure, CanonicalFluidError as Error, CanonicalFluidProblem,
};
use crate::algebra::{spmv, RealSparseMatrix};

/// Coefficients frozen at the current iterate: the momentum operator and right-hand side
/// (convection from the current flux, deferred corrections from the current velocity), the
/// Rhie–Chow coefficients, and the residual at the iterate.
struct Frozen<'t> {
    matrix: RealSparseMatrix,
    /// The explicit momentum terms (non-orthogonal diffusion, higher-order advection,
    /// symmetry traction, boundary values) are linear in the velocity; the residual evaluates
    /// them at the trial velocity with the frozen flux, pressure and time history, so the
    /// linear step is exact in them instead of lagging them a Picard step. Lagged, graded or
    /// skewed cells (thin cells on a plane) contract by only the ratio of their explicit to
    /// implicit parts per step and stall.
    flux: Vec<f64>,
    time: Option<super::transient::TimeDerivative<'t>>,
    /// Velocity gradients of the frozen iterate: the viscosity of a shear-rate dependent law.
    viscosity_gradients: Vec<[V; 3]>,
    diagonal: Vec<f64>,
    rau: Vec<f64>,
    rf: Vec<f64>,
    /// Continuity rows are weighted by ρU so both residual blocks are forces.
    continuity_weight: f64,
    /// The momentum block J = A − ∂b/∂u assembled on the two-ring pattern: its action is the
    /// matrix-free one, at one sparse product per application.
    jacobian: super::jacobian::MomentumJacobian,
    /// The frozen iterate and the matrix-free momentum rows there: rows(u) =
    /// origin_rows + J (u − origin).
    origin: Vec<V>,
    origin_rows: Vec<f64>,
    /// Upwind face velocity of each face at the frozen iterate and flux, the coefficient of
    /// the flux change in the Newton part of the convection linearization.
    upwind: Vec<V>,
    /// Convection limiter factors of the frozen iterate, held through the step (Picard in
    /// the limiter, as in the viscosity) so the momentum rows stay affine in the velocity.
    convection_factors: Vec<V>,
}

fn face_flux(
    p: &CanonicalFluidProblem<'_>,
    frozen: &Frozen<'_>,
    u: &[V],
    pressure_values: &[f64],
) -> Result<Vec<f64>, Error> {
    let gradient = pressure_gradient(p, pressure_values)?;
    let force = pressure_force(p, pressure_values, &gradient)?;
    face_flux_with(p, frozen, u, pressure_values, &gradient, &force)
}

/// [`face_flux`] with the pressure gradient and pressure force of `pressure_values` already
/// evaluated (the operator's residual needs both, and the preconditioner holds them fixed).
fn face_flux_with(
    p: &CanonicalFluidProblem<'_>,
    frozen: &Frozen<'_>,
    u: &[V],
    pressure_values: &[f64],
    gradient: &[V],
    force: &[V],
) -> Result<Vec<f64>, Error> {
    let term = (0..u.len())
        .map(|c| scale(force[c], frozen.rau[c] / p.topology.cells[c].volume_m3))
        .collect::<Vec<_>>();
    let qh = pressure::h_flux(p, u, &term)?;
    pressure::corrected_flux_with(p, &qh, &frozen.rf, pressure_values, gradient)
}

fn upwind_face_velocities(
    p: &CanonicalFluidProblem<'_>,
    u: &[V],
    q: &[f64],
    time: Option<super::transient::TimeDerivative<'_>>,
    gradients: &[[V; 3]],
) -> Result<Vec<V>, Error> {
    indexed(p.topology.faces.len(), |i| {
        if let super::boundary::FaceBoundary::Symmetry { .. } = p.boundaries[i] {
            return Ok([0.0; 3]);
        }
        let transported = q[i] - time.map_or(0.0, |t| t.mesh_flux(i));
        face_upwind_velocity(p, i, u, transported, gradients)
    })
}

/// Newton part of the convection linearization: the momentum rows `ρ u_f δq_f` of a face
/// flux change `δq` at the frozen upwind face velocities `u_f`. The Picard rows hold the
/// convecting flux fixed; without this part a face whose flux changes sign between steps
/// flips its upwind cell every step and the fixed-point iteration cycles there.
fn convection_newton_rows(
    p: &CanonicalFluidProblem<'_>,
    frozen: &Frozen<'_>,
    dq: &[f64],
) -> Vec<f64> {
    let n = p.topology.cells.len();
    let force = |i: usize| (dq[i] != 0.0).then(|| scale(frozen.upwind[i], p.density * dq[i]));
    let rows = p.cell_faces.sum_vectors(force);
    let mut out = vec![0.0; 3 * n];
    for (c, row) in rows.iter().enumerate() {
        for k in 0..3 {
            out[k * n + c] = row[k];
        }
    }
    out
}

/// Weighted continuity rows `w·div q` of the face flux `q`, in face order.
fn continuity_rows(p: &CanonicalFluidProblem<'_>, frozen: &Frozen<'_>, q: &[f64]) -> Vec<f64> {
    p.cell_faces.sum(|i| Some(frozen.continuity_weight * q[i]))
}

/// Momentum rows of the linear step at velocity `u` and the frozen pressure: the assembled
/// operator plus the explicit terms evaluated at `u`, without the pressure force.
fn momentum_rows(
    p: &CanonicalFluidProblem<'_>,
    frozen: &Frozen<'_>,
    u: &[V],
) -> Result<Vec<f64>, Error> {
    let n = u.len();
    let rhs = momentum::rhs_with_time(
        p,
        u,
        &frozen.flux,
        momentum::MomentumMode::Coupled,
        frozen.time,
        &frozen.viscosity_gradients,
        &frozen.convection_factors,
    )?;
    let mut out = vec![0.0; 3 * n];
    for k in 0..3 {
        let component = u.iter().map(|v| v[k]).collect::<Vec<_>>();
        let action =
            spmv(&frozen.matrix, &component).map_err(|e| Error::Operator(e.to_string()))?;
        for c in 0..n {
            out[k * n + c] = action[c] - rhs[c][k];
        }
    }
    Ok(out)
}

/// Momentum rows through the assembled block: origin_rows + J (u − origin).
fn assembled_rows(
    p: &CanonicalFluidProblem<'_>,
    frozen: &Frozen<'_>,
    u: &[V],
) -> Result<Vec<f64>, Error> {
    let n = u.len();
    let mut change = vec![0.0; 3 * n];
    for c in 0..n {
        for k in 0..3 {
            change[k * n + c] = u[c][k] - frozen.origin[c][k];
        }
    }
    let mut rows = frozen.origin_rows.clone();
    let mut action = vec![0.0; 3 * n];
    frozen
        .jacobian
        .operator(&p.momentum_jacobian)
        .spmv(&change, &mut action);
    for (row, a) in rows.iter_mut().zip(&action) {
        *row += a;
    }
    Ok(rows)
}

/// Weighted residual [R_u (3n, force), w·div q (n)] at (u, p).
fn residual(
    p: &CanonicalFluidProblem<'_>,
    frozen: &Frozen<'_>,
    u: &[V],
    pressure_values: &[f64],
) -> Result<Vec<f64>, Error> {
    Ok(residual_and_flux(p, frozen, u, pressure_values)?.0)
}

/// [`residual`] and the face flux `q` at (u, p) it was evaluated with.
fn residual_and_flux(
    p: &CanonicalFluidProblem<'_>,
    frozen: &Frozen<'_>,
    u: &[V],
    pressure_values: &[f64],
) -> Result<(Vec<f64>, Vec<f64>), Error> {
    let n = u.len();
    let mut out = vec![0.0; 4 * n];
    let gradient = pressure_gradient(p, pressure_values)?;
    let force = pressure_force(p, pressure_values, &gradient)?;
    let rows = assembled_rows(p, frozen, u)?;
    for k in 0..3 {
        for c in 0..n {
            out[k * n + c] = rows[k * n + c] + force[c][k];
        }
    }
    let q = face_flux_with(p, frozen, u, pressure_values, &gradient, &force)?;
    out[3 * n..].copy_from_slice(&continuity_rows(p, frozen, &q));
    if out.iter().any(|v| !v.is_finite()) {
        return Err(Error::Invalid("nonfinite coupled residual"));
    }
    Ok((out, q))
}

/// Action of the coupled linearization at the frozen iterate (u, p) on the increment
/// `x = (δu, δp)`: the affine difference of the frozen residual plus the Newton part of the
/// convection, from the flux change against `base_flux`, the flux at (u, p).
fn linear_action(
    p: &CanonicalFluidProblem<'_>,
    frozen: &Frozen<'_>,
    u: &[V],
    pressure_values: &[f64],
    base_residual: &[f64],
    base_flux: &[f64],
    x: &[f64],
) -> Result<Vec<f64>, Error> {
    let n = u.len();
    let (du, dp) = split(x, n);
    let trial_u = (0..n).map(|c| add(u[c], du[c])).collect::<Vec<_>>();
    let trial_p = (0..n)
        .map(|c| pressure_values[c] + dp[c])
        .collect::<Vec<_>>();
    let (trial, flux) = residual_and_flux(p, frozen, &trial_u, &trial_p)?;
    let change = flux
        .iter()
        .zip(base_flux)
        .map(|(a, b)| a - b)
        .collect::<Vec<_>>();
    let newton = convection_newton_rows(p, frozen, &change);
    let mut out = trial
        .iter()
        .zip(base_residual)
        .map(|(t, b)| t - b)
        .collect::<Vec<_>>();
    for (y, extra) in out.iter_mut().zip(newton) {
        *y += extra;
    }
    Ok(out)
}

fn split(x: &[f64], n: usize) -> (Vec<V>, Vec<f64>) {
    (
        (0..n).map(|c| [x[c], x[n + c], x[2 * n + c]]).collect(),
        x[3 * n..4 * n].to_vec(),
    )
}

/// Freeze the coefficients at (u, p, q): the assembled implicit operator, the momentum
/// Jacobian, the Rhie–Chow coefficients and the origin of the affine momentum rows.
fn freeze<'t>(
    p: &CanonicalFluidProblem<'_>,
    u: &[V],
    pressure_values: &[f64],
    q: &[f64],
    time: Option<super::transient::TimeDerivative<'t>>,
) -> Result<Frozen<'t>, Error> {
    freeze_with_factors(p, u, pressure_values, q, time, None)
}

/// [`freeze`] with the convection limiter factors given (`Some`) instead of evaluated at `u`.
fn freeze_with_factors<'t>(
    p: &CanonicalFluidProblem<'_>,
    u: &[V],
    pressure_values: &[f64],
    q: &[f64],
    time: Option<super::transient::TimeDerivative<'t>>,
    convection_factors: Option<&[V]>,
) -> Result<Frozen<'t>, Error> {
    let n = u.len();
    let m = momentum::assemble_with_factors(
        p,
        u,
        pressure_values,
        q,
        momentum::MomentumMode::Coupled,
        time,
        convection_factors,
    )?;
    let rau = (0..n)
        .map(|c| p.topology.cells[c].volume_m3 * p.policy.momentum_relaxation / m.diagonal[c])
        .collect::<Vec<_>>();
    let rf = pressure::coefficients(p, &rau)?;
    let speed = u
        .iter()
        .map(|v| norm(*v))
        .chain(p.boundaries.iter().filter_map(|b| match b {
            super::boundary::FaceBoundary::Velocity { value, .. } => Some(norm(*value)),
            _ => None,
        }))
        .fold(0.0f64, f64::max);
    let gradients = velocity_gradients(p, u)?;
    let convection = match convection_factors {
        Some(factors) => super::limiter::ConvectionGradients {
            gradients: super::limiter::scaled(&gradients, factors),
            factors: factors.to_vec(),
        },
        None => super::limiter::convection(p, u, &gradients)?,
    };
    let jacobian =
        super::jacobian::assemble(p, &m.matrix, q, time, &gradients, &convection.factors)?;
    let mut frozen = Frozen {
        matrix: m.matrix,
        flux: q.to_vec(),
        time,
        diagonal: m.diagonal,
        rau,
        rf,
        continuity_weight: p.density * speed.max(f64::MIN_POSITIVE.sqrt()),
        viscosity_gradients: gradients,
        jacobian,
        origin: u.to_vec(),
        origin_rows: Vec::new(),
        upwind: Vec::new(),
        convection_factors: convection.factors,
    };
    frozen.upwind = upwind_face_velocities(p, u, q, time, &convection.gradients)?;
    frozen.origin_rows = momentum_rows(p, &frozen, u)?;
    Ok(frozen)
}

/// Momentum rows of the assembled block and of the matrix-free right-hand side at
/// `origin + change`, with coefficients frozen at (origin, pressure, q).
#[cfg(test)]
pub(super) fn assembled_and_matrix_free_rows(
    p: &CanonicalFluidProblem<'_>,
    origin: &[V],
    pressure_values: &[f64],
    q: &[f64],
    change: &[V],
) -> Result<(Vec<f64>, Vec<f64>), Error> {
    let frozen = freeze(p, origin, pressure_values, q, None)?;
    let trial = origin
        .iter()
        .zip(change)
        .map(|(a, b)| add(*a, *b))
        .collect::<Vec<_>>();
    Ok((
        assembled_rows(p, &frozen, &trial)?,
        momentum_rows(p, &frozen, &trial)?,
    ))
}
