//! Coupled pressure–velocity solve: Picard linearization of convection and viscosity, then
//! the whole momentum + continuity system for (u, p) at once by flexible GMRES from the shared
//! sparse layer, preconditioned by one SIMPLE sweep (momentum predictor, a pressure Schur
//! approximation — Rhie–Chow Laplacian plus the viscous term — by AMG, velocity correction).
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

/// Weighted continuity rows `w·div q` of the face flux `q`, in face order.
fn continuity_rows(p: &CanonicalFluidProblem<'_>, frozen: &Frozen<'_>, q: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; p.topology.cells.len()];
    for (i, f) in p.topology.faces.iter().enumerate() {
        out[f.owner] += frozen.continuity_weight * q[i];
        if let Some(other) = f.neighbor {
            out[other] -= frozen.continuity_weight * q[i];
        }
    }
    out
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
        .view(&p.momentum_jacobian)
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
    let n = u.len();
    let m = momentum::assemble_with_time(
        p,
        u,
        pressure_values,
        q,
        momentum::MomentumMode::Coupled,
        time,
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
    let jacobian = super::jacobian::assemble(p, &m.matrix, q, time, &gradients)?;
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
    };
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
