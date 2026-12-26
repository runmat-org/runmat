//! Menter's k–ω SST model (F. R. Menter, M. Kuntz and R. Langtry, "Ten years of industrial
//! experience with the SST turbulence model", Turbulence, Heat and Mass Transfer 4, 2003):
//!
//! ```text
//! ∇·(ρuk) = ∇·[(μ + σ_k μ_t)∇k] + P̃_k − β* ρ ω k
//! ∇·(ρuω) = ∇·[(μ + σ_ω μ_t)∇ω] + γ ρ P̃_k/μ_t − β ρ ω² + 2(1 − F₁) ρ σ_ω2 ∇k·∇ω / ω
//! μ_t = ρ a₁ k / max(a₁ω, S F₂),   P̃_k = min(μ_t S², 10 β* ρ k ω)
//! ```
//!
//! Each constant φ blends its inner (k–ω) and outer (k–ε) value as F₁φ₁ + (1 − F₁)φ₂.
//! Each equation is assembled by the shared bounded finite-volume transport
//! ([`crate::assembly::finite_volume_scalar`]): production, the positive part of the
//! cross-diffusion and the Newton remainder βρω² of the ω destruction enter as non-negative
//! sources, destruction and the negative part of the cross-diffusion as non-positive implicit
//! coefficients, so k and ω stay positive.
use super::{
    super::{
        boundary::FaceBoundary, geometry_ops, CanonicalFluidError as Error, CanonicalFluidProblem,
    },
    wall, Closure, TurbulenceStep,
};
use crate::assembly::finite_volume_scalar::{
    cell_gradient, ScalarFace, ScalarTransport, ScalarTransportError,
};

const SIGMA_K: [f64; 2] = [0.85, 1.0];
const SIGMA_OMEGA: [f64; 2] = [0.5, 0.856];
const BETA: [f64; 2] = [0.075, 0.0828];
const GAMMA: [f64; 2] = [5.0 / 9.0, 0.44];
const BETA_STAR: f64 = 0.09;
const A1: f64 = 0.31;
/// Implicit under-relaxation of each segregated k and ω solve.
const RELAXATION: f64 = 0.8;
/// Share of each eddy-viscosity change the flow sees at the next step. The fixed point is
/// unchanged; the flow steps between turbulence updates see a smoothly varying viscosity.
const EDDY_RELAXATION: f64 = 0.5;
/// Largest eddy-to-molecular viscosity ratio: a guard against a transient start in which ω
/// decays faster than k in a cell without production. Converged pipe and channel flows stay
/// orders of magnitude below it.
const MAXIMUM_VISCOSITY_RATIO: f64 = 1e5;
/// Relative tolerance of each linear k and ω solve.
const LINEAR_TOLERANCE: f64 = 1e-10;
const LINEAR_ITERATIONS: usize = 2000;

fn blend(constants: [f64; 2], f1: f64) -> f64 {
    f1 * constants[0] + (1.0 - f1) * constants[1]
}

fn transport_error(error: ScalarTransportError) -> Error {
    match error {
        ScalarTransportError::Cancelled => Error::Cancelled,
        other => Error::Operator(other.to_string()),
    }
}

/// Coefficients of both equations at one state.
struct Coefficients {
    k_faces: Vec<ScalarFace>,
    omega_faces: Vec<ScalarFace>,
    mass_flux: Vec<f64>,
    k_diffusivity: Vec<f64>,
    omega_diffusivity: Vec<f64>,
    k_source: SourceTerms,
    omega_source: SourceTerms,
    omega_fixed: Vec<(usize, f64)>,
    grad_k: Vec<[f64; 3]>,
    grad_omega: Vec<[f64; 3]>,
    /// μ_t per cell and per face (wall faces: the wall-law value).
    cell_eddy: Vec<f64>,
    face_eddy: Vec<f64>,
    y_plus: Vec<f64>,
}

fn coefficients(
    p: &CanonicalFluidProblem<'_>,
    closure: &Closure,
    u: &[[f64; 3]],
    q: &[f64],
    k: &[f64],
    omega: &[f64],
) -> Result<Coefficients, Error> {
    let t = p.topology;
    let (n, faces) = (t.cells.len(), t.faces.len());
    let (rho, mu) = (p.density, p.viscosity);
    let nu = mu / rho;
    let gradients = geometry_ops::velocity_gradients(p, u)?;
    let strain = gradients
        .iter()
        .map(geometry_ops::shear_rate)
        .collect::<Vec<_>>();
    // Face conditions of k and ω.
    let mut k_faces = vec![ScalarFace::Interior; faces];
    let mut omega_faces = vec![ScalarFace::Interior; faces];
    for (i, f) in t.faces.iter().enumerate() {
        if f.neighbor.is_some() {
            continue;
        }
        let (kf, wf) = match (closure.inlet[i], &p.boundaries[i]) {
            (Some((ki, wi)), _) => (ScalarFace::Value(ki), ScalarFace::Value(wi)),
            (None, FaceBoundary::PressureOutlet { .. } | FaceBoundary::Velocity { .. }) => (
                ScalarFace::ZeroGradient {
                    inflow: closure.backflow.0,
                },
                ScalarFace::ZeroGradient {
                    inflow: closure.backflow.1,
                },
            ),
            _ => (
                ScalarFace::ZeroGradient { inflow: 0.0 },
                ScalarFace::ZeroGradient { inflow: 0.0 },
            ),
        };
        k_faces[i] = kf;
        omega_faces[i] = wf;
    }
    let grad_k = cell_gradient(t, k, &k_faces).map_err(transport_error)?;
    let grad_omega = cell_gradient(t, omega, &omega_faces).map_err(transport_error)?;
    let mut f1 = vec![0.0; n];
    let mut cell_eddy = vec![0.0; n];
    let mut cross = vec![0.0; n];
    for c in 0..n {
        let (kc, wc, y) = (k[c], omega[c], closure.wall_distance[c]);
        let dot_kw = (0..3).map(|j| grad_k[c][j] * grad_omega[c][j]).sum::<f64>();
        cross[c] = 2.0 * rho * SIGMA_OMEGA[1] * dot_kw / wc;
        let cd = cross[c].max(1e-10);
        let root = kc.sqrt();
        let near = (root / (BETA_STAR * wc * y)).max(500.0 * nu / (y * y * wc));
        let arg1 = near.min(4.0 * rho * SIGMA_OMEGA[1] * kc / (cd * y * y));
        f1[c] = arg1.powi(4).tanh();
        let arg2 = (2.0 * root / (BETA_STAR * wc * y)).max(500.0 * nu / (y * y * wc));
        let f2 = (arg2 * arg2).tanh();
        cell_eddy[c] =
            (rho * A1 * kc / (A1 * wc).max(strain[c] * f2)).min(MAXIMUM_VISCOSITY_RATIO * mu);
    }
    let mut k_source = (vec![0.0; n], vec![0.0; n]);
    let mut omega_source = (vec![0.0; n], vec![0.0; n]);
    let mut production = (0..n)
        .map(|c| cell_eddy[c] * strain[c] * strain[c])
        .collect::<Vec<_>>();
    // Wall cells: the wall law sets ω and the production; the closest wall face governs.
    let mut wall_cell: Vec<Option<(f64, wall::WallState)>> = vec![None; n];
    let mut face_eddy = vec![0.0; faces];
    let mut y_plus = Vec::with_capacity(closure.walls.len());
    for w in &closure.walls {
        let f = &t.faces[w.face];
        let normal = geometry_ops::scale(f.owner_area_vector_m2, 1.0 / f.area_m2.canonical_value());
        let relative = geometry_ops::sub(u[w.cell], w.velocity);
        let tangential = geometry_ops::sub(
            relative,
            geometry_ops::scale(normal, geometry_ops::dot(relative, normal)),
        );
        let speed = geometry_ops::norm(tangential);
        let state = wall::state(speed, w.distance, rho, nu, BETA[0], BETA_STAR);
        y_plus.push(state.y_plus);
        // Viscous traction μ_eff U/y equals the wall law's τ_w.
        face_eddy[w.face] = if speed > 0.0 {
            (state.shear_stress * w.distance / speed - mu).max(0.0)
        } else {
            0.0
        };
        if wall_cell[w.cell].is_none_or(|(d, _)| w.distance < d) {
            wall_cell[w.cell] = Some((w.distance, state));
        }
    }
    let mut omega_fixed = Vec::new();
    for c in 0..n {
        if let Some((_, state)) = wall_cell[c] {
            production[c] =
                state.log_weight * state.log_production + (1.0 - state.log_weight) * production[c];
            omega_fixed.push((c, state.omega));
        }
    }
    for c in 0..n {
        let (kc, wc) = (k[c], omega[c]);
        let limited = production[c].min(10.0 * BETA_STAR * rho * kc * wc);
        k_source.0[c] = limited;
        k_source.1[c] = -BETA_STAR * rho * wc;
        let (beta, gamma) = (blend(BETA, f1[c]), blend(GAMMA, f1[c]));
        // γ ρ P̃_k / μ_t, which is γ ρ S² where the limiter is inactive.
        let omega_production = if cell_eddy[c] > 0.0 {
            gamma * rho * limited / cell_eddy[c]
        } else {
            gamma * rho * strain[c] * strain[c]
        };
        let cd = (1.0 - f1[c]) * cross[c];
        omega_source.0[c] = omega_production + beta * rho * wc * wc + cd.max(0.0);
        omega_source.1[c] = -2.0 * beta * rho * wc + cd.min(0.0) / wc;
    }
    let mut k_diffusivity = vec![0.0; faces];
    let mut omega_diffusivity = vec![0.0; faces];
    for (i, f) in t.faces.iter().enumerate() {
        let face_value = |values: &[f64]| match f.neighbor {
            Some(other) => 0.5 * (values[f.owner] + values[other]),
            None => values[f.owner],
        };
        let eddy = face_value(&cell_eddy);
        let blended = face_value(&f1);
        k_diffusivity[i] = mu + blend(SIGMA_K, blended) * eddy;
        omega_diffusivity[i] = mu + blend(SIGMA_OMEGA, blended) * eddy;
        // Interior faces, inlets and outlets carry the interpolated μ_t. Wall faces keep the
        // wall-law value set above; symmetry and slip faces carry no shear and keep zero.
        let open = matches!(p.boundaries[i], FaceBoundary::PressureOutlet { .. })
            || closure.inlet[i].is_some();
        if f.neighbor.is_some() || open {
            face_eddy[i] = eddy;
        }
    }
    let mass_flux = q.iter().map(|v| rho * v).collect::<Vec<_>>();
    Ok(Coefficients {
        k_faces,
        omega_faces,
        mass_flux,
        k_diffusivity,
        omega_diffusivity,
        k_source,
        omega_source,
        omega_fixed,
        grad_k,
        grad_omega,
        cell_eddy,
        face_eddy,
        y_plus,
    })
}

/// Factor by which the flow's worst relative residual must fall at a frozen eddy viscosity
/// before the next turbulence update. The flow converges toward the solution of the current
/// viscosity field between updates, so each update sees a consistent velocity, and the
/// pseudo-time continuation is not disturbed by a viscosity change every step.
const FLOW_REDUCTION_PER_UPDATE: f64 = 0.1;
/// Segregated k–ω sweeps per update, each re-linearised at the latest k and ω.
const SWEEPS_PER_UPDATE: usize = 4;

/// The coupling point after each flow step. Evaluates the k and ω residuals at the current
/// velocity; when the flow is accepted, μ_t matches k and ω and both residuals meet the
/// tolerance, reports convergence. Otherwise, once the flow's worst residual `flow_worst` has
/// fallen by [`FLOW_REDUCTION_PER_UPDATE`] since the last update (or the flow is accepted),
/// sweeps k and ω and republishes μ_t.
pub(super) fn advance(
    p: &CanonicalFluidProblem<'_>,
    closure: &Closure,
    u: &[[f64; 3]],
    q: &[f64],
    flow_accepted: bool,
    flow_worst: f64,
) -> Result<TurbulenceStep, Error> {
    let mut state = closure.state.lock().unwrap_or_else(|e| e.into_inner());
    let tolerance = p.policy.physical_relative_tolerance;
    let c = coefficients(p, closure, u, q, &state.k, &state.omega)?;
    let residual_relative = [
        equation(p, &c, Field::K)
            .assemble(1.0, &state.k)
            .and_then(|s| s.relative_residual(&state.k))
            .map_err(transport_error)?,
        equation(p, &c, Field::Omega)
            .assemble(1.0, &state.omega)
            .and_then(|s| s.relative_residual(&state.omega))
            .map_err(transport_error)?,
    ];
    let y_plus_range = super::range(&c.y_plus);
    state.y_plus = c.y_plus.clone();
    // The eddy viscosity the flow used must be the one k and ω imply, not a relaxed lag of it.
    let eddy_lag = c
        .face_eddy
        .iter()
        .enumerate()
        .map(|(face, target)| {
            (closure.face_eddy_viscosity(face) - target).abs() / (p.viscosity + target)
        })
        .fold(0.0f64, f64::max);
    let ratio = |eddy: &[f64]| eddy.iter().fold(0.0f64, |m, v| m.max(*v)) / p.viscosity;
    let unchanged = TurbulenceStep {
        residual_relative,
        eddy_lag_relative: eddy_lag,
        converged: false,
        linear_iterations: 0,
        y_plus_range,
        maximum_viscosity_ratio: ratio(&state.eddy_viscosity),
    };
    if flow_accepted && eddy_lag <= tolerance && residual_relative.iter().all(|r| *r <= tolerance) {
        return Ok(TurbulenceStep {
            converged: true,
            ..unchanged
        });
    }
    let reference = *state.flow_reference.get_or_insert(flow_worst);
    if !flow_accepted && flow_worst > FLOW_REDUCTION_PER_UPDATE * reference {
        return Ok(unchanged);
    }
    let mut linear_iterations = 0;
    let mut current = c;
    for _ in 0..SWEEPS_PER_UPDATE {
        let (k, k_iterations) = equation(p, &current, Field::K)
            .assemble(RELAXATION, &state.k)
            .and_then(|s| {
                s.solve(
                    &state.k,
                    LINEAR_TOLERANCE,
                    LINEAR_ITERATIONS,
                    Some(closure.floor.0),
                )
            })
            .map_err(transport_error)?;
        state.k = k;
        // ω takes the new k in its production, cross-diffusion and limiter.
        current = coefficients(p, closure, u, q, &state.k, &state.omega)?;
        let (omega, omega_iterations) = equation(p, &current, Field::Omega)
            .assemble(RELAXATION, &state.omega)
            .and_then(|s| {
                s.solve(
                    &state.omega,
                    LINEAR_TOLERANCE,
                    LINEAR_ITERATIONS,
                    Some(closure.floor.1),
                )
            })
            .map_err(transport_error)?;
        state.omega = omega;
        current = coefficients(p, closure, u, q, &state.k, &state.omega)?;
        linear_iterations += k_iterations + omega_iterations;
    }
    let relaxed = current
        .face_eddy
        .iter()
        .enumerate()
        .map(|(face, new)| {
            let old = closure.face_eddy_viscosity(face);
            old + EDDY_RELAXATION * (new - old)
        })
        .collect::<Vec<_>>();
    closure.publish(&relaxed);
    if tracing::enabled!(tracing::Level::DEBUG) {
        let span = |v: &[f64]| super::range(v);
        let (peak, _) = current
            .cell_eddy
            .iter()
            .enumerate()
            .fold(
                (0, 0.0f64),
                |(i, m), (c, v)| if *v > m { (c, *v) } else { (i, m) },
            );
        tracing::debug!(
            k = ?span(&state.k),
            omega = ?span(&state.omega),
            production = ?span(&current.k_source.0),
            peak_eddy_ratio = current.cell_eddy[peak] / p.viscosity,
            peak_z = p.topology.cells[peak].centroid_m[2],
            peak_wall_distance = closure.wall_distance[peak],
            "turbulence sweep"
        );
    }
    state.eddy_viscosity = current.cell_eddy;
    // The flow's residual after this change becomes the next reference.
    state.flow_reference = None;
    Ok(TurbulenceStep {
        linear_iterations,
        maximum_viscosity_ratio: ratio(&state.eddy_viscosity),
        ..unchanged
    })
}

#[derive(Clone, Copy)]
enum Field {
    K,
    Omega,
}

/// Constant and linearized source coefficients of one transport equation, per cell.
type SourceTerms = (Vec<f64>, Vec<f64>);

fn equation<'c>(
    p: &'c CanonicalFluidProblem<'_>,
    c: &'c Coefficients,
    field: Field,
) -> ScalarTransport<'c> {
    let (diffusivity, faces, source, fixed, gradient): (_, _, &SourceTerms, &[(usize, f64)], _) =
        match field {
            Field::K => (&c.k_diffusivity, &c.k_faces, &c.k_source, &[], &c.grad_k),
            Field::Omega => (
                &c.omega_diffusivity,
                &c.omega_faces,
                &c.omega_source,
                &c.omega_fixed,
                &c.grad_omega,
            ),
        };
    ScalarTransport {
        topology: p.topology,
        pattern: &p.operator_pattern,
        face_mass_flux: &c.mass_flux,
        face_diffusivity: diffusivity,
        faces,
        source_constant: &source.0,
        source_linear: &source.1,
        fixed,
        previous_gradient: Some(gradient),
    }
}
