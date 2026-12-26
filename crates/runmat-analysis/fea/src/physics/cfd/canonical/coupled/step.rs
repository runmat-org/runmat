//! The outer loop of the coupled solve: one pseudo-transient Picard step per iteration, each
//! solved inexactly by flexible GMRES with the SIMPLE block preconditioner.
use super::super::{
    boundary::FaceBoundary,
    geometry_ops::*,
    linear::{self, momentum_amg_options, within_admission, PreconditionerEnvelope},
    recovery,
    turbulence::TurbulenceStep,
    CanonicalFluidError as Error, CanonicalFluidProblem, CanonicalFluidResidual,
    CanonicalFluidResult,
};
use super::continuation::{self, Forcing, Measure, PseudoTime, Stagnation, Verdict};
use super::simple::{
    convection_dominated, pressure_schur, skew_fraction, ComponentPreconditioner, InnerSolve,
    MomentumPreconditioner, SimplePreconditioner,
};
use super::{face_flux, face_flux_with, freeze, linear_action, residual, split, Frozen};
use crate::solve::shared_sparse::{ambient_plan, control, with_plan, CsrArrays};
use runmat_sparse_solvers::{
    krylov::{GmresWorkspace, KrylovReport, PreconditionerSide},
    operator::FnOperator,
    precond::Amg,
    SolverError,
};

/// Inner solve of each block of the SIMPLE sweep: a few right-preconditioned GMRES
/// iterations. On the uniform-inlet square duct (49 920 cells, cell Péclet about 75, 8
/// threads) five iterations converge in 654 s, against 609 s for one preconditioner
/// application and 957 s for 40 iterations. One application is the cheapest there but stalls
/// sooner on harder steps: at a fixed forcing term of 1e-3 the duct's first three steps take
/// 756, 457 and 1 000 FGMRES iterations with one application, against 75, 252 and 936 with
/// five momentum iterations.
const INNER_SOLVE: InnerSolve = InnerSolve {
    iterations: 5,
    reduction: 1e-2,
};

/// Factor on the continuity rows that gives them the momentum rows' right-hand-side norm
/// (1 when either block is zero).
fn block_scale(rhs: &[f64], n: usize) -> f64 {
    let norm = |values: &[f64]| values.iter().fold(0.0f64, |s, v| s.hypot(*v));
    let (momentum, continuity) = (norm(&rhs[..3 * n]), norm(&rhs[3 * n..]));
    if momentum > 0.0 && continuity > 0.0 && (momentum / continuity).is_finite() {
        momentum / continuity
    } else {
        1.0
    }
}

/// The sweep preconditioner on the block-scaled system: undo the continuity rows' scale on
/// the residual before the sweep reads it.
struct BlockScaled<'a, P> {
    inner: &'a P,
    n: usize,
    continuity_scale: f64,
}

impl<P: runmat_sparse_solvers::Preconditioner<f64>> runmat_sparse_solvers::Preconditioner<f64>
    for BlockScaled<'_, P>
{
    fn apply(&self, r: &[f64], z: &mut [f64]) -> runmat_sparse_solvers::SolverResult<()> {
        let mut unscaled = r.to_vec();
        unscaled[3 * self.n..]
            .iter_mut()
            .for_each(|v| *v /= self.continuity_scale);
        self.inner.apply(&unscaled, z)
    }
    fn label(&self) -> &'static str {
        "block-scaled-simple"
    }
    fn is_symmetric_positive_definite(&self) -> bool {
        false
    }
}

/// What one linear step did, for the step's log line.
struct LinearStep {
    increment: Vec<f64>,
    report: KrylovReport,
    skew: f64,
    applications: u64,
    momentum_iterations: u64,
    pressure_iterations: u64,
    /// The linear residual of the momentum rows and of the continuity rows after the step,
    /// each relative to that block of the right-hand side.
    block_residuals: [f64; 2],
}

/// Solve `(J_c + diag(s)) δ = −R(u, p)` for the coupled increment δ = (δu, δp) to the relative
/// tolerance `eta`, where `J_c` is the coupled linearization at the frozen coefficients and `s`
/// the pseudo-time shift of the momentum rows.
fn linear_step(
    p: &CanonicalFluidProblem<'_>,
    frozen: &Frozen<'_>,
    u: &[V],
    pressure_values: &[f64],
    base_residual: &[f64],
    shift: &[f64],
    eta: f64,
) -> Result<LinearStep, Error> {
    let n = u.len();
    let base_gradient = pressure_gradient(p, pressure_values)?;
    let base_force = pressure_force(p, pressure_values, &base_gradient)?;
    // The flux at the iterate under this step's Rhie–Chow coefficients: the origin of the flux
    // change in the Newton part of the convection linearization.
    let base_flux = face_flux_with(p, frozen, u, pressure_values, &base_gradient, &base_force)?;
    let mut blocks = super::super::jacobian::component_operators(
        p,
        &frozen.matrix,
        &frozen.viscosity_gradients,
    )?;
    let skew = skew_fraction(&blocks[0].view());
    let convective = convection_dominated(skew);
    for block in &mut blocks {
        block.add_diagonal(shift);
    }
    // Share of each cell's momentum diagonal left after the pseudo-time shift.
    let retention = (0..n)
        .map(|c| frozen.diagonal[c] / (frozen.diagonal[c] + shift[c]))
        .collect::<Vec<_>>();
    let (laplacian, outlets) =
        pressure_schur(p, &frozen.rf, &frozen.rau, convective, Some(&retention))?;
    let pressure_arrays = CsrArrays::of(&laplacian);
    let planned = PreconditionerEnvelope::for_counts(n as u64, p.reservation.sparse_entries)
        .ok_or(Error::Resource("planned preconditioner envelope"))?;
    // The momentum block of the step: J plus the velocity part of the flux Newton term plus
    // the pseudo-time shift.
    let mut momentum_block = super::super::jacobian::convection_newton(p, &frozen.upwind)?;
    momentum_block.add(&frozen.jacobian);
    momentum_block.add_diagonal(&p.momentum_jacobian, shift)?;
    let momentum = momentum_block.view(&p.momentum_jacobian);
    let momentum_operator = momentum_block.operator(&p.momentum_jacobian);
    let solved = with_plan(ambient_plan(), || {
        let pressure_view = pressure_arrays.view();
        let momentum_preconditioner = if convective {
            MomentumPreconditioner::Block(Box::new(linear::convective_momentum_preconditioner(
                momentum,
            )?))
        } else {
            // Per velocity component, the implicit operator's smoothed-aggregation AMG (a weak
            // strength threshold keeps the thin-cell couplings of graded meshes in the
            // aggregates).
            let component = |k: usize| {
                let amg = Amg::new(blocks[k].view(), momentum_amg_options(), control())?;
                within_admission(&amg, &planned)?;
                Ok::<_, SolverError>(amg)
            };
            MomentumPreconditioner::Components(Box::new(ComponentPreconditioner {
                n,
                factors: [component(0)?, component(1)?, component(2)?],
            }))
        };
        let amg = Amg::new(pressure_view, linear::pressure_amg_options(), control())?;
        within_admission(&amg, &planned)?;
        let zero_force = pressure_force(
            p,
            &vec![0.0; n],
            &pressure_gradient(p, &vec![0.0; n])
                .map_err(|e| SolverError::Breakdown(e.to_string()))?,
        )
        .map_err(|e| SolverError::Breakdown(e.to_string()))?;
        let preconditioner = SimplePreconditioner {
            p,
            frozen,
            momentum: &momentum_operator,
            momentum_preconditioner: &momentum_preconditioner,
            momentum_solve: INNER_SOLVE,
            pressure: &pressure_view,
            pressure_preconditioner: &amg,
            pressure_solve: INNER_SOLVE,
            shift,
            base_u: u,
            base_p: pressure_values,
            base_residual,
            base_gradient,
            base_force,
            momentum_iterations: Default::default(),
            pressure_iterations: Default::default(),
            applications: Default::default(),
            outlets: &outlets,
            zero_force,
            momentum_workspace: Default::default(),
            pressure_workspace: Default::default(),
        };
        let operator = FnOperator {
            nrows: 4 * n,
            ncols: 4 * n,
            apply: |x: &[f64], y: &mut [f64]| {
                let action =
                    linear_action(p, frozen, u, pressure_values, base_residual, &base_flux, x)
                        .map_err(|e| SolverError::Breakdown(e.to_string()))?;
                y.copy_from_slice(&action);
                for k in 0..3 {
                    for c in 0..n {
                        y[k * n + c] += shift[c] * x[k * n + c];
                    }
                }
                Ok(())
            },
        };
        let rhs = base_residual.iter().map(|v| -v).collect::<Vec<_>>();
        // Equilibrate the two blocks inside the linear solve: the continuity rows are scaled so
        // their right-hand side has the momentum rows' norm, and the Krylov tolerance then binds
        // on both blocks. Unscaled, a step meets its tolerance through the momentum rows alone
        // and leaves the continuity rows unsolved (relative residual near 1).
        let continuity_scale = block_scale(&rhs, n);
        let scaled_operator = FnOperator {
            nrows: 4 * n,
            ncols: 4 * n,
            apply: |x: &[f64], y: &mut [f64]| {
                runmat_sparse_solvers::LinearOperator::apply(&operator, x, y)?;
                y[3 * n..].iter_mut().for_each(|v| *v *= continuity_scale);
                Ok(())
            },
        };
        let scaled_preconditioner = BlockScaled {
            inner: &preconditioner,
            n,
            continuity_scale,
        };
        let mut scaled_rhs = rhs.clone();
        scaled_rhs[3 * n..]
            .iter_mut()
            .for_each(|v| *v *= continuity_scale);
        let mut increment = vec![0.0; 4 * n];
        let report = linear::restarted_gmres(
            &mut GmresWorkspace::default(),
            &scaled_operator,
            Some(&scaled_preconditioner),
            &scaled_rhs,
            &mut increment,
            eta,
            p.policy.maximum_linear_iterations,
            p.policy.gmres_restart,
            PreconditionerSide::Flexible,
        )?;
        // The true residual of each block, so a step that met its tolerance through one
        // block alone shows in the log.
        let mut action = vec![0.0; 4 * n];
        runmat_sparse_solvers::LinearOperator::apply(&operator, &increment, &mut action)?;
        let block = |range: std::ops::Range<usize>| {
            let residual = range
                .clone()
                .map(|i| rhs[i] - action[i])
                .fold(0.0f64, f64::hypot);
            let scale = range.map(|i| rhs[i]).fold(0.0f64, f64::hypot);
            recovery::relative(residual, scale)
        };
        let block_residuals = [block(0..3 * n), block(3 * n..4 * n)];
        let load = |c: &std::sync::atomic::AtomicU64| c.load(std::sync::atomic::Ordering::Relaxed);
        Ok::<_, SolverError>(LinearStep {
            increment,
            report,
            skew,
            applications: load(&preconditioner.applications),
            momentum_iterations: load(&preconditioner.momentum_iterations),
            pressure_iterations: load(&preconditioner.pressure_iterations),
            block_residuals,
        })
    });
    solved.map_err(|error| match error {
        SolverError::Cancelled => Error::Cancelled,
        SolverError::OverBudget { .. } => {
            Error::Resource("preconditioner exceeds original admission")
        }
        other => Error::Operator(other.to_string()),
    })
}

/// The acceptance measures of a residual, each over the tolerance.
fn measures(residual: &CanonicalFluidResidual, tolerance: f64) -> [Measure; 5] {
    let cell = residual
        .cell_momentum_relative
        .iter()
        .copied()
        .fold(0.0, f64::max);
    [
        (residual.momentum_relative, "momentum"),
        (residual.continuity_relative, "continuity"),
        (residual.flux_constitutive_relative, "flux"),
        (residual.global_momentum_relative, "global momentum"),
        (cell, "maximum cell momentum"),
    ]
    .map(|(value, name)| {
        (
            if value.is_finite() {
                value
            } else {
                f64::INFINITY
            } / tolerance,
            name,
        )
    })
}

/// The largest of the relative errors that decide whether a flow step is accepted: those of the
/// flow and, for a turbulent flow, those of the k and ω equations and the eddy viscosity. All
/// have the same tolerance, so the step is accepted exactly when this error meets it.
pub(super) fn remaining_error(
    residual: &CanonicalFluidResidual,
    turbulence: Option<&TurbulenceStep>,
) -> f64 {
    recovery::largest([
        residual.largest_relative(),
        turbulence.map_or(0.0, TurbulenceStep::largest_relative),
    ])
}

/// The progress line of a flow step.
fn step_line(step: usize, remaining: f64, tolerance: f64) -> String {
    if !remaining.is_finite() {
        return format!("Flow step {step}: remaining error not finite, target {tolerance:e}");
    }
    format!(
        "Flow step {step}: remaining error {}, target {tolerance:e}",
        shown_error(remaining, tolerance)
    )
}

/// `error` with two significant digits, or as many as keep it on its side of the tolerance: an
/// error above the tolerance never reads as one that meets it, nor the reverse.
fn shown_error(error: f64, tolerance: f64) -> String {
    let meets = |value: f64| value <= tolerance;
    (1..17)
        .map(|digits| format!("{error:.digits$e}"))
        .find(|shown| {
            shown
                .parse()
                .is_ok_and(|value| meets(value) == meets(error))
        })
        .unwrap_or_else(|| format!("{error:e}"))
}

/// Number of outlet faces carrying inflow and their share of the outlet's volume flux.
fn outlet_backflow(p: &CanonicalFluidProblem<'_>, q: &[f64]) -> (usize, f64) {
    let (mut faces, mut inflow, mut total) = (0usize, 0.0f64, 0.0f64);
    for (i, f) in p.topology.faces.iter().enumerate() {
        if f.neighbor.is_none() && matches!(p.boundaries[i], FaceBoundary::PressureOutlet { .. }) {
            total += q[i].abs();
            if q[i] < 0.0 {
                faces += 1;
                inflow -= q[i];
            }
        }
    }
    (faces, if total > 0.0 { inflow / total } else { 0.0 })
}

pub(in super::super) fn solve_with_time(
    p: &CanonicalFluidProblem<'_>,
    initial: Option<super::super::transient::CanonicalFluidFields<'_>>,
    time: Option<super::super::transient::TimeDerivative<'_>>,
    numerical_input_identity: runmat_execution::Digest,
) -> Result<CanonicalFluidResult, Error> {
    let n = p.topology.cells.len();
    let (mut u, mut pressure_values, mut q) = match initial {
        Some(fields) => (
            fields.velocity_m_per_s.canonical_values().to_vec(),
            fields.pressure_fluctuation_pa.canonical_values().to_vec(),
            fields.face_volume_flux_m3_per_s.canonical_values().to_vec(),
        ),
        None => {
            let u = vec![[0.0; 3]; n];
            let q = super::super::pressure::h_flux(p, &u, &vec![[0.0; 3]; n])?;
            (u, vec![0.0; n], q)
        }
    };
    let tolerance = p.policy.physical_relative_tolerance;
    let progress_line = crate::progress::solver::LineScope::open("Flow step 1");
    let mut linear_iterations = 0u64;
    let mut last = [f64::INFINITY; 5];
    let mut worst = String::from("not evaluated");
    let mut first_worst: Option<f64> = None;
    let mut pseudo_time = PseudoTime::new(time.is_none());
    let mut forcing = Forcing::new();
    let mut stagnation = Stagnation::new();
    let solve_clock = runmat_time::Instant::now();
    for iteration in 1..=p.policy.maximum_outer_iterations {
        if crate::is_fea_cancelled() {
            return Err(Error::Cancelled);
        }
        let step_clock = runmat_time::Instant::now();
        // The outlet's inflow pressure is lagged on the flux this Newton step starts from.
        p.outlet_inflow_pressure.bind(p, &q);
        let frozen = freeze(p, &u, &pressure_values, &q, time)?;
        let base_residual = residual(p, &frozen, &u, &pressure_values)?;
        let norm = base_residual.iter().map(|v| v * v).sum::<f64>().sqrt();
        let cfl = pseudo_time.advance(norm);
        let eta = forcing.eta(norm).max(p.policy.linear_relative_tolerance);
        let shift = continuation::shift(p, &q, cfl);
        let setup_seconds = step_clock.elapsed().as_secs_f64();
        let step = linear_step(
            p,
            &frozen,
            &u,
            &pressure_values,
            &base_residual,
            &shift,
            eta,
        )?;
        linear_iterations += step.report.iterations as u64;
        let (du, mut dp) = split(&step.increment, n);
        // A closed component's pressure is defined up to a constant, which the Krylov step may
        // carry at any magnitude: remove it from the increment before it reaches the iterate.
        p.pressure_reference_plan.normalize(p, &mut dp)?;
        for c in 0..n {
            u[c] = add(u[c], du[c]);
            pressure_values[c] += dp[c];
        }
        p.pressure_reference_plan
            .normalize(p, &mut pressure_values)?;
        if u.iter()
            .flatten()
            .chain(&pressure_values)
            .any(|v| !v.is_finite())
        {
            return Err(Error::Invalid("nonfinite coupled iterate"));
        }
        q = face_flux(p, &frozen, &u, &pressure_values)?;
        let residual = recovery::evaluate_with_time(p, &u, &pressure_values, &q, time)?;
        last = [
            residual.momentum_relative,
            residual.continuity_relative,
            residual.flux_constitutive_relative,
            residual.global_momentum_relative,
            residual
                .cell_momentum_relative
                .iter()
                .copied()
                .fold(0.0, f64::max),
        ];
        let measures = measures(&residual, tolerance);
        let (backflow_faces, backflow_share) = outlet_backflow(p, &q);
        let seconds = step_clock.elapsed().as_secs_f64();
        tracing::info!(
            iteration,
            krylov_iterations = step.report.iterations,
            linear_relative_residual = step.report.relative_residual,
            linear_target = eta,
            residual_norm = norm,
            cfl = cfl.unwrap_or(f64::INFINITY),
            momentum = last[0],
            continuity = last[1],
            flux = last[2],
            global_momentum = last[3],
            maximum_cell_momentum = last[4],
            backflow_faces,
            backflow_share,
            linear_momentum_residual = step.block_residuals[0],
            linear_continuity_residual = step.block_residuals[1],
            skew = step.skew,
            preconditioner_applications = step.applications,
            momentum_inner_iterations = step.momentum_iterations,
            pressure_inner_iterations = step.pressure_iterations,
            setup_seconds,
            seconds,
            total_seconds = solve_clock.elapsed().as_secs_f64(),
            "fluid coupled step"
        );
        let detail = format!(
            "flow step {iteration}: {} Krylov iterations to {:.1e} (target {eta:.0e}), CFL {}, \
             momentum {:.2e}, continuity {:.2e}, flux {:.2e}, global momentum {:.2e}, cell \
             momentum {:.2e} (tolerance {tolerance:.0e}), {backflow_faces} outlet faces in \
             backflow, {seconds:.1} s",
            step.report.iterations,
            step.report.relative_residual,
            cfl.map_or("off".into(), |c| format!("{c:.3e}")),
            last[0],
            last[1],
            last[2],
            last[3],
            last[4],
        );
        let (worst_relative, description) = recovery::describe_worst_cell(p, &residual);
        let first = *first_worst.get_or_insert(worst_relative);
        worst = format!("{description}; it was {first:e} at the first evaluated step");
        // The k and ω equations are solved segregated after each flow step; the step is
        // accepted when the flow and both turbulence residuals meet the tolerance together.
        let flow_accepted = residual.accepted(tolerance);
        let flow_worst = last.iter().copied().fold(0.0f64, f64::max);
        let turbulence = p.advance_turbulence(&u, &q, flow_accepted, flow_worst)?;
        if let Some(t) = turbulence {
            linear_iterations += t.linear_iterations as u64;
            tracing::info!(
                iteration,
                k_residual = t.residual_relative[0],
                omega_residual = t.residual_relative[1],
                y_plus_minimum = t.y_plus_range[0],
                y_plus_maximum = t.y_plus_range[1],
                maximum_viscosity_ratio = t.maximum_viscosity_ratio,
                "fluid turbulence step"
            );
        }
        let accepted = flow_accepted && turbulence.is_none_or(|t| t.converged);
        let remaining = remaining_error(&residual, turbulence.as_ref());
        debug_assert_eq!(remaining <= tolerance, accepted);
        let line = step_line(iteration, remaining, tolerance);
        progress_line.set(&line);
        crate::progress::report_logged_step("fluid_flow", iteration, line, detail);
        if accepted {
            let pressure_pa = pressure_values
                .iter()
                .zip(p.pressure_reference_pa.canonical_values())
                .map(|(value, reference)| {
                    let absolute = value + reference;
                    if absolute.is_finite() {
                        Ok(absolute)
                    } else {
                        Err(Error::Invalid("nonfinite absolute pressure projection"))
                    }
                })
                .collect::<Result<Vec<_>, _>>()?;
            return Ok(CanonicalFluidResult {
                numerical_input_identity,
                authored_authority_identity: p.authored_authority_identity,
                velocity_m_per_s: runmat_types::physical::Quantity::new(u),
                pressure_pa: runmat_types::physical::Quantity::new(pressure_pa),
                pressure_fluctuation_pa: runmat_types::physical::Quantity::new(pressure_values),
                pressure_reference_pa: p.pressure_reference_pa.clone(),
                face_volume_flux_m3_per_s: runmat_types::physical::Quantity::new(q),
                outer_iterations: iteration,
                linear_iterations,
                residual,
                turbulence: p.turbulence_fields(turbulence),
                convection_factors: None,
            });
        }
        // While the flow sits at its tolerance and only k and ω still move, the flow measures
        // carry no progress signal: stagnation is judged on the flow alone.
        if flow_accepted {
            continue;
        }
        match stagnation.record(iteration, &measures, step.report.relative_residual, eta) {
            Verdict::Continue => {}
            Verdict::LinearStall => pseudo_time.retreat(),
            Verdict::Stagnated(reason) => {
                return Err(Error::Stagnated {
                    outer_iterations: iteration,
                    linear_iterations,
                    reason,
                    worst_cell: worst,
                })
            }
        }
    }
    Err(Error::IterationExhausted {
        outer_iterations: p.policy.maximum_outer_iterations,
        linear_iterations,
        momentum_relative: last[0],
        continuity_relative: last[1],
        flux_constitutive_relative: last[2],
        global_momentum_relative: last[3],
        maximum_cell_momentum_relative: last[4],
        worst_cell: worst,
    })
}

#[cfg(test)]
mod line_tests {
    use super::*;

    #[test]
    fn a_flow_step_line_shows_the_error_on_its_side_of_the_target() {
        assert_eq!(
            step_line(3, 9.54e-4, 1e-8),
            "Flow step 3: remaining error 9.5e-4, target 1e-8"
        );
        assert_eq!(shown_error(1.04e-8, 1e-8), "1.04e-8");
        assert_eq!(shown_error(9.96e-9, 1e-8), "1.0e-8");
        assert_eq!(shown_error(1.249e-8, 1.25e-8), "1.2e-8");
        assert_eq!(shown_error(1.26e-8, 1.26e-8), "1.26e-8");
        assert_eq!(
            step_line(1, f64::INFINITY, 1e-8),
            "Flow step 1: remaining error not finite, target 1e-8"
        );
    }

    #[test]
    fn the_largest_error_does_not_lose_a_value_that_is_not_finite() {
        assert_eq!(recovery::largest([1e-3, 2e-2, 0.0]), 2e-2);
        assert_eq!(recovery::largest([1e-3, f64::NAN, 0.5]), f64::INFINITY);
        assert_eq!(recovery::largest([]), 0.0);
    }
}
