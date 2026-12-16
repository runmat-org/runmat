//! The outer loop of the coupled solve: one Picard step per iteration, solved by flexible
//! GMRES with the SIMPLE block preconditioner.
use super::super::{
    geometry_ops::*,
    linear,
    linear::{momentum_amg_options, within_admission, PreconditionerEnvelope},
    pressure, recovery, CanonicalFluidError as Error, CanonicalFluidProblem, CanonicalFluidResult,
};
use super::simple::{
    convection_dominated, pressure_schur, skew_fraction, ComponentPreconditioner, MomentumFactors,
    SimplePreconditioner,
};
use super::{face_flux, freeze, residual, split};
use crate::solve::shared_sparse::{ambient_plan, control, with_plan, CsrArrays};
use runmat_sparse_solvers::{
    krylov::GmresWorkspace,
    krylov::PreconditionerSide,
    operator::FnOperator,
    precond::{Amg, AmgOptions},
    SolverError,
};

/// Relative reduction of the coupled linear residual per Picard step (inexact Newton).
const LINEAR_REDUCTION: f64 = 1e-3;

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
            let q = pressure::h_flux(p, &u, &vec![[0.0; 3]; n])?;
            (u, vec![0.0; n], q)
        }
    };
    let mut linear_iterations = 0u64;
    let mut last = [f64::INFINITY; 5];
    let mut worst = String::from("not evaluated");
    let mut first_worst: Option<f64> = None;
    for iteration in 1..=p.policy.maximum_outer_iterations {
        if crate::is_fea_cancelled() {
            return Err(Error::Cancelled);
        }
        let step_clock = runmat_time::Instant::now();
        let frozen = freeze(p, &u, &pressure_values, &q, time)?;
        let base_residual = residual(p, &frozen, &u, &pressure_values)?;
        let base_gradient = pressure_gradient(p, &pressure_values)?;
        let base_force = pressure_force(p, &pressure_values, &base_gradient)?;
        let blocks = super::super::jacobian::component_operators(
            p,
            &frozen.matrix,
            &frozen.viscosity_gradients,
        )?;
        let skew = skew_fraction(&blocks[0].view());
        let convective = convection_dominated(skew);
        let (laplacian, outlets) = pressure_schur(p, &frozen.rf, &frozen.rau, convective)?;
        let pressure_arrays = CsrArrays::of(&laplacian);
        let planned = PreconditionerEnvelope::for_counts(n as u64, p.reservation.sparse_entries)
            .ok_or(Error::Resource("planned preconditioner envelope"))?;
        let mut setup_seconds = 0.0;
        let mut inner = [0u64; 3];
        let solved = with_plan(ambient_plan(), || {
            let momentum_view = frozen.jacobian.view(&p.momentum_jacobian);
            let pressure_view = pressure_arrays.view();
            // Each velocity component is preconditioned by its implicit operator's factors:
            // smoothed-aggregation AMG (a weak strength threshold keeps the thin-cell couplings
            // of graded meshes in the aggregates) or, where convection dominates, ILU(0). The
            // inner solve applies the full block J.
            let component = |k: usize| {
                if convective {
                    return Ok::<_, SolverError>(MomentumFactors::Ilu(
                        runmat_sparse_solvers::precond::Ilu0::new(blocks[k].view(), false)?,
                    ));
                }
                let amg = Amg::new(blocks[k].view(), momentum_amg_options(), control())?;
                within_admission(&amg, &planned)?;
                Ok(MomentumFactors::Amg(amg))
            };
            let momentum_preconditioner = ComponentPreconditioner {
                n,
                factors: [component(0)?, component(1)?, component(2)?],
            };
            let amg = Amg::new(pressure_view, AmgOptions::default(), control())?;
            within_admission(&amg, &planned)?;
            let zero_force = pressure_force(
                p,
                &vec![0.0; n],
                &pressure_gradient(p, &vec![0.0; n])
                    .map_err(|e| SolverError::Breakdown(e.to_string()))?,
            )
            .map_err(|e| SolverError::Breakdown(e.to_string()))?;
            let preconditioner = SimplePreconditioner {
                zero_force,
                base_gradient,
                base_force,
                momentum_iterations: Default::default(),
                pressure_iterations: Default::default(),
                applications: Default::default(),
                momentum_workspace: Default::default(),
                pressure_workspace: Default::default(),
                p,
                frozen: &frozen,
                momentum: &momentum_view,
                momentum_preconditioner: &momentum_preconditioner,
                pressure: &pressure_view,
                pressure_preconditioner: &amg,
                base_u: &u,
                base_p: &pressure_values,
                base_residual: &base_residual,
                outlets: &outlets,
            };
            let operator = FnOperator {
                nrows: 4 * n,
                ncols: 4 * n,
                apply: |x: &[f64], y: &mut [f64]| {
                    let (du, dp) = split(x, n);
                    let trial_u = (0..n).map(|c| add(u[c], du[c])).collect::<Vec<_>>();
                    let trial_p = (0..n)
                        .map(|c| pressure_values[c] + dp[c])
                        .collect::<Vec<_>>();
                    let shifted = residual(p, &frozen, &trial_u, &trial_p)
                        .map_err(|e| SolverError::Breakdown(e.to_string()))?;
                    for (y, (s, b)) in y.iter_mut().zip(shifted.iter().zip(&base_residual)) {
                        *y = s - b;
                    }
                    Ok(())
                },
            };
            let rhs = base_residual.iter().map(|v| -v).collect::<Vec<_>>();
            let mut step = vec![0.0; 4 * n];
            setup_seconds = step_clock.elapsed().as_secs_f64();
            let report = linear::restarted_gmres(
                &mut GmresWorkspace::default(),
                &operator,
                Some(&preconditioner),
                &rhs,
                &mut step,
                LINEAR_REDUCTION.max(p.policy.linear_relative_tolerance),
                p.policy.maximum_linear_iterations,
                p.policy.gmres_restart,
                PreconditionerSide::Flexible,
            )?;
            let load =
                |c: &std::sync::atomic::AtomicU64| c.load(std::sync::atomic::Ordering::Relaxed);
            inner = [
                load(&preconditioner.applications),
                load(&preconditioner.momentum_iterations),
                load(&preconditioner.pressure_iterations),
            ];
            Ok::<_, SolverError>((step, report))
        });
        let (step, report) = solved.map_err(|error| match error {
            SolverError::Cancelled => Error::Cancelled,
            SolverError::OverBudget { .. } => {
                Error::Resource("preconditioner exceeds original admission")
            }
            other => Error::Operator(other.to_string()),
        })?;
        tracing::debug!(
            iteration,
            iterations = report.iterations,
            relative_residual = report.relative_residual,
            restart = p.policy.gmres_restart,
            cells = n,
            skew,
            convective,
            preconditioner_applications = inner[0],
            momentum_inner_iterations = inner[1],
            pressure_inner_iterations = inner[2],
            setup_seconds,
            krylov_seconds = step_clock.elapsed().as_secs_f64() - setup_seconds,
            "fluid coupled FGMRES step"
        );
        linear_iterations += report.iterations as u64;
        let (du, mut dp) = split(&step, n);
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
        tracing::debug!(
            iteration,
            momentum = last[0],
            continuity = last[1],
            flux = last[2],
            global_momentum = last[3],
            maximum_cell_momentum = last[4],
            seconds = step_clock.elapsed().as_secs_f64(),
            "fluid coupled Picard step"
        );
        let (worst_relative, description) = recovery::describe_worst_cell(p, &residual);
        let first = *first_worst.get_or_insert(worst_relative);
        worst = format!("{description}; it was {first:e} at the first evaluated step");
        if residual.accepted(p.policy.physical_relative_tolerance) {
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
            });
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
