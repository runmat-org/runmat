use super::{
    geometry_ops::*, linear, momentum, pressure, recovery, CanonicalFluidError as Error,
    CanonicalFluidProblem, CanonicalFluidResult,
};

pub(super) fn solve(p: &CanonicalFluidProblem<'_>) -> Result<CanonicalFluidResult, Error> {
    solve_with_time(p, None, None, p.numerical_input_identity)
}

pub(super) fn solve_with_time(
    p: &CanonicalFluidProblem<'_>,
    initial: Option<super::transient::CanonicalFluidFields<'_>>,
    time: Option<super::transient::TimeDerivative<'_>>,
    numerical_input_identity: runmat_execution::Digest,
) -> Result<CanonicalFluidResult, Error> {
    if crate::is_fea_cancelled() {
        return Err(Error::Cancelled);
    }
    if p.policy.pressure_velocity_coupling == super::PressureVelocityCoupling::Coupled {
        return super::coupled::solve_with_time(p, initial, time, numerical_input_identity);
    }
    let n = p.topology.cells.len();
    let initial_is_rest = initial.is_none();
    let (mut u, mut pressure_fluctuation, mut q) = match initial {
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
    // A steady solve from rest reaches the admitted γ = 1 equations through the policy's blend
    // continuation; a warm or timed start is already near them and solves at γ = 1.
    let continuation = if initial_is_rest && time.is_none() {
        p.policy.convection.blend_continuation
    } else {
        None
    };
    let mut blend = continuation.map_or(1.0, |c| c.initial_blend);
    let stage = p.convection_blend.stage(blend);
    let mut stage_start: Option<f64> = None;
    let mut linear_iterations = 0;
    let mut last = [f64::INFINITY; 5];
    let mut worst = String::from("not evaluated");
    let mut first_worst: Option<f64> = None;
    let mut acceleration_history = None;
    // Convection factors of the last assembled step ([`super::limiter::relaxed_factors`]).
    let mut convection_factors: Option<Vec<V>> = None;
    // A steady solve with limiter freezing fixes the factors once its γ = 1 residual has
    // dropped the policy's orders from the stage's first value.
    let mut freeze_start: Option<f64> = None;
    let mut freeze = None;
    for iteration in 1..=p.policy.maximum_outer_iterations {
        if crate::is_fea_cancelled() {
            return Err(Error::Cancelled);
        }
        // The outlet's inflow pressure follows the flux this step starts from.
        p.outlet_inflow_pressure.bind(p, &q);
        let factors = super::limiter::relaxed_factors(p, &u, convection_factors.as_deref())?;
        let m = momentum::assemble_with_factors(
            p,
            &u,
            &pressure_fluctuation,
            &q,
            momentum::MomentumMode::SolverTrial,
            time,
            Some(&factors),
        )?;
        convection_factors = Some(factors);
        let mut predicted = vec![[0.0; 3]; n];
        let rhs = (0..3)
            .map(|k| m.rhs.iter().map(|v| v[k]).collect::<Vec<_>>())
            .collect::<Vec<_>>();
        let currents = (0..3)
            .map(|k| u.iter().map(|v| v[k]).collect::<Vec<_>>())
            .collect::<Vec<_>>();
        let (solved, count) = linear::solve_many(
            p,
            &m.matrix,
            &rhs.iter().map(Vec::as_slice).collect::<Vec<_>>(),
            &currents.iter().map(Vec::as_slice).collect::<Vec<_>>(),
            linear::LinearSystem::Momentum,
        )?;
        linear_iterations += count;
        for (k, x) in solved.iter().enumerate() {
            for c in 0..n {
                predicted[c][k] = x[c];
            }
        }
        let rau = (0..n)
            .map(|c| p.topology.cells[c].volume_m3 / m.diagonal[c])
            .collect::<Vec<_>>();
        let gp = pressure_gradient(p, &pressure_fluctuation)?;
        let old_force = pressure_force(p, &pressure_fluctuation, &gp)?;
        let pressure_term = (0..n)
            .map(|c| scale(old_force[c], rau[c] / p.topology.cells[c].volume_m3))
            .collect::<Vec<_>>();
        let h = (0..n)
            .map(|c| add(predicted[c], pressure_term[c]))
            .collect::<Vec<_>>();
        let qh = pressure::h_flux(p, &predicted, &pressure_term)?;
        let rf = pressure::coefficients(p, &rau)?;
        let (new_pressure, new_q, count) = pressure::solve(p, &qh, &rf, &pressure_fluctuation)?;
        linear_iterations += count;
        let mut pressure_defect = Vec::new();
        if p.policy.fixed_point_acceleration.is_some() {
            pressure_defect.reserve(n);
        }
        for c in 0..n {
            let delta = p.policy.pressure_relaxation * (new_pressure[c] - pressure_fluctuation[c]);
            pressure_fluctuation[c] += delta;
            if p.policy.fixed_point_acceleration.is_some() {
                pressure_defect.push(delta);
            }
        }
        p.pressure_reference_plan
            .normalize(p, &mut pressure_fluctuation)?;
        let gp = pressure_gradient(p, &pressure_fluctuation)?;
        let force = pressure_force(p, &pressure_fluctuation, &gp)?;
        u = (0..n)
            .map(|c| {
                sub(
                    h[c],
                    scale(force[c], rau[c] / p.topology.cells[c].volume_m3),
                )
            })
            .collect();
        q = new_q;
        let residual = recovery::evaluate_with_time(p, &u, &pressure_fluctuation, &q, time)?;
        let residual = super::acceleration::consider(
            p,
            super::acceleration::Fields {
                velocity: &mut u,
                pressure: &mut pressure_fluctuation,
                flux: &mut q,
            },
            pressure_defect,
            &mut acceleration_history,
            residual,
            time,
        )?;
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
        let (worst_relative, description) = recovery::describe_worst_cell(p, &residual);
        let first = *first_worst.get_or_insert(worst_relative);
        worst = format!("{description}; it was {first:e} at the first evaluated step");
        // Each relaxed SIMPLE step is itself a fixed-point step, so k and ω are swept after
        // every one (a zero flow residual asks for the update).
        let flow_accepted = residual.accepted(p.policy.physical_relative_tolerance);
        let turbulence = p.advance_turbulence(&u, &q, flow_accepted, 0.0)?;
        if iteration <= 10 || iteration % 50 == 0 {
            tracing::info!(
                iteration,
                blend,
                linear_iterations,
                momentum = last[0],
                continuity = last[1],
                flux = last[2],
                global_momentum = last[3],
                maximum_cell_momentum = last[4],
                turbulence_residuals = ?turbulence.as_ref().map(|t| t.residual_relative),
                y_plus = ?turbulence.as_ref().map(|t| t.y_plus_range),
                eddy_ratio = turbulence.as_ref().map_or(0.0, |t| t.maximum_viscosity_ratio),
                "fluid segregated step"
            );
        }
        let stage_converged = flow_accepted && turbulence.is_none_or(|t| t.converged);
        // The largest acceptance residual; NaN never counts as a reduction.
        let largest = last
            .iter()
            .map(|r| if r.is_nan() { f64::INFINITY } else { *r })
            .fold(0.0, f64::max);
        let freeze_orders = p.policy.convection.limiter_freeze_orders;
        if let Some(orders) = freeze_orders
            .filter(|_| time.is_none() && blend == 1.0 && freeze.is_none() && !stage_converged)
        {
            let start = *freeze_start.get_or_insert(largest);
            if largest <= start * 10f64.powi(-i32::from(orders)) {
                let factors = super::limiter::convection(p, &u, &velocity_gradients(p, &u)?)?;
                tracing::info!(
                    iteration,
                    largest_residual = largest,
                    start_residual = start,
                    "fluid convection limiter factors frozen"
                );
                freeze = Some(p.convection_blend.freeze(factors.factors));
                // The fixed-point map changed; its old secant pairs no longer apply.
                acceleration_history = None;
            }
        }
        if let Some(c) = continuation.filter(|_| blend < 1.0) {
            let start = *stage_start.get_or_insert(largest);
            if stage_converged || largest <= start / c.stage_residual_reduction {
                tracing::info!(
                    iteration,
                    blend,
                    largest_residual = largest,
                    stage_start_residual = start,
                    next_blend = c.next(blend),
                    "fluid convection blend stage complete"
                );
                blend = c.next(blend);
                stage.set(blend);
                stage_start = None;
                // The fixed-point map changed with γ; its old secant pairs no longer apply.
                acceleration_history = None;
                // The factors carry γ; the next stage starts from its own limiter values.
                convection_factors = None;
            }
            continue;
        }
        if stage_converged {
            let pressure_pa = pressure_fluctuation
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
            let convection_factors = p.convection_blend.frozen().map(|f| f.to_vec());
            drop(freeze);
            return Ok(CanonicalFluidResult {
                numerical_input_identity,
                authored_authority_identity: p.authored_authority_identity,
                velocity_m_per_s: runmat_types::physical::Quantity::<
                    runmat_types::physical::kind::Velocity,
                    _,
                >::new(u),
                pressure_pa: runmat_types::physical::Quantity::<
                    runmat_types::physical::kind::Pressure,
                    _,
                >::new(pressure_pa),
                pressure_fluctuation_pa: runmat_types::physical::Quantity::<
                    runmat_types::physical::kind::Pressure,
                    _,
                >::new(pressure_fluctuation),
                pressure_reference_pa: runmat_types::physical::Quantity::<
                    runmat_types::physical::kind::Pressure,
                    _,
                >::new(
                    p.pressure_reference_pa.canonical_values().clone()
                ),
                face_volume_flux_m3_per_s: runmat_types::physical::Quantity::<
                    runmat_types::physical::kind::VolumeFlowRate,
                    _,
                >::new(q),
                outer_iterations: iteration,
                linear_iterations,
                residual,
                turbulence: p.turbulence_fields(turbulence),
                convection_factors,
            });
        }
    }
    if blend < 1.0 {
        worst = format!("{worst}; stopped at linear-upwind blend {blend}, before the admitted 1");
    }
    drop(freeze);
    drop(stage);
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
