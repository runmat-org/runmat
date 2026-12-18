//! The segregated predictor takes the M-matrix part of the linear-upwind correction implicitly
//! ([`crate::physics::cfd::canonical::convection_split`]). On a sheared, graded slab of
//! skewed tetrahedra at a cell Péclet number where the fully deferred correction stalls, the
//! split iteration meets every acceptance residual, and where both converge they reach the same
//! discrete solution.
use super::*;
use crate::physics::cfd::canonical::convection_split::DeferredOnly;
use runmat_analysis_core::*;

fn solve(viscosity: f64, deferred: bool) -> Result<CanonicalFluidResult, CanonicalFluidError> {
    let mut f = fixture::case_mapped(3, ReferenceCase::Duct, false, |[x, y, z]| {
        [x, y + 0.4 * z, z.powi(4)]
    });
    f.material.dynamic_viscosity = DynamicViscosity::new(viscosity);
    f.policy.pressure_velocity_coupling = PressureVelocityCoupling::Segregated;
    f.policy.maximum_outer_iterations = 2000;
    f.policy.momentum_relaxation = 0.8;
    f.policy.pressure_relaxation = 0.2;
    f.policy.convection = ConvectionScheme {
        limiter: ConvectionLimiter::Venkatakrishnan,
        blend_continuation: None,
        limiter_freeze_orders: None,
    };
    let p = CanonicalFluidProblem::prepare(f.input()).unwrap();
    let _deferred = deferred.then(DeferredOnly::engage);
    let r = p.solve()?;
    let tolerance = f.policy.physical_relative_tolerance;
    assert!(r.residual.accepted(tolerance));
    assert!(p.recover(&r).unwrap().accepted(tolerance));
    Ok(r)
}

#[test]
fn implicit_correction_converges_where_the_deferred_one_stalls() {
    // Measured: the split accepts in 134 outer steps; the deferred form ends its 2000 steps
    // with a momentum residual of 0.64.
    let split = solve(7e-4, false).expect("the split iteration accepts");
    eprintln!("split: {} outer iterations", split.outer_iterations);
    match solve(7e-4, true) {
        Err(CanonicalFluidError::IterationExhausted {
            momentum_relative, ..
        }) => eprintln!("deferred: stalled at momentum {momentum_relative:e}"),
        Err(other) => eprintln!("deferred: {other}"),
        Ok(r) => panic!(
            "the deferred correction was expected to stall, but it accepted in {} steps",
            r.outer_iterations
        ),
    }
}

#[test]
fn implicit_correction_keeps_the_discrete_solution() {
    let split = solve(3e-3, false).unwrap();
    let deferred = solve(3e-3, true).unwrap();
    let u = split.velocity_m_per_s.canonical_values();
    let scale = u.iter().flatten().fold(0.0f64, |a, v| a.max(v.abs()));
    let difference = u
        .iter()
        .flatten()
        .zip(
            deferred
                .velocity_m_per_s
                .canonical_values()
                .iter()
                .flatten(),
        )
        .fold(0.0f64, |a, (x, y)| a.max((x - y).abs()));
    eprintln!(
        "split {} and deferred {} outer iterations; velocities differ by {:e}",
        split.outer_iterations,
        deferred.outer_iterations,
        difference / scale
    );
    assert!(difference <= 1e-6 * scale, "{difference:e} of {scale:e}");
}
