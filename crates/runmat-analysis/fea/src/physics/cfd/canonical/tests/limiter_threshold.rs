//! Venkatakrishnan's threshold ε_c² = (K h_c / L)³ R² and limiter freezing on a sheared, graded
//! slab of skewed tetrahedra: limiting of a smooth field falls under refinement, the factors
//! do not depend on the scale of the field, and a steady solve that freezes its factors accepts
//! the live limiter's answer to 1e-6.
use super::*;
// The canonical limiter, not the test module of the same name.
use crate::physics::cfd::canonical::limiter;
use runmat_analysis_core::*;

fn skewed(refinement: usize) -> fixture::Fixture {
    fixture::case_mapped(refinement, ReferenceCase::Duct, false, |[x, y, z]| {
        [x, y + 0.4 * z, z.powi(4)]
    })
}

/// Share of cells whose smallest component factor is below 0.99.
fn limited_share(factors: &[[f64; 3]]) -> f64 {
    let limited = factors
        .iter()
        .filter(|f| f.iter().any(|v| *v < 0.99))
        .count();
    limited as f64 / factors.len().max(1) as f64
}

/// Largest share of cells with a factor below 0.99 in a smooth, non-affine velocity field on
/// the refined skewed slab (measured 0.927 at K = 1), and the smallest mean factor there
/// (measured 0.814).
const SMOOTH_LIMITED_SHARE: f64 = 0.95;
const SMOOTH_MEAN_FACTOR: f64 = 0.8;

/// Residual reduction, in orders of ten, after which the frozen solve fixes its factors.
const FREEZE_ORDERS: u8 = 6;

/// Mean factor and limited share of a smooth, non-affine velocity field and of the same field
/// with a jump, on the skewed slab at `refinement`.
fn smooth_and_jump(refinement: usize) -> ((f64, f64), (f64, f64)) {
    let mut f = skewed(refinement);
    f.policy.convection.limiter = ConvectionLimiter::Venkatakrishnan;
    let p = CanonicalFluidProblem::prepare(f.input()).unwrap();
    let field = |scale: f64, jump: bool| {
        p.topology
            .cells
            .iter()
            .map(|c| {
                let [x, y, z] = c.centroid_m;
                let smooth = [
                    1.0 + 0.5 * (3.0 * y).sin() * (2.0 * z).cos(),
                    0.3 * x * z - 0.2 * y * y,
                    0.1 * (2.0 * x).cos(),
                ];
                let step = if jump && x + 0.3 * y > 0.5 { 1.0 } else { 0.0 };
                [
                    scale * (smooth[0] + step),
                    scale * smooth[1],
                    scale * smooth[2],
                ]
            })
            .collect::<Vec<_>>()
    };
    let factors = |u: &[[f64; 3]]| {
        let gu = geometry_ops::velocity_gradients(&p, u).unwrap();
        limiter::convection(&p, u, &gu).unwrap().factors
    };
    let mean = |f: &[[f64; 3]]| f.iter().flatten().sum::<f64>() / (3 * f.len().max(1)) as f64;
    let smooth = factors(&field(1.0, false));
    let jump = factors(&field(1.0, true));
    (
        (mean(&smooth), limited_share(&smooth)),
        (mean(&jump), limited_share(&jump)),
    )
}

/// ε scales with the field's range, so the factors do not depend on the field's units.
#[test]
fn limiter_factors_do_not_depend_on_the_scale_of_the_field() {
    let f = skewed(3);
    let p = CanonicalFluidProblem::prepare(f.input()).unwrap();
    let t = p.topology;
    let at = |scale: f64| {
        let values = t
            .cells
            .iter()
            .map(|c| {
                let [x, y, z] = c.centroid_m;
                scale * (1.0 + 0.5 * (3.0 * y).sin() * (2.0 * z).cos() + 0.3 * x * z)
            })
            .collect::<Vec<_>>();
        // The exact gradient: a reconstructed one would mix in the fixture's unscaled
        // boundary values.
        let rows = t
            .cells
            .iter()
            .map(|c| {
                let [x, y, z] = c.centroid_m;
                [
                    scale * 0.3 * z,
                    scale * 1.5 * (3.0 * y).cos() * (2.0 * z).cos(),
                    scale * (0.3 * x - (3.0 * y).sin() * (2.0 * z).sin()),
                ]
            })
            .collect::<Vec<_>>();
        let range = values.iter().fold(0.0f64, |a, v| a.max(v.abs()));
        let threshold = limiter::Threshold::new(t, range);
        limiter::factors(
            t,
            &values,
            &rows,
            |_, _| None,
            |c| threshold.squared(t, c),
            ConvectionLimiter::Venkatakrishnan,
        )
        .unwrap()
    };
    for (a, b) in at(1.0).iter().zip(at(1e3).iter()) {
        assert!((a - b).abs() <= 1e-9, "{a} {b}");
    }
}

/// Limiting of a smooth field falls as the mesh is refined: ε shrinks like h^(3/2) while a
/// cell's change in a smooth field shrinks like h. Venkatakrishnan's face function still
/// limits a cell whose allowed and extrapolated changes are comparable, so most cells carry
/// some limiting on these coarse slabs.
#[test]
fn smooth_field_limiting_falls_under_refinement() {
    let measured = [3, 5].map(|refinement| (refinement, smooth_and_jump(refinement)));
    for (refinement, ((mean, share), (jump_mean, jump_share))) in measured {
        eprintln!(
            "refinement {refinement}: smooth mean {mean:.4} limited {share:.4}; jump mean {jump_mean:.4} limited {jump_share:.4}"
        );
    }
    let ((coarse_mean, coarse_share), _) = measured[0].1;
    let ((fine_mean, fine_share), _) = measured[1].1;
    assert!(fine_mean > coarse_mean, "{fine_mean} {coarse_mean}");
    assert!(fine_share < coarse_share, "{fine_share} {coarse_share}");
    assert!(
        fine_mean >= SMOOTH_MEAN_FACTOR,
        "smooth mean factor {fine_mean}"
    );
    assert!(
        fine_share <= SMOOTH_LIMITED_SHARE,
        "smooth field limited in {fine_share} of the cells"
    );
}

/// Freezing the factors once the residual has dropped [`FREEZE_ORDERS`] orders changes
/// the answer only within the stated tolerance: under both limiters the frozen solve and the live solve
/// accept, recover, and agree to the acceptance tolerance's order.
#[test]
fn frozen_limiter_answer_equals_the_live_limiter_answer() {
    for limiter_law in [
        ConvectionLimiter::Venkatakrishnan,
        ConvectionLimiter::SmoothRange,
    ] {
        let solve = |freezing: bool| {
            let mut f = skewed(3);
            f.policy.pressure_velocity_coupling = PressureVelocityCoupling::Segregated;
            f.policy.maximum_outer_iterations = 4000;
            f.policy.convection = ConvectionScheme {
                limiter: limiter_law,
                blend_continuation: None,
                limiter_freeze_orders: freezing.then_some(FREEZE_ORDERS),
            };
            let mu = f.material.dynamic_viscosity.canonical_value();
            f.material.dynamic_viscosity = DynamicViscosity::new(mu * 1e-2);
            let p = CanonicalFluidProblem::prepare(f.input()).unwrap();
            let r = p
                .solve()
                .unwrap_or_else(|e| panic!("{limiter_law:?} freezing {freezing}: {e}"));
            let tolerance = f.policy.physical_relative_tolerance;
            assert!(r.residual.accepted(tolerance));
            assert!(p.recover(&r).unwrap().accepted(tolerance));
            assert!(p.convection_blend.frozen().is_none());
            assert_eq!(r.convection_factors.is_some(), freezing);
            eprintln!(
                "{limiter_law:?} freezing {freezing}: {} outer iterations",
                r.outer_iterations
            );
            r
        };
        let live = solve(false);
        let frozen = solve(true);
        let u = live.velocity_m_per_s.canonical_values();
        let scale = u.iter().flatten().fold(0.0f64, |a, v| a.max(v.abs()));
        let difference = u
            .iter()
            .flatten()
            .zip(frozen.velocity_m_per_s.canonical_values().iter().flatten())
            .fold(0.0f64, |a, (x, y)| a.max((x - y).abs()));
        eprintln!(
            "{limiter_law:?}: frozen moved the answer by {:e}",
            difference / scale
        );
        assert!(
            difference <= 1e-6 * scale,
            "{limiter_law:?}: freezing moved the answer by {difference:e} of {scale:e}"
        );
        // A retained factor field far from the limiter's own is rejected.
        let mut forged = frozen.clone();
        if let Some(factors) = forged.convection_factors.as_mut() {
            factors.iter_mut().for_each(|f| *f = [0.0; 3]);
        }
        let mut f = skewed(3);
        f.policy.pressure_velocity_coupling = PressureVelocityCoupling::Segregated;
        f.policy.maximum_outer_iterations = 4000;
        f.policy.convection.limiter = limiter_law;
        f.policy.convection.limiter_freeze_orders = Some(FREEZE_ORDERS);
        let mu = f.material.dynamic_viscosity.canonical_value();
        f.material.dynamic_viscosity = DynamicViscosity::new(mu * 1e-2);
        let p = CanonicalFluidProblem::prepare(f.input()).unwrap();
        assert!(p.recover(&forged).is_err());
    }
}
