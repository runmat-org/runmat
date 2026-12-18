//! The convection limiter on a sheared, graded slab of skewed tetrahedra: the limited
//! linear-upwind trace stays within the values around each cell, and a smooth field keeps
//! its second-order reconstruction.
use super::*;
// The canonical limiter, not this test module of the same name.
use crate::physics::cfd::canonical::limiter;

fn skewed() -> fixture::Fixture {
    fixture::case_mapped(3, ReferenceCase::Duct, false, |[x, y, z]| {
        [x, y + 0.4 * z, z.powi(4)]
    })
}

#[test]
fn limiter_factor_keeps_the_extrapolation_within_the_allowed_change() {
    assert_eq!(limiter::face_factor(0.0, 0.0, 0.0), 1.0);
    for step in 1..200 {
        let extrapolated = 0.01 * step as f64;
        for allowed in [0.0, 0.1, 0.5, 1.0, 1.5, 4.0] {
            for sign in [1.0, -1.0] {
                let phi = limiter::face_factor(sign * extrapolated, sign * allowed, 0.0);
                assert!((0.0..=1.0).contains(&phi));
                assert!(
                    phi * extrapolated <= allowed + 1e-15,
                    "{phi} {extrapolated} {allowed}"
                );
            }
        }
    }
    // Inside 1.5 times the extrapolated change the trace is left exactly unlimited.
    assert_eq!(limiter::face_factor(1.0, 1.5, 0.0), 1.0);
    assert_eq!(limiter::face_factor(-1.0, -100.0, 0.0), 1.0);
    // The factor is continuous where it reaches 1.
    assert!((limiter::face_factor(1.0, 1.5 - 1e-9, 0.0) - 1.0).abs() < 1e-9);
    // A threshold well above the changes leaves the trace unlimited.
    assert!(limiter::face_factor(1.0, 0.1, 1e4) > 0.99);
}

/// A velocity jump across a skewed plane: the unlimited trace overshoots the cell range on
/// some faces, and the limited trace (zero threshold) stays within it up to the few percent
/// the consistency weight leaves.
#[test]
fn limited_trace_of_a_jump_stays_within_the_cell_neighborhood() {
    let f = skewed();
    let p = CanonicalFluidProblem::prepare(f.input()).unwrap();
    let t = p.topology;
    let u = t
        .cells
        .iter()
        .map(|c| {
            let x = c.centroid_m;
            [if x[0] + 0.3 * x[1] > 0.5 { 1.0 } else { 0.0 }, 0.0, 0.0]
        })
        .collect::<Vec<_>>();
    let gu = geometry_ops::velocity_gradients(&p, &u).unwrap();
    let values = u.iter().map(|v| v[0]).collect::<Vec<_>>();
    let rows = gu.iter().map(|g| g[0]).collect::<Vec<_>>();
    let phi = limiter::factors(
        t,
        &values,
        &rows,
        |_, _| None,
        |_| 0.0,
        ConvectionLimiter::SmoothRange,
    )
    .unwrap();
    let (mut overshoot, mut limited_overshoot) = (0.0f64, 0.0f64);
    for (c, cell) in t.cells.iter().enumerate() {
        let neighbors = cell.faces.iter().filter_map(|inc| {
            let f = &t.faces[inc.face_index];
            f.neighbor.map(|n| if n == c { f.owner } else { n })
        });
        let (lo, hi) = neighbors.fold((values[c], values[c]), |(lo, hi), n| {
            (lo.min(values[n]), hi.max(values[n]))
        });
        let outside = |v: f64| (v - hi).max(lo - v).max(0.0);
        for inc in cell
            .faces
            .iter()
            .filter(|inc| t.faces[inc.face_index].neighbor.is_some())
        {
            let d = sub(t.faces[inc.face_index].centroid_m, cell.centroid_m);
            let change = geometry_ops::dot(rows[c], d);
            overshoot = overshoot.max(outside(values[c] + change));
            limited_overshoot = limited_overshoot.max(outside(values[c] + phi[c] * change));
        }
    }
    eprintln!("jump overshoot: unlimited {overshoot:.4}, limited {limited_overshoot:.4}");
    // The consistency weight leaves a small part of the overshoot where the jump's
    // reconstruction defect is small next to its extrapolation.
    assert!(
        limited_overshoot < 0.1 && limited_overshoot < 0.5 * overshoot,
        "limited overshoot {limited_overshoot}"
    );
    let overshoots = usize::from(overshoot > 0.1);
    assert!(overshoots > 0, "the jump must exercise the limiter");
}

/// A smooth field approaches the unlimited second-order trace as the mesh is refined: the
/// limiter acts on overshoots, and its threshold (K h / L)³ R² limits smooth variation less
/// as the cells become small next to the domain.
#[test]
fn smooth_field_keeps_the_second_order_trace() {
    for (law, bound) in [
        (ConvectionLimiter::SmoothRange, SMOOTH_MEAN_FINE),
        (
            ConvectionLimiter::Venkatakrishnan,
            VENKATAKRISHNAN_MEAN_FINE,
        ),
    ] {
        smooth_field_limiting_falls_with_refinement(law, bound);
    }
}

fn smooth_field_limiting_falls_with_refinement(law: ConvectionLimiter, bound: f64) {
    let means = [3, 5].map(|refinement| {
        let mut f = fixture::case_mapped(refinement, ReferenceCase::Duct, false, |[x, y, z]| {
            [x, y + 0.4 * z, z.powi(4)]
        });
        f.policy.convection.limiter = law;
        let p = CanonicalFluidProblem::prepare(f.input()).unwrap();
        let u = p
            .topology
            .cells
            .iter()
            .map(|c| {
                let [x, y, z] = c.centroid_m;
                [
                    1.0 + 0.5 * x + 0.2 * y * z,
                    0.3 * z - 0.1 * x * x,
                    -0.2 * x + 0.1 * y,
                ]
            })
            .collect::<Vec<_>>();
        let gu = geometry_ops::velocity_gradients(&p, &u).unwrap();
        let limited = limiter::convection(&p, &u, &gu).unwrap();
        let all = limited
            .factors
            .iter()
            .flatten()
            .copied()
            .collect::<Vec<_>>();
        let mean = all.iter().sum::<f64>() / all.len() as f64;
        let least = all.iter().copied().fold(1.0f64, f64::min);
        eprintln!(
            "{law:?} smooth field factors, refinement {refinement}: mean {mean:.4}, least {least:.4}"
        );
        mean
    });
    assert!(
        means[1] > means[0],
        "{law:?}: refinement did not reduce limiting: {means:?}"
    );
    assert!(means[1] > bound, "{law:?}: mean factor {means:?}");
}

/// Smallest mean factor of the smooth field on the refined slab under the smooth-range
/// limiter (measured 0.863 at K = 1).
const SMOOTH_MEAN_FINE: f64 = 0.85;

/// The same under Venkatakrishnan's limiter, which limits more (measured 0.837 at K = 1).
const VENKATAKRISHNAN_MEAN_FINE: f64 = 0.82;

/// An affine field keeps its exact trace: with boundary faces carrying the field's own face
/// values, every factor is exactly 1, so the limiter leaves the scheme's affine exactness and
/// the frozen-factor Jacobian unchanged.
#[test]
fn affine_field_is_left_unlimited() {
    let f = skewed();
    let p = CanonicalFluidProblem::prepare(f.input()).unwrap();
    let t = p.topology;
    let field = |[x, y, z]: [f64; 3]| 1.0 + 0.5 * x - 0.3 * y + 0.2 * z;
    let values = t
        .cells
        .iter()
        .map(|c| field(c.centroid_m))
        .collect::<Vec<_>>();
    let rows = vec![[0.5, -0.3, 0.2]; values.len()];
    let phi = limiter::factors(
        t,
        &values,
        &rows,
        |face, _| Some(field(t.faces[face].centroid_m)),
        |_| 0.0,
        ConvectionLimiter::SmoothRange,
    )
    .unwrap();
    assert!(phi.iter().all(|v| *v == 1.0), "an affine field was limited");
    // The range test alone limits it on these cells: the consistency weight is what keeps it.
    let unweighted = t.cells.iter().enumerate().filter(|(c, cell)| {
        cell.faces.iter().any(|inc| {
            let f = &t.faces[inc.face_index];
            let change = geometry_ops::dot(rows[*c], sub(f.centroid_m, cell.centroid_m));
            let others = cell.faces.iter().map(|i| {
                let g = &t.faces[i.face_index];
                match g.neighbor {
                    Some(n) => values[if n == *c { g.owner } else { n }],
                    None => field(g.centroid_m),
                }
            });
            let (lo, hi) = others.fold((values[*c], values[*c]), |(lo, hi), v| {
                (lo.min(v), hi.max(v))
            });
            let allowed = if change > 0.0 {
                hi - values[*c]
            } else {
                lo - values[*c]
            };
            limiter::face_factor(change, allowed, 0.0) < 1.0
        })
    });
    assert!(
        unweighted.count() > 0,
        "the fixture must exercise the range test"
    );
}

/// Venkatakrishnan's face function stays within the allowed change and is smooth; under its
/// affine guard an affine field is unlimited to rounding.
#[test]
fn venkatakrishnan_limits_within_range_and_leaves_an_affine_field() {
    for step in 1..200 {
        let extrapolated = 0.01 * step as f64;
        for allowed in [0.0, 0.1, 0.5, 1.0, 1.5, 4.0] {
            for sign in [1.0, -1.0] {
                let phi =
                    limiter::venkatakrishnan_face_factor(sign * extrapolated, sign * allowed, 0.0);
                assert!((0.0..=1.0).contains(&phi));
                assert!(
                    phi * extrapolated <= allowed + 1e-15,
                    "{phi} {extrapolated} {allowed}"
                );
            }
        }
    }
    let f = skewed();
    let p = CanonicalFluidProblem::prepare(f.input()).unwrap();
    let t = p.topology;
    let field = |[x, y, z]: [f64; 3]| 1.0 + 0.5 * x - 0.3 * y + 0.2 * z;
    let values = t
        .cells
        .iter()
        .map(|c| field(c.centroid_m))
        .collect::<Vec<_>>();
    let rows = vec![[0.5, -0.3, 0.2]; values.len()];
    let phi = limiter::factors(
        t,
        &values,
        &rows,
        |face, _| Some(field(t.faces[face].centroid_m)),
        |_| 0.0,
        ConvectionLimiter::Venkatakrishnan,
    )
    .unwrap();
    let least = phi.iter().copied().fold(1.0f64, f64::min);
    assert!(1.0 - least < 1e-12, "an affine field was limited: {least}");
}

/// The linear-upwind blend γ scales every convection factor, so the momentum operator, its
/// Jacobian, the coupled face velocities and the recovered face forces share one trace; a
/// continuation stage restores the admitted γ = 1 when it ends.
#[test]
fn linear_upwind_blend_scales_the_convection_factors() {
    let mut f = skewed();
    let p = CanonicalFluidProblem::prepare(f.input()).unwrap();
    let u = p
        .topology
        .cells
        .iter()
        .map(|c| {
            let [x, y, z] = c.centroid_m;
            [1.0 + 0.5 * x * y, 0.3 * z * z - 0.1 * x, (4.0 * y).sin()]
        })
        .collect::<Vec<_>>();
    let gu = geometry_ops::velocity_gradients(&p, &u).unwrap();
    let full = limiter::convection(&p, &u, &gu).unwrap();
    let half = {
        let _stage = p.convection_blend.stage(0.5);
        limiter::convection(&p, &u, &gu).unwrap()
    };
    for (a, b) in full
        .factors
        .iter()
        .flatten()
        .zip(half.factors.iter().flatten())
    {
        assert_eq!(0.5 * a, *b);
    }
    assert_eq!(p.convection_blend.get(), 1.0);
    let continuation = BlendContinuation::default();
    for invalid in [
        BlendContinuation {
            initial_blend: 1.0,
            ..continuation
        },
        BlendContinuation {
            blend_increment: 0.0,
            ..continuation
        },
        BlendContinuation {
            stage_residual_reduction: 1.0,
            ..continuation
        },
    ] {
        f.policy.convection.blend_continuation = Some(invalid);
        assert!(CanonicalFluidProblem::prepare(f.input()).is_err());
    }
}

/// A segregated solve on the skewed slab meets every acceptance residual of the γ = 1
/// equations with and without a blend continuation, under each limiter. The continuation
/// changes only the path: its answer matches the direct solve's and recovers as accepted.
#[test]
fn blend_continuation_reaches_the_admitted_equations() {
    for limiter in [
        ConvectionLimiter::SmoothRange,
        ConvectionLimiter::Venkatakrishnan,
    ] {
        let solve = |continuation: Option<BlendContinuation>| {
            let mut f = skewed();
            f.policy.pressure_velocity_coupling = PressureVelocityCoupling::Segregated;
            f.policy.maximum_outer_iterations = 4000;
            f.policy.convection = ConvectionScheme {
                limiter,
                blend_continuation: continuation,
                limiter_freeze_orders: None,
            };
            let p = CanonicalFluidProblem::prepare(f.input()).unwrap();
            let r = p
                .solve()
                .unwrap_or_else(|e| panic!("{limiter:?} {continuation:?}: {e}"));
            assert_eq!(p.convection_blend.get(), 1.0);
            let tolerance = f.policy.physical_relative_tolerance;
            assert!(r.residual.accepted(tolerance));
            assert!(p.recover(&r).unwrap().accepted(tolerance));
            eprintln!(
                "{limiter:?} {continuation:?}: {} outer iterations",
                r.outer_iterations
            );
            r.velocity_m_per_s.canonical_values().clone()
        };
        let direct = solve(None);
        let continued = solve(Some(BlendContinuation::default()));
        let scale = direct.iter().flatten().fold(0.0f64, |a, v| a.max(v.abs()));
        let difference = direct
            .iter()
            .flatten()
            .zip(continued.iter().flatten())
            .fold(0.0f64, |a, (x, y)| a.max((x - y).abs()));
        assert!(
            difference <= 1e-6 * scale,
            "{limiter:?}: continuation moved the answer by {difference:e} of {scale:e}"
        );
    }
}
