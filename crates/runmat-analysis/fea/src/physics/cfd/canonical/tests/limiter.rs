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
    let phi = limiter::factors(t, &values, &rows, |_, _| None, |_| 0.0).unwrap();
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

/// A smooth field keeps factors near one under the default threshold: the limiter acts
/// on overshoots, not on smooth variation.
#[test]
fn smooth_field_keeps_the_second_order_trace() {
    let f = skewed();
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
    eprintln!("smooth field factors: mean {mean:.4}, least {least:.4}");
    assert!(mean > 0.95, "mean factor {mean}");
}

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
