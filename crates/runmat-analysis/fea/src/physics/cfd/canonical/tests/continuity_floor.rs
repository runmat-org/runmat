//! The cell continuity measure on a flow with a stagnant region: a fixture box split along an
//! interior grid plane, with uniform through-flow below the plane and a flow 10¹² times weaker
//! above it. Both parts are divergence-free cell by cell (each cell's flat faces close), and the
//! faces on the plane carry no flux, so the field is a converged flow whose upper part is
//! stagnant at round-off scale.
use super::*;

const TOLERANCE: f64 = 1e-8;

/// Face fluxes of the split flow and the indices of the cells above the plane.
fn split_flow(p: &CanonicalFluidProblem<'_>) -> (Vec<f64>, Vec<bool>) {
    let faces = &p.topology.faces;
    // Interior grid planes normal to y: interior faces whose area vector is along y.
    let mut planes = faces
        .iter()
        .filter(|f| f.neighbor.is_some())
        .filter(|f| {
            let s = f.owner_area_vector_m2;
            s[1].abs() > (1.0 - 1e-12) * norm(s)
        })
        .map(|f| f.centroid_m[1])
        .collect::<Vec<_>>();
    planes.sort_by(f64::total_cmp);
    let plane = planes[planes.len() / 2];
    let above = p
        .topology
        .cells
        .iter()
        .map(|c| c.centroid_m[1] > plane)
        .collect::<Vec<_>>();
    let speed = |cell: usize| if above[cell] { 1e-12 } else { 1.0 };
    let q = faces
        .iter()
        .map(|f| {
            let mut value = speed(f.owner) * f.owner_area_vector_m2[0];
            if let Some(n) = f.neighbor {
                // A face between the two parts lies on the plane: no x-flux from either side.
                assert!(above[n] == above[f.owner] || f.owner_area_vector_m2[0].abs() < 1e-15);
                value = 0.5 * (value + speed(n) * f.owner_area_vector_m2[0]);
            }
            value
        })
        .collect::<Vec<_>>();
    (q, above)
}

fn worst(p: &CanonicalFluidProblem<'_>, q: &[f64]) -> f64 {
    continuity::incidence(p, q)
        .unwrap()
        .relative
        .into_iter()
        .fold(0.0, f64::max)
}

#[test]
fn stagnant_region_at_round_off_is_accepted_and_imbalance_is_rejected() {
    let f = case(2, ReferenceCase::Couette, false);
    let p = CanonicalFluidProblem::prepare(f.input()).unwrap();
    let (q, above) = split_flow(&p);
    assert!(above.iter().any(|a| *a) && above.iter().any(|a| !*a));
    // Round-off of the domain's flux on every face, as a converged solve leaves it.
    let unit = p
        .topology
        .faces
        .iter()
        .map(|f| norm(f.owner_area_vector_m2))
        .fold(0.0, f64::max);
    let noisy = q
        .iter()
        .enumerate()
        .map(|(i, v)| v + if i % 2 == 0 { 1e-16 } else { -1e-16 } * unit)
        .collect::<Vec<_>>();
    // The plain ratio |net| / Σ|q| fails the stagnant cells by orders of magnitude.
    let plain = {
        let c = continuity::incidence(&p, &noisy).unwrap();
        let mut scale = vec![0.0; c.cell.len()];
        for (i, face) in p.topology.faces.iter().enumerate() {
            scale[face.owner] += noisy[i].abs();
            if let Some(n) = face.neighbor {
                scale[n] += noisy[i].abs();
            }
        }
        c.cell
            .iter()
            .zip(&scale)
            .map(|(r, s)| r.abs() / s)
            .fold(0.0, f64::max)
    };
    assert!(plain > 1e-6, "plain ratio {plain:e}");
    // The floored measure accepts the converged flow.
    let converged = worst(&p, &noisy);
    assert!(
        converged < TOLERANCE,
        "converged flow measured {converged:e}"
    );

    // An active cell's imbalance stays exactly as strict: 1e-7 of its own flux is rejected.
    let (face, owner) = p
        .topology
        .faces
        .iter()
        .enumerate()
        .find(|(i, f)| f.neighbor.is_some() && !above[f.owner] && q[*i].abs() > 0.0)
        .map(|(i, f)| (i, f.owner))
        .unwrap();
    let own: f64 = p
        .topology
        .faces
        .iter()
        .enumerate()
        .filter(|(_, f)| f.owner == owner || f.neighbor == Some(owner))
        .map(|(i, _)| q[i].abs())
        .sum();
    let mut active = noisy.clone();
    active[face] += 1e-7 * own;
    let measured = worst(&p, &active);
    // The owner reads 1e-7 against its own flux; the neighbour, with its own flux, at most a
    // few times that.
    assert!(
        (0.99e-7..1e-6).contains(&measured),
        "active imbalance measured {measured:e}"
    );

    // An unconverged stagnant region is rejected: an imbalance 1e-6 of the stagnant cell's
    // volume share of the inflow.
    let inflow: f64 = p
        .topology
        .faces
        .iter()
        .enumerate()
        .filter(|(_, f)| f.neighbor.is_none())
        .map(|(i, _)| (-q[i]).max(0.0))
        .sum();
    let volume: f64 = p.topology.cells.iter().map(|c| c.volume_m3).sum();
    let (face, cell) = p
        .topology
        .faces
        .iter()
        .enumerate()
        .find(|(_, f)| f.neighbor.is_some_and(|n| above[n]) && above[f.owner])
        .map(|(i, f)| (i, f.owner))
        .unwrap();
    let mut stagnant = noisy;
    stagnant[face] += 1e-6 * inflow * p.topology.cells[cell].volume_m3 / volume;
    let measured = worst(&p, &stagnant);
    assert!(
        measured > TOLERANCE,
        "stagnant imbalance measured {measured:e}"
    );
}
