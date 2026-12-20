//! The pressure step's face flux on a sheared, graded slab whose tetrahedra have strongly
//! non-orthogonal faces, with a single non-orthogonal corrector so that the deferred part of
//! the face gradient is far from converged.
use super::*;

#[test]
fn pressure_step_flux_balances_every_cell_after_one_nonorthogonal_corrector() {
    let mut f = fixture::case_mapped(3, ReferenceCase::Duct, false, |[x, y, z]| {
        [x, y + 0.4 * z, z.powi(4)]
    });
    f.policy.maximum_nonorthogonal_iterations = 1;
    f.policy.linear_relative_tolerance = 1e-12;
    let p = CanonicalFluidProblem::prepare(f.input()).unwrap();
    let cells = &p.topology.cells;
    let u = cells
        .iter()
        .map(|c| {
            let x = c.centroid_m;
            [1.0 + x[1] * x[2], 0.3 * x[2], -0.2 * x[0]]
        })
        .collect::<Vec<_>>();
    let qh = pressure::h_flux(&p, &u, &vec![[0.0; 3]; cells.len()]).unwrap();
    let rf = pressure::coefficients(&p, &vec![1.0; cells.len()]).unwrap();
    // A start with a large gradient, so the solved pressure's gradient differs from it.
    let start = cells
        .iter()
        .map(|c| 10.0 * c.centroid_m[1] * c.centroid_m[2])
        .collect::<Vec<_>>();
    let (pressure, q, _) = pressure::solve(&p, &qh, &rf, &start).unwrap();
    let imbalance = |q: &[f64]| {
        let mut cell = vec![0.0; cells.len()];
        for (i, face) in p.topology.faces.iter().enumerate() {
            cell[face.owner] += q[i];
            if let Some(n) = face.neighbor {
                cell[n] -= q[i];
            }
        }
        let scale = q.iter().map(|v| v.abs()).sum::<f64>();
        cell.iter().fold(0.0f64, |m, v| m.max(v.abs())) / scale
    };
    // The returned flux is the one the solve balanced: each cell closes to the linear residual.
    assert!(
        imbalance(&q) < 1e-10,
        "returned flux imbalance {:e}",
        imbalance(&q)
    );
    // Re-evaluating the deferred part at the solved pressure leaves the corrector's change in
    // the cells, so the fixture does exercise an unconverged non-orthogonal correction.
    let lagged = pressure::corrected_flux(&p, &qh, &rf, &pressure).unwrap();
    assert!(
        imbalance(&lagged) > 1e-4,
        "lagged flux imbalance {:e}",
        imbalance(&lagged)
    );
}
