//! Parallel-plate TEM line: PEC plates at y = 0 and y = b, magnetic walls (natural
//! condition) at x = 0 and x = a, a sheet port across z = 0. The TEM wave impedance of
//! the line is Z = η0 b / a, so
//! - a matched termination (absorbing boundary or PML) gives Zin = Z and S11 = 0;
//! - a short at distance ℓ gives Zin = i Z tan(k ℓ).
use super::super::grid::{faces_on_plane, graded_axis, StructuredGrid};
use super::super::*;

pub(super) const A: f64 = 0.1;
pub(super) const B: f64 = 0.1;

#[derive(Clone, Copy)]
pub(super) enum End {
    Absorbing,
    Short,
    /// PML of this many cells, backed by PEC.
    Pml(usize),
}

pub(super) fn line(
    order: usize,
    cells_per_wavelength: f64,
    length: f64,
    end: End,
) -> FullWaveProblem {
    let wavelength = 1.0;
    let h = wavelength / cells_per_wavelength;
    let (pml_t, cells) = match end {
        End::Pml(cells) => (cells as f64 * h, cells),
        _ => (0.0, 0),
    };
    let z = graded_axis(&[(0.0, h), (length + pml_t, h)]);
    let grid = StructuredGrid::new(
        graded_axis(&[(0.0, A / 2.0), (A, A / 2.0)]),
        graded_axis(&[(0.0, B / 2.0), (B, B / 2.0)]),
        z,
    );
    let mesh = grid.mesh(|_| 0);
    let lo = [-1.0; 3];
    let hi = [2.0, 2.0, 10.0];
    let mut surfaces = vec![WaveSurface {
        triangles: [
            faces_on_plane(&mesh, 1, 0.0, lo, hi),
            faces_on_plane(&mesh, 1, B, lo, hi),
        ]
        .concat(),
        boundary: WaveBoundary::Pec,
    }];
    let far = faces_on_plane(&mesh, 2, length + pml_t, lo, hi);
    match end {
        End::Absorbing => surfaces.push(WaveSurface {
            triangles: far,
            boundary: WaveBoundary::Absorbing,
        }),
        End::Short | End::Pml(_) => surfaces.push(WaveSurface {
            triangles: far,
            boundary: WaveBoundary::Pec,
        }),
    }
    let pml = (cells > 0).then_some(CartesianPml {
        inner_min_m: [-1.0, -1.0, -1.0],
        inner_max_m: [1.0, 1.0, length],
        thickness_m: [1.0, 1.0, pml_t],
        grading_order: 2.0,
        target_reflection: 1e-6,
    });
    FullWaveProblem {
        ports: vec![LumpedPort {
            id: "P1".into(),
            support: PortSupport::Surface(faces_on_plane(&mesh, 2, 0.0, lo, hi)),
            direction: [0.0, 1.0, 0.0],
            length_m: B,
            reference_impedance_ohm: ETA0_OHM * B / A,
            symmetry_impedance_factor: 1.0,
        }],
        mesh,
        materials: vec![WaveMaterial::VACUUM],
        element_order: order,
        pml,
        surfaces,
        wave_ports: vec![],
        pec_edges: vec![],
        pec_tets: vec![],
        flux_region: vec![],
    }
}

pub(super) fn frequency() -> f64 {
    SPEED_OF_LIGHT_M_PER_S // wavelength 1 m
}

fn zin(problem: &FullWaveProblem) -> (c64, FullWaveSolution) {
    let solution = solve(problem, frequency()).expect("solve");
    (solution.input_impedance_ohm[0], solution)
}

#[test]
fn matched_absorbing_end_gives_the_tem_impedance() {
    let z = ETA0_OHM * B / A;
    for (order, density) in [(1, 20.0), (2, 10.0)] {
        let (zin, solution) = zin(&line(order, density, 1.0, End::Absorbing));
        let error = (zin - z).norm() / z;
        let power = &solution.excitations[0].power;
        eprintln!(
            "TEM ABC order {order} λ/{density}: Zin = {zin:.4}, |S11| = {:.2e}, balance {:.2e}, identity {:.2e}",
            solution.s[0][0].norm(),
            power.relative_balance_error,
            power.relative_discrete_identity_error
        );
        assert!(error < 0.01, "order {order}: Zin {zin} vs {z}");
        assert!(power.relative_discrete_identity_error < 1e-8);
        assert!(power.relative_balance_error < 1e-3);
        assert!((power.absorbing_boundary_w / power.accepted_w - 1.0).abs() < 1e-3);
    }
}

#[test]
fn shorted_line_converges_to_i_z_tan_kl_and_order_two_converges_faster() {
    let z = ETA0_OHM * B / A;
    let length = 0.125; // k ℓ = π/4, Zin = i Z
    let exact = c64::new(0.0, z * (2.0 * std::f64::consts::PI * length).tan());
    let error =
        |order, density| (zin(&line(order, density, length, End::Short)).0 - exact).norm() / z;
    let (e1_coarse, e1_fine) = (error(1, 16.0), error(1, 32.0));
    let (e2_coarse, e2_fine) = (error(2, 16.0), error(2, 32.0));
    eprintln!(
        "short: order 1 {e1_coarse:.2e} -> {e1_fine:.2e}; order 2 {e2_coarse:.2e} -> {e2_fine:.2e}"
    );
    // The port voltage averages the Whitney field over the port face, which is first-order
    // accurate; the order-2 field converges at least at second order.
    assert!(
        e1_coarse / e1_fine > 1.5,
        "order 1 should converge at first order or better"
    );
    assert!(
        e2_coarse / e2_fine > 4.0,
        "order 2 should converge at second order or better"
    );
    assert!(
        e2_coarse < e1_fine,
        "order 2 on the coarse grid beats order 1 on the fine grid"
    );
    assert!(e2_fine < 1e-3);
}

#[test]
fn pml_terminated_line_is_matched_and_improves_with_thickness() {
    let mut previous = f64::INFINITY;
    for cells in [4, 8, 12] {
        let (_, solution) = zin(&line(2, 16.0, 0.5, End::Pml(cells)));
        let reflection = solution.s[0][0].norm();
        let power = &solution.excitations[0].power;
        eprintln!(
            "PML {cells} cells: |S11| = {reflection:.2e}, PML share {:.4}, identity {:.2e}",
            power.pml_absorbed_w / power.accepted_w,
            power.relative_discrete_identity_error
        );
        // Below about 1e-5 the reflection is the discretization floor of the line itself.
        assert!(
            reflection < (previous * 1.05).max(1e-5),
            "{reflection} after {previous}"
        );
        previous = reflection;
        assert!(power.relative_discrete_identity_error < 1e-8);
        assert!(power.relative_balance_error < 1e-2);
    }
    assert!(previous < 1e-4, "12-cell PML reflection {previous}");
}

#[test]
fn sweep_split_over_two_ranks_matches_one_rank() {
    let problem = line(2, 12.0, 0.6, End::Pml(6));
    let frequencies = [0.8, 0.9, 1.0, 1.1, 1.2].map(|f| f * frequency());
    let run = |ranks: usize| {
        let handles: Vec<_> = runmat_analysis_distributed::ThreadCommunicator::group(ranks)
            .into_iter()
            .map(|mut comm| {
                let problem = problem.clone();
                std::thread::spawn(move || sweep_on_communicator(&problem, &frequencies, &mut comm))
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().unwrap().unwrap())
            .collect::<Vec<_>>()
    };
    let single = run(1).remove(0);
    let split = run(2);
    let local = sweep(&problem, &frequencies).unwrap();
    for rank in &split {
        assert_eq!(rank.len(), frequencies.len());
        for ((a, b), c) in rank.iter().zip(&single).zip(&local) {
            assert_eq!(a.frequency_hz, b.frequency_hz);
            assert_eq!(a.diagnostics.ranks, 2);
            for (x, y) in [(a.s[0][0], b.s[0][0]), (a.s[0][0], c.s[0][0])] {
                assert!((x - y).norm() <= 1e-12 * y.norm().max(1e-30), "{x} vs {y}");
            }
        }
    }
}
