//! Wave ports against closed forms: guided modes, matched sections and mixed port types.
use super::super::grid::{faces_on_plane, graded_axis, StructuredGrid};
use super::super::*;
use std::f64::consts::PI;

const LO: [f64; 3] = [-1.0; 3];
const HI: [f64; 3] = [1.0; 3];

fn uniform(length: f64, cells: usize) -> Vec<f64> {
    // The last node is exactly `length`: walls are found by coordinate.
    (0..cells)
        .map(|i| length * i as f64 / cells as f64)
        .chain([length])
        .collect()
}

/// Straight section of a guide along z: PEC side walls and a wave port at each end.
fn guide(
    axes: [Vec<f64>; 3],
    order: usize,
    materials: Vec<WaveMaterial>,
    material: impl Fn([f64; 3]) -> usize,
    side_walls: &[(usize, f64)],
) -> FullWaveProblem {
    let length = *axes[2].last().unwrap();
    let [x, y, z] = axes;
    let mesh = StructuredGrid::new(x, y, z).mesh(material);
    let pec = side_walls
        .iter()
        .flat_map(|&(axis, value)| {
            let faces = faces_on_plane(&mesh, axis, value, LO, HI);
            assert!(!faces.is_empty(), "no wall at {value} on axis {axis}");
            faces
        })
        .collect();
    let port = |id: &str, z: f64| WavePort::dominant(id, faces_on_plane(&mesh, 2, z, LO, HI));
    FullWaveProblem {
        wave_ports: vec![port("in", 0.0), port("out", length)],
        ports: vec![],
        materials,
        element_order: order,
        pml: None,
        surfaces: vec![WaveSurface {
            triangles: pec,
            boundary: WaveBoundary::Pec,
        }],
        pec_edges: vec![],
        pec_tets: vec![],
        flux_region: vec![],
        mesh,
    }
}

/// WR-90 inner dimensions, m.
const WR90: [f64; 2] = [22.86e-3, 10.16e-3];

fn wr90(order: usize, cells: usize, length: f64) -> FullWaveProblem {
    let [a, b] = WR90;
    guide(
        [
            uniform(a, 2 * cells),
            uniform(b, cells),
            uniform(length, (length / (a / (2 * cells) as f64)).round() as usize),
        ],
        order,
        vec![WaveMaterial::VACUUM],
        |_| 0,
        &[(0, 0.0), (0, a), (1, 0.0), (1, b)],
    )
}

fn te10_beta(frequency: f64) -> f64 {
    let k0 = 2.0 * PI * frequency / SPEED_OF_LIGHT_M_PER_S;
    (k0 * k0 - (PI / WR90[0]).powi(2)).sqrt()
}

#[test]
fn rectangular_guide_section_is_matched_with_the_te10_phase() {
    let (f, length) = (10e9, 30e-3);
    let solution = solve(&wr90(2, 4, length), f).unwrap();
    let beta = te10_beta(f);
    for mode in &solution.wave_modes {
        let error = mode.propagation_per_m.im / beta - 1.0;
        eprintln!(
            "TE10 beta {} vs {beta}: {error:.2e}",
            mode.propagation_per_m.im
        );
        assert!(error.abs() < 1e-3);
        assert!(mode.propagation_per_m.re.abs() < 1e-6 * beta);
    }
    let (s11, s21) = (solution.s[0][0], solution.s[1][0]);
    let exact = c64::new((beta * length).cos(), -(beta * length).sin());
    eprintln!(
        "TE10 section |S11| {:.2e}, S21 {s21} vs {exact}",
        s11.norm()
    );
    assert!(s11.norm() < 1e-2, "|S11| = {}", s11.norm());
    assert!((20.0 * s21.norm().log10()).abs() < 0.01);
    assert!((s21 - exact).norm() < 1e-2);
    assert!((solution.s[0][1] - s21).norm() < 1e-9, "reciprocity");
    let power = &solution.excitations[0].power;
    assert!(power.relative_balance_error < 1e-9, "{power:?}");
    assert!((power.accepted_w - power.port_load_w).abs() < 1e-9 * power.incident_w);
}

#[test]
fn deembedding_both_ports_to_one_plane_removes_the_section() {
    let (f, length) = (10e9, 30e-3);
    let mut problem = wr90(2, 3, length);
    problem.wave_ports[0].deembed_m = 0.4 * length;
    problem.wave_ports[1].deembed_m = 0.6 * length;
    let solution = solve(&problem, f).unwrap();
    assert!(
        (solution.s[1][0] - 1.0).norm() < 2e-2,
        "{}",
        solution.s[1][0]
    );
}

#[test]
fn a_port_that_leaves_out_a_propagating_mode_is_rejected() {
    let mut problem = wr90(2, 3, 20e-3);
    // TE20 and TE01 propagate above 13.1 and 14.8 GHz.
    let error = solve(&problem, 16e9).unwrap_err();
    assert!(error.to_string().contains("mode_count"), "{error}");
    for port in &mut problem.wave_ports {
        port.mode_count = 3;
        port.driven_modes = 2;
    }
    let solution = solve(&problem, 16e9).unwrap();
    assert_eq!(solution.port_ids, ["in:1", "in:2", "out:1", "out:2"]);
    let k0 = 2.0 * PI * 16e9 / SPEED_OF_LIGHT_M_PER_S;
    let cutoffs = [PI / WR90[0], 2.0 * PI / WR90[0], PI / WR90[1]];
    for (mode, kc) in solution.wave_modes.iter().zip(cutoffs) {
        let beta = (k0 * k0 - kc * kc).sqrt();
        assert!(
            (mode.propagation_per_m.im / beta - 1.0).abs() < 2e-3,
            "{mode:?}"
        );
    }
    // Modes do not convert in a uniform guide.
    assert!(solution.s[3][0].norm() < 1e-2);
    assert!((solution.s[3][1].norm() - 1.0).abs() < 1e-2);
    for column in 0..4 {
        let total: f64 = (0..4).map(|row| solution.s[row][column].norm_sqr()).sum();
        assert!(total < 1.0 + 1e-9);
    }
}

/// Root of `f` in a bracket where it changes sign.
fn bisect(mut lo: f64, mut hi: f64, f: impl Fn(f64) -> f64) -> f64 {
    let sign = f(lo).signum();
    assert!(sign != f(hi).signum(), "no sign change");
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if f(mid).signum() == sign {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// A dielectric layer on the broad wall gives the hybrid LSM10 mode, which has all three
/// components of E. Its dispersion relation is
/// (k1/ε1) tan(k1 d) + (k2/ε2) tan(k2 (b − d)) = 0 with k_i² = ε_i k0² − (π/a)² − β²
/// (Harrington, *Time-Harmonic Electromagnetic Fields*, §4-6).
#[test]
fn partially_filled_guide_matches_the_lsm_dispersion_relation() {
    let [a, b] = WR90;
    let (f, eps, d) = (10e9, 4.0, 0.4 * WR90[1]);
    let k0 = 2.0 * PI * f / SPEED_OF_LIGHT_M_PER_S;
    let term = |eps: f64, beta: f64, height: f64| {
        let k2 = eps * k0 * k0 - (PI / a).powi(2) - beta * beta;
        let k = k2.abs().sqrt();
        if k2 >= 0.0 {
            k / eps * (k * height).tan()
        } else {
            -k / eps * (k * height).tanh()
        }
    };
    let kc = PI / a;
    let beta = bisect(
        (k0 * k0 - kc * kc).sqrt() * 1.0001,
        (0.6 * eps * k0 * k0 - kc * kc).sqrt(),
        |beta| term(eps, beta, d) + term(1.0, beta, b - d),
    );
    let mut errors = Vec::new();
    for cells in [2, 4] {
        let y = graded_axis(&[
            (0.0, d / cells as f64),
            (d, d / cells as f64),
            (b, d / cells as f64),
        ]);
        let mut problem = guide(
            [uniform(a, 3 * cells), y, uniform(8e-3, cells)],
            2,
            vec![WaveMaterial::VACUUM, WaveMaterial::dielectric(eps, 0.0)],
            |c| usize::from(c[1] < d),
            &[(0, 0.0), (0, a), (1, 0.0), (1, b)],
        );
        // LSM20 propagates too: β² = 14094 per m² by the same relation with 2π/a.
        for port in &mut problem.wave_ports {
            port.mode_count = 2;
        }
        let solution = solve(&problem, f).unwrap();
        let found = solution.wave_modes[0].propagation_per_m.im;
        eprintln!("LSM10 cells {cells}: beta {found:.4} vs {beta:.4}");
        errors.push((found / beta - 1.0).abs());
        assert!(solution.s[0][0].norm() < 3e-2, "{}", solution.s[0][0]);
    }
    assert!(errors[1] < 1e-3, "{errors:?}");
    assert!(errors[0] > 6.0 * errors[1], "{errors:?}");
}

/// Parallel plates of width a and spacing b carry a TEM wave with Z = η0 b/a. A lumped
/// port feeds one end and a wave port ends the other.
#[test]
fn tem_line_has_one_impedance_by_every_definition_and_joins_a_lumped_port() {
    let (a, b, length, f) = (12e-3, 8e-3, 25e-3, 3e9);
    let z = ETA0_OHM * b / a;
    let mut problem = guide(
        [uniform(a, 3), uniform(b, 2), uniform(length, 6)],
        2,
        vec![WaveMaterial::VACUUM],
        |_| 0,
        &[(1, 0.0), (1, b)],
    );
    let input = problem.wave_ports.remove(0);
    problem.ports.push(LumpedPort {
        id: "gap".into(),
        support: PortSupport::Surface(input.triangles),
        direction: [0.0, 1.0, 0.0],
        length_m: b,
        reference_impedance_ohm: z,
        symmetry_impedance_factor: 1.0,
    });
    let (bottom, top) = ([0.4 * a, 0.0, length], [0.4 * a, b, length]);
    for definition in [
        WaveImpedance::PowerVoltage(vec![bottom, top]),
        // A TEM voltage does not depend on the path.
        WaveImpedance::PowerVoltage(vec![bottom, [0.7 * a, 0.5 * b, length], top]),
    ] {
        problem.wave_ports[0].impedance = Some(definition);
        let solution = solve(&problem, f).unwrap();
        let mode = &solution.wave_modes[0];
        let found = mode.impedance_ohm.unwrap();
        assert!((found - z).norm() < 1e-6 * z, "{found} vs {z}");
        let k0 = 2.0 * PI * f / SPEED_OF_LIGHT_M_PER_S;
        assert!((mode.propagation_per_m.im / k0 - 1.0).abs() < 1e-9);
        assert_eq!(solution.port_ids, ["gap", "out"]);
        assert!(solution.s[0][0].norm() < 1e-3, "{}", solution.s[0][0]);
        assert!((solution.input_impedance_ohm[1] - z).norm() < 1e-2 * z);
        // Both voltages point along +y, so S21 = e^{−ikL}, and the matrix is symmetric.
        let exact = c64::new((k0 * length).cos(), -(k0 * length).sin());
        assert!(
            (solution.s[1][0] - exact).norm() < 1e-3,
            "{}",
            solution.s[1][0]
        );
        assert!((solution.s[0][1] - solution.s[1][0]).norm() < 1e-6);
        let out = &solution.excitations[0].ports[1];
        assert!((out.voltage_v / out.current_a + z).norm() < 1e-6 * z);
    }
}

/// Square coaxial line: the loop current and the path voltage must give one impedance.
/// They agree only for a true TEM solution.
#[test]
fn coaxial_line_power_current_and_power_voltage_agree() {
    let (outer, inner, f) = (10e-3, 4e-3, 5e9);
    let (lo, hi) = (0.5 * (outer - inner), 0.5 * (outer + inner));
    let axis = || {
        graded_axis(&[
            (0.0, 1.0e-3),
            (lo, 0.5e-3),
            (0.5 * outer, 1.0e-3),
            (hi, 0.5e-3),
            (outer, 1.0e-3),
        ])
    };
    let mut problem = guide(
        [axis(), axis(), uniform(4e-3, 2)],
        2,
        vec![WaveMaterial::VACUUM],
        |_| 0,
        &[(0, 0.0), (0, outer), (1, 0.0), (1, outer)],
    );
    problem.pec_tets =
        super::super::grid::tets_in_box(&problem.mesh, [lo, lo, -1.0], [hi, hi, 1.0]);
    let c = 0.5 * outer;
    let m = 0.5 * lo;
    let mut found = Vec::new();
    for definition in [
        WaveImpedance::PowerVoltage(vec![[0.0, c, 0.0], [lo, c, 0.0]]),
        WaveImpedance::PowerCurrent(vec![
            [m, m, 0.0],
            [outer - m, m, 0.0],
            [outer - m, outer - m, 0.0],
            [m, outer - m, 0.0],
        ]),
    ] {
        problem.wave_ports.truncate(1);
        problem.wave_ports[0].impedance = Some(definition);
        problem.wave_ports[0].triangles.retain(|t| {
            // The conductor's own cross-section is not part of the guide.
            let x: [f64; 2] = std::array::from_fn(|k| {
                t.iter().map(|&n| problem.mesh.nodes[n][k]).sum::<f64>() / 3.0
            });
            !(x[0] > lo && x[0] < hi && x[1] > lo && x[1] < hi)
        });
        let solution = solve(&problem, f).unwrap();
        found.push(solution.wave_modes[0].impedance_ohm.unwrap());
        // The far end is an open circuit (natural condition): total reflection.
        assert!((solution.s[0][0].norm() - 1.0).abs() < 1e-9);
    }
    eprintln!("square coax: PV {:.3}, PI {:.3}", found[0], found[1]);
    assert!(
        (found[0] - found[1]).norm() < 5e-3 * found[0].norm(),
        "{found:?}"
    );
}
