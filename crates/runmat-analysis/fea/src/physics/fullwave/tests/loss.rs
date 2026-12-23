//! Dielectric and conductor loss against closed forms, and the split of the accepted power
//! between loss and the wave that leaves.
use super::super::grid::{faces_on_plane, graded_axis, StructuredGrid};
use super::super::*;
use super::transmission_line::{frequency, line, End, B};
use std::f64::consts::PI;

/// A TEM line, air – lossy slab – air, that ends in a matched boundary. The fraction of the
/// accepted power that reaches the end is the efficiency of a radiator behind the slab, and
/// follows exactly from the slab's ABCD matrix.
#[test]
fn power_through_a_lossy_slab_matches_the_layered_line() {
    let (start, end, length) = (0.25, 0.5, 0.75);
    let slab = WaveMaterial::dielectric(4.0, 0.1);
    let mut problem = line(2, 24.0, length, End::Absorbing);
    let mesh = &problem.mesh;
    let material: Vec<usize> = mesh
        .tets
        .iter()
        .map(|tet| {
            let z = tet.iter().map(|&n| mesh.nodes[n][2]).sum::<f64>() / 4.0;
            usize::from(z > start && z < end)
        })
        .collect();
    problem.mesh.tet_material = material;
    problem.materials = vec![WaveMaterial::VACUUM, slab];
    let solution = solve(&problem, frequency()).unwrap();

    let index = slab.relative_permittivity.sqrt();
    let gamma_d = c64::new(0.0, 2.0 * PI * (end - start)) * index;
    let z_slab = index.inv(); // over η0
    let v_in = gamma_d.cosh() + z_slab * gamma_d.sinh();
    let i_in = gamma_d.sinh() / z_slab + gamma_d.cosh();
    let through = 1.0 / (v_in * i_in.conj()).re;
    let z_in = v_in / i_in;
    let t = c64::new(0.0, (2.0 * PI * start).tan());
    let z_port = (z_in + t) / (1.0 + z_in * t) * ETA0_OHM;

    let power = &solution.excitations[0].power;
    let found = power.absorbing_boundary_w / power.accepted_w;
    let z = solution.input_impedance_ohm[0];
    eprintln!(
        "RFQ lossy slab: delivered share {found:.6} vs {through:.6}, Zin {z:.3} vs {z_port:.3}"
    );
    assert!((found / through - 1.0).abs() < 1e-3);
    assert!((power.volume_loss_w / power.accepted_w - (1.0 - through)).abs() < 1e-3);
    assert!((z - z_port).norm() < 2e-3 * ETA0_OHM);
    assert!(power.relative_balance_error < 1e-9);
}

/// Attenuation of a line whose plates have surface impedance Z_s. The transverse wavenumber
/// solves κ tan(κb/2) = i k0 Z_s/η0, and γ² = κ² − k0².
#[test]
fn resistive_plates_attenuate_as_the_impedance_wall_mode() {
    let zs = c64::new(0.1, 0.1);
    let length = 1.0;
    let mut problem = line(2, 16.0, length, End::Absorbing);
    problem.surfaces[0].boundary = WaveBoundary::Impedance {
        surface_impedance_ohm: zs,
    };
    let solution = solve(&problem, frequency()).unwrap();
    let k0 = 2.0 * PI;
    let target = c64::new(0.0, k0) * zs / ETA0_OHM;
    let mut kappa_squared = target * (2.0 / B);
    for _ in 0..50 {
        let kappa = kappa_squared.sqrt();
        kappa_squared = target * kappa / (kappa * (0.5 * B)).tan();
    }
    let alpha = (kappa_squared - k0 * k0).sqrt().re.abs();
    let exact = 1.0 - (-2.0 * alpha * length).exp();
    let power = &solution.excitations[0].power;
    let found = power.conductor_loss_w / power.accepted_w;
    eprintln!("RFQ resistive plates: loss share {found:.6e} vs {exact:.6e}");
    assert!((found / exact - 1.0).abs() < 5e-3);
    assert!(power.relative_balance_error < 1e-9);
}

const WR90: [f64; 2] = [22.86e-3, 10.16e-3];

/// WR-90 section with a wave port at each end.
pub(super) fn wr90(
    cells: f64,
    length: f64,
    wall: WaveBoundary,
    filling: WaveMaterial,
) -> FullWaveProblem {
    let [a, b] = WR90;
    let cell = a / cells;
    let mesh = StructuredGrid::new(
        graded_axis(&[(0.0, cell), (a, cell)]),
        graded_axis(&[(0.0, cell), (b, cell)]),
        graded_axis(&[(0.0, cell), (length, cell)]),
    )
    .mesh(|_| 0);
    let (lo, hi) = ([-1.0; 3], [1.0; 3]);
    let walls: Vec<[usize; 3]> = [(0, 0.0), (0, a), (1, 0.0), (1, b)]
        .into_iter()
        .flat_map(|(axis, value)| {
            let faces = faces_on_plane(&mesh, axis, value, lo, hi);
            assert!(!faces.is_empty());
            faces
        })
        .collect();
    let port = |id: &str, z: f64| WavePort::dominant(id, faces_on_plane(&mesh, 2, z, lo, hi));
    FullWaveProblem {
        wave_ports: vec![port("in", 0.0), port("out", length)],
        ports: vec![],
        materials: vec![filling],
        element_order: 2,
        pml: None,
        surfaces: vec![WaveSurface {
            triangles: walls,
            boundary: wall,
        }],
        pec_edges: vec![],
        pec_tets: vec![],
        flux_region: vec![],
        mesh,
    }
}

/// TE10 wall loss, α = R_s (2bπ² + a³k²)/(a³ b β k η) (Pozar, *Microwave Engineering*,
/// 4th ed., eq. 3.96).
#[test]
fn copper_waveguide_attenuates_by_the_te10_wall_loss() {
    let (f, length, conductivity) = (10e9, 60e-3, 5.8e7);
    let zs = surface_impedance_of_conductor(conductivity, 1.0, f);
    let wall = WaveBoundary::Impedance {
        surface_impedance_ohm: zs,
    };
    let solution = solve(&wr90(10.0, length, wall, WaveMaterial::VACUUM), f).unwrap();
    let [a, b] = WR90;
    let k = 2.0 * PI * f / SPEED_OF_LIGHT_M_PER_S;
    let beta = (k * k - (PI / a).powi(2)).sqrt();
    let alpha =
        zs.re * (2.0 * b * PI * PI + a.powi(3) * k * k) / (a.powi(3) * b * beta * k * ETA0_OHM);
    let power = &solution.excitations[0].power;
    let from_walls = power.conductor_loss_w / power.accepted_w / (2.0 * length);
    let s21 = solution.s[1][0].norm();
    let from_s21 = -s21.ln() / length;
    eprintln!(
        "RFQ copper WR-90: alpha {from_walls:.6e} (wall loss), {from_s21:.6e} (S21) vs {alpha:.6e} Np/m, |S11| {:.1e}",
        solution.s[0][0].norm()
    );
    assert!((from_walls / alpha - 1.0).abs() < 0.01);
    assert!((from_s21 / alpha - 1.0).abs() < 0.02);
    assert!(power.relative_balance_error < 1e-9);
}

/// A guide filled with a lossy dielectric: γ² = (π/a)² − k0² ε_r exactly, both for the port
/// mode and for the transmission through the section.
#[test]
fn lossy_dielectric_filling_gives_the_exact_complex_propagation_constant() {
    let (f, length) = (8e9, 40e-3);
    let filling = WaveMaterial::dielectric(2.2, 0.02);
    let solution = solve(&wr90(10.0, length, WaveBoundary::Pec, filling), f).unwrap();
    let k0 = 2.0 * PI * f / SPEED_OF_LIGHT_M_PER_S;
    let gamma = ((PI / WR90[0]).powi(2) - filling.relative_permittivity * (k0 * k0)).sqrt();
    let port = solution.wave_modes[0].propagation_per_m;
    let s21 = solution.s[1][0];
    let exact = (-gamma * length).exp();
    eprintln!("RFQ lossy filling: gamma {port:.5} vs {gamma:.5}, S21 {s21:.5} vs {exact:.5}");
    assert!((port - gamma).norm() < 1e-3 * gamma.norm());
    assert!((port.re / gamma.re - 1.0).abs() < 2e-3);
    assert!((s21.norm() / exact.norm() - 1.0).abs() < 1e-3);
    assert!((s21 - exact).norm() < 1e-2);
}

#[test]
fn a_wave_port_on_a_resistive_wall_is_rejected() {
    let wall = WaveBoundary::Impedance {
        surface_impedance_ohm: c64::new(50.0, 0.0),
    };
    let result = solve(&wr90(10.0, 20e-3, wall, WaveMaterial::VACUUM), 10e9);
    assert!(matches!(result, Err(FullWaveError::Unsupported(_))));
}
