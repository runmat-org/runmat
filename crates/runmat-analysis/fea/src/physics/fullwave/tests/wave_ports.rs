//! Wave-port qualification: an inductive iris and a microstrip line.
use super::super::grid::{faces_on_plane, graded_axis, StructuredGrid};
use super::super::*;
use crate::physics::electrical::cross_section::{
    solve_cross_section, Conductor, ConductorRole, CopperRole, CrossSection,
    CrossSectionMeshControls, Enclosure, StackLayer, StackLayerKind,
};
use std::f64::consts::PI;

const LO: [f64; 3] = [-1.0; 3];
const HI: [f64; 3] = [1.0; 3];

/// Symmetric inductive windows of zero thickness in WR-90 at the planes `windows`, each with
/// an aperture of width d centred in the broad wall. The field does not vary along y and is
/// even about the centre plane, so the model is a thin slice of half the guide with a
/// magnetic wall at x = 0.
fn irises(
    aperture: f64,
    windows: &[f64],
    half_length: f64,
    order: usize,
    edge: f64,
) -> FullWaveProblem {
    let (a, slice) = (22.86e-3, 2.0e-3);
    let x = graded_axis(&[(0.0, 1.5e-3), (0.5 * aperture, edge), (0.5 * a, 1.5e-3)]);
    let mut z_keys = vec![(-half_length, 2.0e-3)];
    for (index, &window) in windows.iter().enumerate() {
        if index > 0 {
            z_keys.push((0.5 * (windows[index - 1] + window), 2.0e-3));
        }
        z_keys.push((window, edge));
    }
    z_keys.push((half_length, 2.0e-3));
    let z = graded_axis(&z_keys);
    let mesh = StructuredGrid::new(x, vec![0.0, slice], z).mesh(|_| 0);
    let mut pec = faces_on_plane(&mesh, 0, 0.5 * a, LO, HI);
    for y in [0.0, slice] {
        pec.extend(faces_on_plane(&mesh, 1, y, LO, HI));
    }
    for &window in windows {
        pec.extend(faces_on_plane(
            &mesh,
            2,
            window,
            [0.5 * aperture, -1.0, -1.0],
            HI,
        ));
    }
    // Reference planes at the outermost windows. Planes beyond them would give a response
    // that arrives before its cause, which no causal model fits.
    let reach = windows.iter().fold(0.0_f64, |m, w| m.max(w.abs()));
    let port = |id: &str, z: f64| WavePort {
        deembed_m: half_length - reach,
        ..WavePort::dominant(id, faces_on_plane(&mesh, 2, z, LO, HI))
    };
    FullWaveProblem {
        wave_ports: vec![port("in", -half_length), port("out", half_length)],
        ports: vec![],
        materials: vec![WaveMaterial::VACUUM],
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

/// References for d/a = 0.4 and 0.5 at 9, 10 and 11 GHz: the shunt reactance X/Z0 from a
/// converged Galerkin mode-matching solution with edge-conditioned aperture functions
/// (Collin, *Field Theory of Guided Waves*, 2nd ed., §8.5), and the formula of Marcuvitz,
/// *Waveguide Handbook*, §5.2:
/// X/Z0 = (a/λg) tan²(πd/2a) {1 + ¾ [1/√(1 − (2a/3λ)²) − 1] sin²(πd/a)}.
const IRIS: [(f64, f64, f64); 6] = [
    (0.4, 9.0, 0.270148),
    (0.4, 10.0, 0.338479),
    (0.4, 11.0, 0.406689),
    (0.5, 9.0, 0.514754),
    (0.5, 10.0, 0.646169),
    (0.5, 11.0, 0.778249),
];

fn marcuvitz(ratio: f64, frequency: f64) -> f64 {
    let a = 22.86e-3;
    let wavelength = SPEED_OF_LIGHT_M_PER_S / frequency;
    let guide = wavelength / (1.0 - (0.5 * wavelength / a).powi(2)).sqrt();
    let third = 1.0 / (1.0 - (2.0 * a / (3.0 * wavelength)).powi(2)).sqrt();
    a / guide
        * (0.5 * PI * ratio).tan().powi(2)
        * (1.0 + 0.75 * (third - 1.0) * (PI * ratio).sin().powi(2))
}

#[test]
#[ignore = "qualification: inductive iris in WR-90 against mode matching and Marcuvitz"]
fn inductive_iris_reactance_matches_marcuvitz() {
    for (ratio, ghz, reference) in IRIS {
        let handbook = marcuvitz(ratio, ghz * 1e9);
        assert!((handbook / reference - 1.0).abs() < 0.005);
        let mut last = f64::NAN;
        for edge in [0.4e-3, 0.2e-3, 0.1e-3, 0.05e-3] {
            let solution =
                solve(&irises(ratio * 22.86e-3, &[0.0], 24e-3, 2, edge), ghz * 1e9).unwrap();
            let s11 = solution.s[0][0];
            // Shunt jX between matched lines: S11 = −1/(1 + 2jX/Z0).
            let x = (-(s11.inv()) - 1.0) / 2.0;
            eprintln!(
                "RFQ iris d/a {ratio} {ghz} GHz edge {edge:e}: X/Z0 {:.5} (Re {:.1e}), mode matching {reference:.5} ({:+.2}%), Marcuvitz {handbook:.5} ({:+.2}%), |S11|²+|S21|² − 1 = {:.1e}, {} unknowns",
                x.im,
                x.re,
                100.0 * (x.im / reference - 1.0),
                100.0 * (x.im / handbook - 1.0),
                s11.norm_sqr() + solution.s[1][0].norm_sqr() - 1.0,
                solution.diagnostics.unknowns
            );
            assert!(x.re.abs() < 5e-3);
            last = x.im;
        }
        assert!(
            (last / reference - 1.0).abs() < 0.01,
            "{last} vs {reference}"
        );
        assert!((last / handbook - 1.0).abs() < 0.02, "{last} vs {handbook}");
    }
}

/// Two windows close a cavity whose resonance is much narrower than the band. The adaptive
/// model must reproduce direct solves it never saw.
#[test]
#[ignore = "qualification: adaptive sweep of a cavity filter against a dense direct sweep"]
fn adaptive_sweep_of_a_cavity_matches_a_dense_direct_sweep() {
    let problem = irises(0.3 * 22.86e-3, &[-9.0e-3, 9.0e-3], 30e-3, 2, 0.4e-3);
    let options = adaptive::AdaptiveSweepOptions::default();
    let sweep = adaptive::adaptive_sweep(&problem, 8.5e9, 11.5e9, &options).unwrap();
    let frequencies: Vec<f64> = (0..=300).map(|k| 8.5e9 + 1e7 * f64::from(k)).collect();
    let direct = super::super::sweep(&problem, &frequencies).unwrap();
    let mut worst = (0.0_f64, 0.0);
    let mut peak = (0.0_f64, 0.0);
    for point in &direct {
        let model = sweep.fit.network.evaluate(point.frequency_hz);
        let error = adaptive::largest_difference(&model, &point.s);
        if error > worst.0 {
            worst = (error, point.frequency_hz);
        }
        if point.s[1][0].norm() > peak.0 {
            peak = (point.s[1][0].norm(), point.frequency_hz);
        }
    }
    let pass = direct.iter().filter(|p| p.s[1][0].norm_sqr() > 0.5).count();
    eprintln!(
        "RFQ adaptive cavity: {} solves instead of {}, order {}, worst |S| error {:.2e} at {:.4e} Hz, resonance {:.3e} Hz (|S21| {:.4}), half-power width {} MHz, {:?}",
        sweep.points.len(),
        direct.len(),
        sweep.fit.network.order(),
        worst.0,
        worst.1,
        peak.1,
        peak.0,
        10 * pass,
        sweep.fit.passivity
    );
    assert!(sweep.fit.converged && sweep.fit.passivity.passive);
    assert!(sweep.points.len() < 25);
    assert!(worst.0 < 3.0 * options.tolerance);
}

/// Microstrip in an insulating enclosure, cut in half by a magnetic wall.
fn microstrip(order: usize, edge: f64, impedance: WaveImpedance) -> FullWaveProblem {
    let (eps, h, w) = (4.4, 1.0e-3, 1.9e-3);
    let (half_width, air, length) = (8.0e-3, 7.0e-3, 2.0e-3);
    let x = graded_axis(&[(0.0, 0.3e-3), (0.5 * w, edge), (half_width, 1.2e-3)]);
    let y = graded_axis(&[(0.0, 0.25e-3), (h, edge), (h + air, 1.2e-3)]);
    let mesh =
        StructuredGrid::new(x, y, vec![0.0, 0.5 * length, length]).mesh(|c| usize::from(c[1] < h));
    let mut pec = faces_on_plane(&mesh, 1, 0.0, LO, HI);
    pec.extend(faces_on_plane(&mesh, 1, h, LO, [0.5 * w, 1.0, 1.0]));
    let port = |id: &str, z: f64, impedance| WavePort {
        impedance,
        symmetry_impedance_factor: 2.0,
        ..WavePort::dominant(id, faces_on_plane(&mesh, 2, z, LO, HI))
    };
    FullWaveProblem {
        wave_ports: vec![port("in", 0.0, Some(impedance)), port("out", length, None)],
        ports: vec![],
        materials: vec![WaveMaterial::VACUUM, WaveMaterial::dielectric(eps, 0.0)],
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

#[test]
#[ignore = "qualification: microstrip wave port against the quasi-TEM cross-section solver"]
fn microstrip_port_impedance_matches_the_cross_section_solver() {
    let layer = |name: &str, thickness_m: f64, kind| StackLayer {
        name: name.into(),
        thickness_m,
        kind,
    };
    let section = CrossSection {
        layers: vec![
            layer(
                "top",
                0.0,
                StackLayerKind::Copper {
                    role: CopperRole::Signal,
                    fill_relative_permittivity: None,
                },
            ),
            layer(
                "core",
                1.0e-3,
                StackLayerKind::Dielectric {
                    relative_permittivity: 4.4,
                },
            ),
            layer(
                "ground",
                0.035e-3,
                StackLayerKind::Copper {
                    role: CopperRole::ReferencePlane,
                    fill_relative_permittivity: None,
                },
            ),
        ],
        conductors: vec![Conductor {
            name: "line".into(),
            layer: "top".into(),
            role: ConductorRole::Signal,
            center_m: 0.0,
            width_m: 1.9e-3,
            etch_angle_rad: 0.5 * PI,
            base: None,
        }],
        mesh: CrossSectionMeshControls {
            edge_size_m: Some(5.0e-6),
            ..Default::default()
        },
        enclosure: Some(Enclosure {
            half_width_m: 8.0e-3,
            air_m: 7.0e-3,
        }),
    };
    let line = solve_cross_section(&section).unwrap();
    let (z_ref, eps_ref) = (
        line.characteristic_impedance_ohm[0][0],
        line.effective_permittivity[0],
    );
    let (h, w) = (1.0e-3, 1.9e-3);
    for definition in [
        WaveImpedance::PowerVoltage(vec![[0.0, 0.0, 0.0], [0.0, h, 0.0]]),
        // Half of a loop around the strip. H·dl vanishes on the magnetic wall that closes it.
        WaveImpedance::PowerCurrent(vec![
            [0.0, 0.4 * h, 0.0],
            [w, 0.4 * h, 0.0],
            [w, 2.0 * h, 0.0],
            [0.0, 2.0 * h, 0.0],
        ]),
    ] {
        for edge in [0.2e-3, 0.1e-3, 0.05e-3] {
            let solution = solve(&microstrip(2, edge, definition.clone()), 1e9).unwrap();
            let mode = &solution.wave_modes[0];
            let z = mode.impedance_ohm.unwrap();
            eprintln!(
                "RFQ microstrip edge {edge:e}: Z {:.3}{:+.1e}j vs {z_ref:.3} ohm ({:+.2}%), eps_eff {:.4} vs {eps_ref:.4} ({:+.2}%), |S11| {:.1e}",
                z.re,
                z.im,
                100.0 * (z.re / z_ref - 1.0),
                mode.effective_permittivity.re,
                100.0 * (mode.effective_permittivity.re / eps_ref - 1.0),
                solution.s[0][0].norm()
            );
            assert!((z.re / z_ref - 1.0).abs() < 0.02);
            assert!((mode.effective_permittivity.re / eps_ref - 1.0).abs() < 0.02);
            assert!(solution.s[0][0].norm() < 1e-2);
        }
    }
}
