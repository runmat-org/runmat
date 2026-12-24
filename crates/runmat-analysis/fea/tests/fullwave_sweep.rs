//! Full-wave sweep through the public interface, natively and on the browser target, which
//! has one thread and 32-bit addresses.
//!
//! A parallel-plate TEM line of length ℓ with a short at its end has the input impedance
//! Zin = i Z tan(k ℓ), Z = η0 b / a.
use runmat_analysis_fea::physics::fullwave::grid::{faces_on_plane, StructuredGrid};
use runmat_analysis_fea::physics::fullwave::*;

const SIDE: f64 = 0.125;
const CELL: f64 = 0.0625;
const LENGTH: f64 = 0.375;

fn shorted_line() -> FullWaveProblem {
    // Binary fractions, so that the planes meet the grid nodes exactly.
    let across = || vec![0.0, CELL, SIDE];
    let along = (0..=6).map(|k| CELL * f64::from(k)).collect();
    let grid = StructuredGrid::new(across(), across(), along);
    let mesh = grid.mesh(|_| 0);
    let plane = |axis, at| faces_on_plane(&mesh, axis, at, [-1.0; 3], [2.0; 3]);
    let walls = [plane(1, 0.0), plane(1, SIDE), plane(2, LENGTH)].concat();
    FullWaveProblem {
        ports: vec![LumpedPort {
            id: "P1".into(),
            support: PortSupport::Surface(plane(2, 0.0)),
            direction: [0.0, 1.0, 0.0],
            length_m: SIDE,
            reference_impedance_ohm: ETA0_OHM,
            symmetry_impedance_factor: 1.0,
        }],
        mesh,
        materials: vec![WaveMaterial::VACUUM],
        element_order: 2,
        pml: None,
        surfaces: vec![WaveSurface {
            triangles: walls,
            boundary: WaveBoundary::Pec,
        }],
        wave_ports: vec![],
        pec_edges: vec![],
        pec_tets: vec![],
        flux_region: vec![],
    }
}

#[cfg_attr(not(target_arch = "wasm32"), test)]
#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
fn a_sweep_solves_every_frequency_and_reports_the_failed_one() {
    let problem = shorted_line();
    // Wavelength 1 m at the first frequency.
    let band = [1.0, f64::NAN, 0.8, 0.5].map(|f| f * SPEED_OF_LIGHT_M_PER_S);
    for method in [
        LinearMethod::Auto,
        LinearMethod::AutoMixedPrecision,
        LinearMethod::Direct,
        LinearMethod::Iterative,
    ] {
        let options = SweepOptions {
            method,
            ..SweepOptions::default()
        };
        let points = sweep(&problem, &band, options).unwrap();
        assert_eq!(points.len(), band.len());
        for (point, frequency) in points.iter().zip(band) {
            if frequency.is_nan() {
                assert!(matches!(point, Err(FullWaveError::InvalidInput(_))));
                continue;
            }
            let point = point.as_ref().unwrap();
            let phase = std::f64::consts::TAU * frequency / SPEED_OF_LIGHT_M_PER_S * LENGTH;
            let exact = c64::new(0.0, ETA0_OHM * phase.tan());
            let error = (point.input_impedance_ohm[0] - exact).norm() / exact.norm();
            assert!(error < 1e-3, "{method:?} {frequency:e}: {error:e}");
            #[cfg(target_arch = "wasm32")]
            assert_eq!(point.diagnostics.threads, 1);
        }
    }
}
