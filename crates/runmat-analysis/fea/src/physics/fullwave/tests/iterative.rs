//! The iterative solver against the direct one on the same discrete systems.
use super::super::*;
use super::loss::wr90;
use super::patch::PatchMesh;
use super::transmission_line::{line, End};

/// Both solutions satisfy the same system, so their port quantities may differ only by the
/// accepted residual times the conditioning of the port quantity.
fn compare(label: &str, problem: &FullWaveProblem, frequency_hz: f64, tolerance: f64) {
    let direct = solve_with(problem, frequency_hz, LinearMethod::Direct).unwrap();
    let iterative = solve_with(problem, frequency_hz, LinearMethod::Iterative).unwrap();
    let error = adaptive::largest_difference(&iterative.s, &direct.s);
    let power = |s: &FullWaveSolution| {
        let p = &s.excitations[0].power;
        [p.accepted_w, p.radiated_w(), p.dissipated_w()]
    };
    let scale = direct.excitations[0].power.source_w;
    let power_error = power(&iterative)
        .iter()
        .zip(power(&direct))
        .map(|(a, b)| (a - b).abs() / scale)
        .fold(0.0, f64::max);
    let (d, i) = (&direct.diagnostics, &iterative.diagnostics);
    eprintln!(
        "RFQ iterative {label}: {} unknowns, |dS| {error:.2e}, power {power_error:.2e}, residual {:.1e}, {} iterations in {:.1} s; direct {:.1} s",
        d.unknowns, i.worst_relative_residual, i.iterations, i.solve_s, d.solve_s
    );
    assert_eq!(d.iterations, 0);
    assert!(i.iterations > 0 && i.worst_relative_residual <= 1e-8);
    assert!(error < tolerance && power_error < tolerance);
}

#[test]
fn iterative_solution_matches_direct_on_ports_losses_and_pml() {
    let lossy = WaveBoundary::Impedance {
        surface_impedance_ohm: surface_impedance_of_conductor(5.8e7, 1.0, 10e9),
    };
    let guide = wr90(6.0, 40e-3, lossy, WaveMaterial::dielectric(1.5, 0.01));
    compare("lossy guide", &guide, 9e9, 1e-5);
    let line = line(2, 16.0, 1.0, End::Pml(8));
    compare(
        "line into PML",
        &line,
        super::transmission_line::frequency(),
        1e-5,
    );
}

#[test]
#[ignore = "qualification: iterative against direct solver on a patch antenna"]
fn iterative_patch_matches_the_direct_solution() {
    for edge in [0.6e-3, 0.3e-3] {
        let mesh = PatchMesh {
            edge,
            ..PatchMesh::BASE
        };
        compare(
            &format!("patch {:.1} mm", edge * 1e3),
            &mesh.problem(),
            9.4e9,
            1e-5,
        );
    }
}

#[test]
#[ignore = "qualification: iterative against direct solver on the V09 wire"]
fn iterative_wire_matches_the_direct_solution() {
    let wire = super::antenna::v09_wire(2);
    compare("V09 wire", &wire.problem(), 5.5e9, 1e-5);
}
