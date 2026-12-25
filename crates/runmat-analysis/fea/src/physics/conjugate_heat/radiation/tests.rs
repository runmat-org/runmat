//! What the iteration does with corrections that leave part of their equation unsolved.
use super::*;
use crate::physics::conjugate_heat::{
    tests::{boundary, case, input, prepare, prescribe},
    ConjugateHeatProblem,
};
use runmat_analysis_core::*;

#[test]
fn an_inexact_correction_never_ends_in_an_accepted_wrong_temperature() {
    let mut c = case([2, 5, 1], ThermalInterfaceTransfer::Perfect);
    prescribe(&mut c, "channel_y_max", 700.0);
    let target = boundary(&c.mesh, "plate_y_min");
    c.model.boundaries = vec![AnalysisBoundary {
        boundary_id: "surroundings".into(),
        target,
        operator: BoundaryOperator::ThermalRadiation {
            ambient_temperature: PrescribedValue::Constant(Temperature::new(290.0)),
            emissivity: SurfaceEmissivity::new(0.8),
        },
    }];
    let p = prepare(&c);
    let flux = vec![0.0; p.topology.faces.len()];
    let problem = ConjugateHeatProblem::prepare(input(&c, &p, &flux)).unwrap();
    let exact = problem.solve().unwrap();
    let equation = Equation::new(&problem.input, &problem.system, None, 700.0).unwrap();
    let start = || vec![0.0; problem.degrees_of_freedom()];
    // Each correction solves only `share` of its equation and leaves the rest.
    let solved = |share: f64| {
        equation.iterate(start(), |state, residual| {
            let (mut correction, iterations) = equation.correction(state, residual)?;
            correction.iter_mut().for_each(|delta| *delta *= share);
            Ok((correction, iterations))
        })
    };
    // A tenth left over each time costs more corrections and ends at the same temperatures.
    let slow = solved(0.9).unwrap();
    assert!(slow.evidence.iteration_count > exact.nonlinear.unwrap().iteration_count);
    for (a, b) in slow.temperature_k.iter().zip(&exact.temperature_k) {
        assert!((a - b).abs() < 1e-6, "{a} vs {b}");
    }
    // Corrections that solve almost nothing barely change the temperatures, and that alone
    // must not count as converged.
    for share in [0.3, 1e-6, 1e-12] {
        assert!(
            matches!(
                solved(share),
                Err(Error::RadiationCorrectionsExhausted | Error::RadiationLineSearchExhausted)
            ),
            "a correction solving {share} of its equation was accepted"
        );
    }
}
