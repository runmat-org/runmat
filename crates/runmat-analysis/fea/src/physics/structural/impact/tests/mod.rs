//! Closed-form checks of the material point; whole solves are in `tests/impact_verification`.
use super::material::*;
use super::tensor::{contraction, full, invert, multiply, push_forward, Mat3};

const SHEAR: f64 = 26e9;

fn close(value: f64, expected: f64, tolerance: f64) {
    assert!(
        (value - expected).abs() <= tolerance * expected.abs().max(1e-300),
        "{value:e} against {expected:e}"
    );
}

fn laws() -> [FlowLaw; 3] {
    let linear = Hardening::Linear {
        yield_stress: 276e6,
        modulus: 640e6,
    };
    [
        FlowLaw {
            hardening: linear,
            rate: RateLaw::Independent,
            thermal: None,
        },
        FlowLaw {
            hardening: linear,
            rate: RateLaw::CowperSymonds {
                reference: 6500.0,
                exponent: 4.0,
            },
            thermal: None,
        },
        FlowLaw {
            hardening: Hardening::Power {
                a: 324e6,
                b: 114e6,
                n: 0.42,
            },
            rate: RateLaw::JohnsonCook {
                coefficient: 0.002,
                reference: 1.0,
            },
            thermal: Some(ThermalSoftening {
                exponent: 1.34,
                reference_temperature: 293.0,
                melting_temperature: 925.0,
                heat_capacity: 2700.0 * 896.0,
                heat_fraction: 0.9,
            }),
        },
    ]
}

/// Constant-volume stretch along x at a constant logarithmic rate, optionally with a rotation
/// about z that grows with it. Returns the stress and the state at the end.
fn stretch(law: &FlowLaw, rate: f64, steps: usize, spin: f64) -> ([f64; 6], PlasticState, Mat3) {
    let dt = 0.2 / rate / steps as f64;
    let mut state = PlasticState::default();
    let mut stress = [0.0; 6];
    let mut turn = [[0.0; 3]; 3];
    for step in 1..=steps {
        let strain = rate * dt * step as f64;
        let (along, across) = (strain.exp(), (-0.5 * strain).exp());
        let (sin, cos) = (spin * step as f64 / steps as f64).sin_cos();
        turn = [[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]];
        let stretch = [[along, 0.0, 0.0], [0.0, across, 0.0], [0.0, 0.0, across]];
        let deformation = multiply(&turn, &stretch);
        let (inverse, jacobian) = invert(&deformation);
        stress = plastic_deviator(SHEAR, law, &mut state, &deformation, &inverse, jacobian, dt);
    }
    (stress, state, turn)
}

// witness: FEA-IMPACT-DYNAMICS-001/material_laws @ structural_impact/mesh_independent/numerical_kernel; coverage: partial;
//   boundary: One material point; see the test name for the property.
#[test]
fn rate_and_temperature_laws_follow_their_definitions() {
    let [_, cowper_symonds, johnson_cook] = laws();
    // Cowper and Symonds: the flow stress doubles at the reference rate.
    close(cowper_symonds.stress(0.1, 6500.0, 0.0), 2.0 * 340e6, 1e-12);
    // Johnson and Cook: one factor `1 + C` per e-fold of the rate, none below the reference
    // rate, and no strength at the melting temperature.
    let cold = 324e6 + 114e6 * 0.1_f64.powf(0.42);
    close(
        johnson_cook.stress(0.1, 1f64.exp(), 0.0),
        1.002 * cold,
        1e-12,
    );
    close(johnson_cook.stress(0.1, 0.01, 0.0), cold, 1e-12);
    let half_way = 1.0 - 0.5_f64.powf(1.34);
    close(johnson_cook.stress(0.1, 1.0, 316.0), half_way * cold, 1e-12);
    assert_eq!(johnson_cook.stress(0.1, 1.0, 632.0), 0.0);
}

// witness: FEA-IMPACT-DYNAMICS-001/material_laws @ structural_impact/mesh_independent/numerical_kernel; coverage: partial;
//   boundary: One material point; see the test name for the property.
#[test]
fn steady_stretching_carries_the_flow_stress_of_its_rate() {
    for law in laws() {
        for rate in [10.0, 6500.0] {
            let (stress, state, _) = stretch(&law, rate, 4000, 0.0);
            let equivalent = (1.5 * contraction(&stress)).sqrt();
            // The plastic part of the stretch is all of it but the elastic `e = stress / 3G`.
            // The flow rule scales the flow by the mean of the elastic metric, not by its axial
            // term, so uniaxial flow runs `1 + e` faster than the stretch; `e` grows from first
            // yield to the end as the material hardens.
            let elastic = equivalent / (3.0 * SHEAR);
            let first = law.stress(0.0, rate, 0.0) / (3.0 * SHEAR);
            let faster = 1.0 + 0.5 * (first + elastic);
            close(state.strain, (0.2 - elastic) * faster, 1e-3);
            let expected = law.stress(state.strain, rate, state.temperature_rise);
            close(equivalent, expected, 2e-3);
            if let Some(thermal) = law.thermal {
                close(
                    state.temperature_rise,
                    thermal.heat_fraction * state.work / thermal.heat_capacity,
                    1e-9,
                );
            }
        }
    }
}

// witness: FEA-IMPACT-DYNAMICS-001/material_laws @ structural_impact/mesh_independent/numerical_kernel; coverage: partial;
//   boundary: One material point; see the test name for the property.
#[test]
fn turning_the_part_while_it_deforms_only_turns_the_stress() {
    for law in laws() {
        let (still, state, _) = stretch(&law, 500.0, 50, 0.0);
        let (turned, turned_state, turn) = stretch(&law, 500.0, 50, 2.0);
        let expected = push_forward(&turn, &still);
        let size = contraction(&still).sqrt();
        for (a, b) in turned.iter().zip(expected) {
            assert!((a - b).abs() <= 1e-9 * size, "{a:e} against {b:e}");
        }
        close(turned_state.strain, state.strain, 1e-9);
        assert_eq!(full(&turned)[0][1], full(&turned)[1][0]);
    }
}
