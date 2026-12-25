//! Solved-temperature continuum refinement; no discrete operator is used as its reference.
//!
//! On the unit cube: -k T''=q, T(0)=T(1)=Tref, insulated lateral faces.
//! With nu=0 and uy=uz=0, ux'=alpha*(T-Tref) is traction-free axial equilibrium.
//! Thus T-Tref=q*x*(1-x)/(2k), ux=alpha*q*(x²/2-x³/3)/(2k),
//! sigma_xx=0, sigma_yy=sigma_zz=-E*alpha*(T-Tref). The axial equation holds for any E(T), so a
//! modulus E*(1+c*(T-Tref)) leaves ux unchanged and enters the lateral stress and the energy.
//! Lateral constraints are part of the advertised reference, not a free-expansion claim.

use super::*;
use crate::topology::{
    test_meshes::{quadratic_slab_mesh, slab_mesh},
    AnalysisProjection,
};

mod evidence;
mod execution;
mod fixture;

const CONDUCTIVITY: f64 = 1.0;
const GENERATION: f64 = 80.0;
const YOUNGS: f64 = 100.0;
const REFINEMENTS: [usize; 3] = [1, 2, 4];

fn excess_temperature(x: f64) -> f64 {
    GENERATION * x * (1.0 - x) / (2.0 * CONDUCTIVITY)
}

fn displacement(x: f64) -> f64 {
    ALPHA * GENERATION * (x * x / 2.0 - x * x * x / 3.0) / (2.0 * CONDUCTIVITY)
}

#[derive(Debug)]
struct Errors {
    temperature: f64,
    flux: f64,
    displacement: f64,
    stress: f64,
    energy: f64,
    reaction_moment: f64,
}

#[test]
fn solved_nonuniform_temperature_to_thermoelasticity_converges_to_independent_continuum() {
    converges_to_independent_continuum(0.0, &REFINEMENTS, &REFINEMENTS, |stress| {
        refinement("Tet4 mean stress", stress.iter().copied(), 0.50);
    });
}

/// The modulus falls to half of its declared value where the solid is hottest.
#[test]
fn a_modulus_that_follows_the_temperature_converges_to_the_same_independent_continuum() {
    // The other limits are those of the constant modulus. The Tet4 stress error has two parts.
    // The axial part is first order: strain is constant in an element and thermal strain is not.
    // Its order rises to 1 from below, because coarse elements miss part of the temperature
    // gradient. The lateral part is second order. With a constant modulus it is large enough to
    // lift the order of the sum above 1; softening shrinks it where the solid is hottest, so the
    // order of the sum rises to 1 from below (each error more than half of the previous one).
    converges_to_independent_continuum(-0.05, &[2, 4, 8, 16], &[2, 4, 8], |stress| {
        let orders = stress
            .windows(2)
            .map(|pair| (pair[0] / pair[1]).log2())
            .collect::<Vec<_>>();
        assert!(
            orders.windows(2).all(|pair| pair[1] > pair[0]) && orders[orders.len() - 1] >= 0.9,
            "Tet4 mean stress {stress:?} has orders {orders:?}"
        );
        assert!(stress[stress.len() - 1] < 0.045, "{stress:?}");
    });
}

fn converges_to_independent_continuum(
    softening_per_k: f64,
    tet4_cells: &[usize],
    tet10_cells: &[usize],
    tet4_stress_converges: impl Fn(&[f64]),
) {
    for quadratic in [false, true] {
        let mut errors = Vec::new();
        for &cells in if quadratic { tet10_cells } else { tet4_cells } {
            let mesh = if quadratic {
                quadratic_slab_mesh(cells)
            } else {
                slab_mesh(cells)
            };
            let mut model = fixture::model(&mesh);
            modal::set_modulus(&mut model, 1.0, softening_per_k);
            let heat = crate::run_thermal_with_options(
                &model,
                ComputeBackend::Cpu,
                ThermalSolveOptions {
                    procedure: ThermalProcedureControl::Steady,
                    residual_target: 1.0e-12,
                    solver_mesh: Some(mesh.clone()),
                    ..Default::default()
                },
            )
            .unwrap();
            let original =
                CanonicalSemanticState::from_thermal_result(&model, &mesh, &heat).unwrap();
            let bytes = original.canonical_bytes().unwrap();
            let cold = CanonicalSemanticState::from_canonical_bytes(&bytes).unwrap();
            assert_eq!(cold, original);
            let result = execution::solve(&model, &mesh, &cold);
            assert_eq!(cold.canonical_bytes().unwrap(), bytes);
            assert_eq!(result.thermal_transition.source_state, cold.identity);
            assert_eq!(
                result.linearization.thermal_source().unwrap().transition(),
                &result.thermal_transition
            );
            let error = evidence::measure(&mesh, &heat, &cold, &result, softening_per_k);
            println!("thermoelastic parabolic heat: softening={softening_per_k} quadratic={quadratic} cells={cells} {error:?}");
            errors.push(error);
        }
        // The quadratic temperature and its affine heat flux are exact in Tet10. Its
        // cubic mechanical response is deliberately not representable on a coarse mesh.
        if quadratic {
            assert!(errors
                .iter()
                .all(|e| e.temperature < 1.0e-8 && e.flux < 1.0e-8));
            refinement(
                "Tet10 displacement",
                errors.iter().map(|e| e.displacement),
                0.17,
            );
            refinement("Tet10 mean stress", errors.iter().map(|e| e.stress), 0.45);
            refinement(
                "Tet10 elastic energy",
                errors.iter().map(|e| e.energy),
                0.10,
            );
            assert!(errors.iter().all(|e| e.reaction_moment < 1.0e-10));
            let finest = errors.last().unwrap();
            assert!(finest.displacement < 0.002);
            assert!(finest.stress < 0.005);
            assert!(finest.energy < 0.0005);
        } else {
            refinement(
                "Tet4 temperature",
                errors.iter().map(|e| e.temperature),
                0.26,
            );
            refinement("Tet4 mean heat flux", errors.iter().map(|e| e.flux), 0.51);
            refinement(
                "Tet4 displacement",
                errors.iter().map(|e| e.displacement),
                0.34,
            );
            tet4_stress_converges(&errors.iter().map(|e| e.stress).collect::<Vec<_>>());
            refinement("Tet4 elastic energy", errors.iter().map(|e| e.energy), 0.35);
            refinement(
                "Tet4 reaction moments",
                errors.iter().map(|e| e.reaction_moment),
                0.26,
            );
            let finest = errors.last().unwrap();
            assert!(finest.temperature < 0.05);
            assert!(finest.flux < 0.11);
            assert!(finest.displacement < 0.05);
            assert!(finest.stress < 0.13);
            assert!(finest.energy < 0.09);
            assert!(finest.reaction_moment < 0.07);
        }
    }
}

fn refinement(name: &str, values: impl Iterator<Item = f64>, maximum_ratio: f64) {
    let values = values.collect::<Vec<_>>();
    assert!(
        values.iter().all(|value| value.is_finite()),
        "{name}: {values:?}"
    );
    assert!(
        values
            .windows(2)
            .all(|pair| pair[1] < maximum_ratio * pair[0]),
        "{name} did not converge: {values:?}"
    );
}
