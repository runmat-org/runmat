//! Held faces whose edge lies on a joint with a thermal resistance.
use runmat_analysis_core::*;
use runmat_meshing_core::SolverMeshArtifact;

use super::{
    interface_tests::{boundary, mesh_with, workload, COLD, HOT},
    joint_start_tests::continued,
};
use crate::{execution::ThermalWorkload, ThermalProcedureControl};

/// Two bodies joined by 500 W/m²/K with the side walls `held` at the given temperatures.
fn joined(held: &[(&str, f64)]) -> (SolverMeshArtifact, ThermalWorkload) {
    let mesh = mesh_with([2, 5, 2]);
    let transfer = ThermalInterfaceTransfer::Conductance(HeatTransferCoefficient::new(500.0));
    let mut input = workload(&mesh, transfer);
    input.model.constraints = held
        .iter()
        .map(|&(name, kelvin)| {
            AnalysisConstraint::Thermal(ThermalConstraint {
                constraint_id: name.into(),
                kind: ThermalConstraintKind::Prescribed {
                    target: boundary(&mesh, name),
                    value: PrescribedValue::Constant(Temperature::new(kelvin)),
                },
            })
        })
        .collect();
    (mesh, input)
}

/// The wall warms its own body and, across the joint at its edge, the other one. All it gives is
/// the heat that brings both from 350 K to its temperature.
#[test]
fn a_held_wall_that_ends_at_a_joint_gives_all_the_heat_the_bodies_store() {
    const SECONDS: f64 = 100_000.0;
    const STEPS: usize = 200;
    let (mesh, steady) = joined(&[("lower_x_min", HOT)]);
    let mut input = continued(
        &steady,
        InitialValue::Uniform(Temperature::new(350.0)),
        Vec::new(),
    );
    input.model.sequence.steps[0].independent_domain = IndependentDomain::TimeSeconds {
        origin: 0.0,
        start: 0.0,
        end: SECONDS,
        interval_count: STEPS,
    };
    input.procedure = ThermalProcedureControl::BackwardEuler {
        snapshot_count: STEPS + 1,
    };
    let result = input.execute(&mesh).unwrap();
    let mut given = 0.0;
    for balance in &result.energy_balances {
        assert!(balance.relative_residual <= input.residual_target);
        given -= balance.prescribed_boundary_power_w.canonical_value() * SECONDS / STEPS as f64;
    }
    // 1000 kg/m³ · 500 J/kg/K · 0.25 m³ for each kelvin. The wall's own nodes start warm; they
    // stand for a quarter of the first body's width, and that body is 0.4 of the whole.
    let stored = 1000.0 * 500.0 * 0.25 * (HOT - 350.0) * (1.0 - 0.25 * 0.4);
    assert!(
        (given - stored).abs() < 1.0e-4 * stored,
        "{given} of {stored}"
    );
}

#[test]
fn heat_from_one_held_wall_to_another_across_a_joint_balances() {
    let (mesh, input) = joined(&[("lower_x_min", HOT), ("upper_x_min", COLD)]);
    let result = input.execute(&mesh).unwrap();
    let balance = &result.energy_balances[0];
    assert!(balance.relative_residual <= input.residual_target);
    let entering = balance.prescribed_heat_flow.entering_w.canonical_value();
    let leaving = balance.prescribed_heat_flow.leaving_w.canonical_value();
    assert!(entering > 0.0);
    assert!(
        (entering - leaving).abs() <= 1.0e-8 * entering,
        "{entering} {leaving}"
    );
    // Less than the whole joint, 0.5 m × 0.5 m, would carry with each side at its wall's
    // temperature.
    assert!(entering < 500.0 * 0.25 * (HOT - COLD), "{entering}");
}
