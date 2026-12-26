//! Held faces whose edge lies on a joint with a thermal resistance: what they give and take also
//! crosses the joint right there.
use std::collections::BTreeMap;

use runmat_analysis_core::*;
use runmat_meshing_core::SolverMeshArtifact;

use super::{
    interface_tests::{boundary, mesh_with, workload, COLD, HOT},
    joint_start_tests::continued,
};
use crate::{contracts::FeaThermalRunResult, execution::ThermalWorkload, ThermalProcedureControl};

/// Conductance of the joint, W/m²/K, and heat capacity of both bodies, J/m³/K.
const H: f64 = 500.0;
const RHO_C: f64 = 1000.0 * 500.0;
const START: f64 = 350.0;

fn transfers() -> [ThermalInterfaceTransfer; 2] {
    [
        ThermalInterfaceTransfer::Conductance(HeatTransferCoefficient::new(H)),
        ThermalInterfaceTransfer::Resistance(ThermalContactResistance::new(1.0 / H)),
    ]
}

/// Two bodies with a joint and the faces `held` at the given temperatures.
fn joined(
    transfer: ThermalInterfaceTransfer,
    held: &[(&str, f64)],
) -> (SolverMeshArtifact, ThermalWorkload) {
    let mesh = mesh_with([2, 5, 2]);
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

/// The same bodies from `START` over `seconds`.
fn over_time(steady: &ThermalWorkload, seconds: f64, steps: usize) -> ThermalWorkload {
    let mut input = continued(
        steady,
        InitialValue::Uniform(Temperature::new(START)),
        Vec::new(),
    );
    input.model.sequence.steps[0].independent_domain = IndependentDomain::TimeSeconds {
        origin: 0.0,
        start: 0.0,
        end: seconds,
        interval_count: steps,
    };
    input.procedure = ThermalProcedureControl::BackwardEuler {
        snapshot_count: steps + 1,
    };
    input
}

/// Heat across the joint (W) and heat held by the first and the second body (J), summed by hand
/// from the published temperatures of each side: both are linear on a triangle or tetrahedron,
/// so its integral is its size times the mean of its corners.
fn by_hand(
    mesh: &SolverMeshArtifact,
    result: &FeaThermalRunResult,
    index: usize,
) -> (f64, [f64; 2]) {
    let nodes = &mesh.topology.nodes;
    let place: BTreeMap<u64, [f64; 3]> = nodes
        .iter()
        .map(|node| (node.node_id, node.coordinates_m.canonical_value()))
        .collect();
    let first: BTreeMap<u64, f64> = nodes
        .iter()
        .zip(result.temperature_snapshots[index].as_host_f64().unwrap())
        .map(|(node, &kelvin)| (node.node_id, kelvin))
        .collect();
    let mut second = first.clone();
    second.extend(
        result.interface_node_ids.iter().copied().zip(
            result.interface_temperature_snapshots[index]
                .as_host_f64()
                .unwrap()
                .iter()
                .copied(),
        ),
    );
    let edge = |from: u64, to: u64| -> [f64; 3] {
        std::array::from_fn(|axis| place[&to][axis] - place[&from][axis])
    };
    let cross = |a: [f64; 3], b: [f64; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let dot = |a: [f64; 3], b: [f64; 3]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
    let mut across = 0.0;
    for face in &mesh.topology.boundary_faces {
        if !face
            .provenance
            .iter()
            .any(|entity| entity.source_topology_id == "interface_lower_upper")
        {
            continue;
        }
        let [a, b, c] = face.node_ids[..] else {
            panic!("a triangle")
        };
        let normal = cross(edge(a, b), edge(a, c));
        let area = 0.5 * dot(normal, normal).sqrt();
        let mean = [a, b, c].iter().map(|n| first[n] - second[n]).sum::<f64>() / 3.0;
        across += H * area * mean;
    }
    let mut stored = [0.0; 2];
    for element in &mesh.topology.volume_elements {
        let [a, b, c, d] = element.node_ids[..] else {
            panic!("a tetrahedron")
        };
        let volume = dot(cross(edge(a, b), edge(a, c)), edge(a, d)).abs() / 6.0;
        let body = usize::from(element.region_id.source_topology_id == "upper");
        let side = if body == 1 { &second } else { &first };
        let mean = [a, b, c, d].iter().map(|n| side[n]).sum::<f64>() / 4.0;
        stored[body] += RHO_C * volume * mean;
    }
    (across, stored)
}

fn close(value: f64, hand: f64) {
    assert!(
        (value - hand).abs() < 1.0e-6 * hand.abs(),
        "{value} W, by hand {hand} W"
    );
}

/// The hot face lies on the first body and the cold one on the second, so what enters is what
/// crosses the joint, and so is what leaves.
fn steady_heat_is_the_heat_across_the_joint(held: [(&str, f64); 2]) {
    for transfer in transfers() {
        let (mesh, input) = joined(transfer, &held);
        let result = input.execute(&mesh).unwrap();
        let balance = &result.energy_balances[0];
        assert!(balance.relative_residual <= input.residual_target);
        let (across, _) = by_hand(&mesh, &result, 0);
        assert!(across > 100.0, "{across}");
        let flow = &balance.prescribed_heat_flow;
        close(flow.entering_w.canonical_value(), across);
        close(flow.leaving_w.canonical_value(), across);
    }
}

#[test]
fn steady_heat_through_two_held_faces_at_one_edge_of_a_joint() {
    steady_heat_is_the_heat_across_the_joint([("lower_x_min", HOT), ("upper_x_min", COLD)]);
}

#[test]
fn steady_heat_through_held_faces_at_two_edges_of_a_joint() {
    steady_heat_is_the_heat_across_the_joint([("lower_x_min", HOT), ("upper_x_max", COLD)]);
}

#[test]
fn steady_heat_through_one_held_face_at_a_joint() {
    steady_heat_is_the_heat_across_the_joint([("lower_x_min", HOT), ("upper_y_max", COLD)]);
}

#[test]
fn steady_heat_through_held_faces_away_from_the_joint() {
    steady_heat_is_the_heat_across_the_joint([("lower_y_min", HOT), ("upper_y_max", COLD)]);
}

/// Over time the hot face also warms its own body, and the cold one takes what its body gives up.
fn heat_over_time_adds_what_the_bodies_store(held: &[(&str, f64)]) {
    const SECONDS: f64 = 4000.0;
    const STEPS: usize = 8;
    for transfer in transfers() {
        let (mesh, steady) = joined(transfer, held);
        let input = over_time(&steady, SECONDS, STEPS);
        let result = input.execute(&mesh).unwrap();
        for (index, balance) in result.energy_balances.iter().enumerate() {
            assert!(balance.relative_residual <= input.residual_target);
            let (_, before) = by_hand(&mesh, &result, index);
            let (across, now) = by_hand(&mesh, &result, index + 1);
            let [first, second] =
                [0, 1].map(|body| (now[body] - before[body]) * STEPS as f64 / SECONDS);
            // The net heat taken up, and what each face carries of it.
            close(
                -balance.prescribed_boundary_power_w.canonical_value(),
                first + second,
            );
            if held.len() == 2 {
                let flow = &balance.prescribed_heat_flow;
                close(flow.entering_w.canonical_value(), across + first);
                close(flow.leaving_w.canonical_value(), across - second);
            }
        }
    }
}

#[test]
fn heat_over_time_through_two_held_faces_at_one_edge_of_a_joint() {
    heat_over_time_adds_what_the_bodies_store(&[("lower_x_min", HOT), ("upper_x_min", COLD)]);
}

#[test]
fn heat_over_time_through_one_held_face_at_a_joint() {
    heat_over_time_adds_what_the_bodies_store(&[("lower_x_min", HOT)]);
}

#[test]
fn heat_over_time_through_a_held_face_away_from_the_joint() {
    heat_over_time_adds_what_the_bodies_store(&[("lower_y_min", HOT)]);
}

/// The wall warms its own body and, across the joint at its edge, the other one. All it gives is
/// the heat that brings both from 350 K to its temperature.
#[test]
fn a_held_wall_that_ends_at_a_joint_gives_all_the_heat_the_bodies_store() {
    const SECONDS: f64 = 100_000.0;
    const STEPS: usize = 200;
    let (mesh, steady) = joined(transfers()[0], &[("lower_x_min", HOT)]);
    let input = over_time(&steady, SECONDS, STEPS);
    let result = input.execute(&mesh).unwrap();
    let mut given = 0.0;
    for balance in &result.energy_balances {
        assert!(balance.relative_residual <= input.residual_target);
        given -= balance.prescribed_boundary_power_w.canonical_value() * SECONDS / STEPS as f64;
    }
    // 1000 kg/m³ · 500 J/kg/K · 0.25 m³ for each kelvin. The wall's own nodes start warm; they
    // stand for a quarter of the first body's width, and that body is 0.4 of the whole.
    let stored = RHO_C * 0.25 * (HOT - START) * (1.0 - 0.25 * 0.4);
    assert!(
        (given - stored).abs() < 1.0e-4 * stored,
        "{given} J of {stored} J"
    );
}
