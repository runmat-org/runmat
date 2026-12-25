//! A transient step whose body starts at one temperature while a face is held at another.
use runmat_analysis_core::*;
use runmat_meshing_core::{
    fixtures::{fixture_region, layered_box_mesh},
    SolverMeshArtifact,
};

use super::{
    interface_tests::{boundary, mesh_with, workload, COLD, HOT},
    joint_start_tests::{continued, saved},
};
use crate::{contracts::FeaThermalRunResult, execution::ThermalWorkload, ThermalProcedureControl};

const START: f64 = 350.0;
const HELD: f64 = 412.5;
/// Conductivity of the bar, W/m/K.
const K: f64 = 40.0;
/// Heat capacity of the bar per volume, J/m³/K.
const RHO_C: f64 = 1000.0 * 500.0;
const SIDE: f64 = 0.1;

/// A 1 m bar along y in `cells` layers: the end y = 0 is held at `held`, the rest is insulated.
/// The whole bar starts at `START` and is followed over `duration` in `steps` steps.
fn bar(
    cells: usize,
    held: PrescribedValue<Temperature>,
    duration: f64,
    steps: usize,
) -> (SolverMeshArtifact, ThermalWorkload) {
    let mesh = layered_box_mesh([1, cells, 1], [SIDE, 1.0, SIDE], &[(2.0, "lower")]);
    let mut input = workload(&mesh_with([2, 5, 2]), ThermalInterfaceTransfer::Perfect);
    input.model.interfaces.clear();
    input.model.materials.truncate(1);
    input.model.material_assignments.truncate(1);
    input.model.material_assignments[0].target =
        PropertyRegionTarget::solid(fixture_region("lower"));
    input.model.thermal = Some(ThermalDomain {
        reference_temperature: Temperature::new(293.15),
    });
    input.model.constraints = vec![AnalysisConstraint::Thermal(ThermalConstraint {
        constraint_id: "held".into(),
        kind: ThermalConstraintKind::Prescribed {
            target: boundary(&mesh, "lower_y_min"),
            value: held,
        },
    })];
    let mut input = continued(
        &input,
        InitialValue::Uniform(Temperature::new(START)),
        Vec::new(),
    );
    input.model.sequence.steps[0].independent_domain = IndependentDomain::TimeSeconds {
        origin: 0.0,
        start: 0.0,
        end: duration,
        interval_count: steps,
    };
    input.procedure = ThermalProcedureControl::BackwardEuler {
        snapshot_count: steps + 1,
    };
    (mesh, input)
}

fn constant(kelvin: f64) -> PrescribedValue<Temperature> {
    PrescribedValue::Constant(Temperature::new(kelvin))
}

/// Temperature of the bar at `y` after `time`, from the series of a slab whose end steps from
/// `START` to `HELD`; without `y`, its mean over the bar.
fn series(y: Option<f64>, time: f64) -> f64 {
    let sum: f64 = (0..200)
        .map(|n| {
            let rate = (f64::from(n) + 0.5) * std::f64::consts::PI;
            let shape = y.map_or(1.0 / rate, |y| (rate * y).sin());
            2.0 / rate * shape * (-rate * rate * K / RHO_C * time).exp()
        })
        .sum();
    HELD - (HELD - START) * sum
}

fn snapshot(result: &FeaThermalRunResult, index: usize) -> &[f64] {
    result.temperature_snapshots[index].as_host_f64().unwrap()
}

/// Largest error of a node at the end, and the error of the stored heat as a share of the heat
/// that would bring the whole bar from `START` to `HELD`.
fn errors(cells: usize, steps: usize) -> (f64, f64) {
    const DURATION: f64 = 1250.0;
    let (mesh, input) = bar(cells, constant(HELD), DURATION, steps);
    let result = input.execute(&mesh).unwrap();
    for (node, kelvin) in mesh.topology.nodes.iter().zip(snapshot(&result, 0)) {
        let held = node.coordinates_m.canonical_values()[1] == 0.0;
        assert_eq!(*kelvin, if held { HELD } else { START });
    }
    let largest = mesh
        .topology
        .nodes
        .iter()
        .zip(snapshot(&result, steps))
        .map(|(node, kelvin)| {
            (kelvin - series(Some(node.coordinates_m.canonical_values()[1]), DURATION)).abs()
        })
        .fold(0.0, f64::max);
    let step = DURATION / steps as f64;
    let mut stored = 0.0;
    for balance in &result.energy_balances {
        // What the held end gives is what the bar stores.
        assert!(balance.relative_residual <= input.residual_target);
        stored += balance.storage_rate_w.canonical_value() * step;
    }
    let capacity = RHO_C * SIDE * SIDE;
    let exact = capacity * (series(None, DURATION) - START);
    (
        largest,
        (stored - exact).abs() / (capacity * (HELD - START)),
    )
}

#[test]
fn a_bar_with_a_suddenly_hotter_end_follows_the_series_solution() {
    let coarse = errors(10, 25);
    let finer_mesh = errors(20, 25);
    let finer_steps = errors(10, 100);
    let fine = errors(20, 100);
    // Of the 62.5 K step the coarse run misses 0.5 % at its worst node and the fine one 0.2 %.
    assert!(coarse.0 < 0.35, "{coarse:?}");
    assert!(fine.0 < 0.13, "{fine:?}");
    assert!(finer_mesh.0 < coarse.0 && finer_steps.0 < coarse.0);
    assert!(fine.0 < finer_mesh.0 && fine.0 < finer_steps.0);
    // The held nodes are at their temperature from the start, so the heat that warms their share
    // of the first layer, half a layer, is not in the balance. It halves with the layer.
    for (cells, error) in [
        (10.0, coarse),
        (20.0, finer_mesh),
        (10.0, finer_steps),
        (20.0, fine),
    ] {
        assert!(
            (error.1 - 0.5 / cells).abs() < 0.005,
            "{cells} layers: {error:?}"
        );
    }
}

/// The middle of a 1 m slab after `time` when both faces step from 0 to 1 at the start.
fn middle(time: f64) -> f64 {
    let sum: f64 = (0..200)
        .map(|n| {
            let rate = (2.0 * f64::from(n) + 1.0) * std::f64::consts::PI;
            let sign = if n % 2 == 0 { 1.0 } else { -1.0 };
            4.0 / rate * sign * (-rate * rate * K / RHO_C * time).exp()
        })
        .sum();
    1.0 - sum
}

#[test]
fn the_middle_of_a_slab_held_at_both_faces_follows_the_series_solution() {
    // The problem is linear and symmetric, so each face moves the middle by half of its own step.
    const DURATION: f64 = 2500.0;
    const STEPS: usize = 200;
    for far in [HELD, 300.0] {
        let (mesh, mut input) = bar(20, constant(HELD), DURATION, STEPS);
        input
            .model
            .constraints
            .push(AnalysisConstraint::Thermal(ThermalConstraint {
                constraint_id: "far".into(),
                kind: ThermalConstraintKind::Prescribed {
                    target: boundary(&mesh, "lower_y_max"),
                    value: constant(far),
                },
            }));
        let result = input.execute(&mesh).unwrap();
        for step in [STEPS / 2, STEPS] {
            let time = DURATION * step as f64 / STEPS as f64;
            let expected = START + ((HELD - START) + (far - START)) / 2.0 * middle(time);
            let mut found = 0;
            for (node, kelvin) in mesh.topology.nodes.iter().zip(snapshot(&result, step)) {
                if (node.coordinates_m.canonical_values()[1] - 0.5).abs() < 1.0e-12 {
                    found += 1;
                    assert!(
                        (kelvin - expected).abs() < 0.06,
                        "{kelvin} K, {expected} K expected at {time} s"
                    );
                }
            }
            assert!(found > 0);
        }
    }
}

#[test]
fn a_declared_start_at_the_reference_temperature_changes_no_digit() {
    let (mesh, mut declared) = bar(8, constant(HELD), 1250.0, 10);
    let InitialCondition::Temperature(start) = &mut declared.model.initial_conditions[0] else {
        panic!("a start temperature");
    };
    start.value = InitialValue::Uniform(Temperature::new(293.15));
    let mut plain = declared.clone();
    plain.model.initial_conditions.clear();
    let declared = declared.execute(&mesh).unwrap();
    let plain = plain.execute(&mesh).unwrap();
    assert_eq!(
        declared.initial_state.authored_node_count,
        mesh.topology.nodes.len()
    );
    assert_eq!(plain.initial_state.authored_node_count, 0);
    assert_eq!(declared.temperature_snapshots, plain.temperature_snapshots);
    assert_eq!(declared.heat_flux_snapshots, plain.heat_flux_snapshots);
    assert_eq!(declared.energy_balances, plain.energy_balances);
}

#[test]
fn two_different_held_temperatures_on_one_face_still_stop_the_run() {
    let (mesh, mut input) = bar(4, constant(HELD), 100.0, 4);
    let mut second = input.model.constraints[0].clone();
    let AnalysisConstraint::Thermal(constraint) = &mut second else {
        panic!("a prescribed temperature");
    };
    constraint.constraint_id = "second".into();
    let ThermalConstraintKind::Prescribed { value, .. } = &mut constraint.kind else {
        panic!("a prescribed temperature");
    };
    *value = constant(START);
    input.model.constraints.push(second);
    let error = input.execute(&mesh).unwrap_err().to_string();
    assert!(
        error.contains("thermal constraints prescribe conflicting temperatures"),
        "{error}"
    );
}

#[test]
fn a_bar_held_at_one_end_ends_at_the_held_temperature() {
    // Four diffusion times L²·ρc/k. What is left of the 62.5 K step is
    // 4/π · (1 + π²/4 · 0.1)⁻⁴⁰ = 1.9e-4 of it.
    let (mesh, input) = bar(4, constant(HELD), 5.0e4, 40);
    let result = input.execute(&mesh).unwrap();
    for kelvin in snapshot(&result, 40) {
        assert!((kelvin - HELD).abs() < 0.015, "{kelvin}");
    }
}

#[test]
fn a_held_history_that_starts_away_from_the_initial_condition_acts_from_the_start() {
    let id = SignalId("ramp".into());
    let (mesh, mut input) = bar(4, PrescribedValue::Signal(id.clone()), 100.0, 4);
    input.model.signals = vec![PhysicalSignal::Temperature(Signal {
        signal_id: id,
        shape: SignalShape::Scalar,
        frame: None,
        representation: SignalRepresentation::Tabulated(TabulatedSignal {
            domain: TabulatedSignalDomain::TimeSeconds,
            knots: [(0.0, 300.0), (100.0, 400.0)]
                .into_iter()
                .map(|(time, kelvin)| {
                    SignalKnot::continuous(
                        time,
                        SignalOrdinate::Real(SignalValue::Scalar(Temperature::new(kelvin))),
                    )
                })
                .collect(),
            interpolation: SignalInterpolation::Linear,
            extrapolation: SignalExtrapolation::HoldEndpoint,
        }),
        precision: SignalPrecision::Real64,
        evidence: SignalApproximationEvidence {
            max_absolute_error: None,
            max_relative_error: None,
            derivative_max_absolute_error: None,
            sample_count: 2,
        },
        provenance: SignalProvenance::Authored,
    })];
    let result = input.execute(&mesh).unwrap();
    for step in 0..=4 {
        for (node, kelvin) in mesh.topology.nodes.iter().zip(snapshot(&result, step)) {
            if node.coordinates_m.canonical_values()[1] == 0.0 {
                assert!((kelvin - (300.0 + 25.0 * step as f64)).abs() < 1.0e-9);
            } else if step == 0 {
                assert_eq!(*kelvin, START);
            }
        }
    }
}

#[test]
fn a_steady_step_solves_the_same_from_any_start() {
    let mesh = mesh_with([2, 5, 2]);
    let plain = workload(&mesh, ThermalInterfaceTransfer::Perfect);
    let mut started = continued(
        &plain,
        InitialValue::Uniform(Temperature::new(START)),
        Vec::new(),
    );
    started.model.sequence = plain.model.sequence.clone();
    started.procedure = plain.procedure;
    let expected = plain.execute(&mesh).unwrap();
    let result = started.execute(&mesh).unwrap();
    for (kelvin, expected) in snapshot(&result, 0).iter().zip(snapshot(&expected, 0)) {
        assert!(
            (kelvin - expected).abs() < 1.0e-5,
            "{kelvin} is not {expected}"
        );
    }
}

#[test]
fn a_saved_temperature_starts_the_free_nodes_beside_a_face_held_at_another_value() {
    let mesh = mesh_with([2, 5, 2]);
    let steady = workload(&mesh, ThermalInterfaceTransfer::Perfect);
    let field = saved(&steady, &mesh);
    let start = field.artifact().fields()[0]
        .storage()
        .as_host_f64()
        .unwrap()
        .to_vec();
    let value = InitialValue::FieldArtifact(field.reference().clone());
    let mut input = continued(&steady, value, vec![field]);
    let AnalysisConstraint::Thermal(ThermalConstraint {
        kind: ThermalConstraintKind::Prescribed { value, .. },
        ..
    }) = &mut input.model.constraints[0]
    else {
        panic!("a prescribed temperature");
    };
    *value = constant(HOT + 20.0);
    let result = input.execute(&mesh).unwrap();
    let mut held = 0;
    for ((node, kelvin), start) in mesh
        .topology
        .nodes
        .iter()
        .zip(snapshot(&result, 0))
        .zip(&start)
    {
        let y = node.coordinates_m.canonical_values()[1];
        if y == 0.0 {
            held += 1;
            assert_eq!(*kelvin, HOT + 20.0);
        } else {
            assert_eq!(kelvin, start);
        }
    }
    let evidence = &result.initial_state;
    assert_eq!(evidence.authored_node_count, mesh.topology.nodes.len());
    assert_eq!(evidence.prescribed_node_count, 2 * held);
    assert_eq!(evidence.authored_and_prescribed_node_count, 2 * held);
    assert_eq!(evidence.minimum_temperature_k.canonical_value(), COLD);
    assert_eq!(evidence.maximum_temperature_k.canonical_value(), HOT + 20.0);
}
