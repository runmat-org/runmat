//! A transient step that starts from a saved temperature beside a joint between two bodies.
use runmat_analysis_core::*;
use runmat_meshing_core::SolverMeshArtifact;

use super::interface_tests::{boundary, mesh_with, workload};
use crate::{
    execution::{InitialFieldBinding, ThermalSolverResultManifest, ThermalWorkload},
    physics::thermal::{history_fields::INTERFACE, qualification::initial::temperature_binding},
    results::field::{
        RecoveredField, RecoveredFieldArtifact, RecoveredFieldArtifactEntry, RecoveredFieldSample,
    },
    ThermalProcedureControl,
};

/// The last temperature `run` publishes, as a start reads it from the saved run.
pub(super) fn saved(run: &ThermalWorkload, mesh: &SolverMeshArtifact) -> InitialFieldBinding {
    let result = run.execute(mesh).unwrap();
    let manifest = ThermalSolverResultManifest::from_result(&result).unwrap();
    let field = |entry: &RecoveredFieldArtifactEntry, snapshots: &[AnalysisField]| {
        RecoveredField::new(
            entry.definition.clone(),
            entry.sample,
            snapshots.last().unwrap().clone(),
        )
        .unwrap()
    };
    let first = field(
        manifest.terminal_temperature().unwrap(),
        &result.temperature_snapshots,
    );
    let binding = temperature_binding(&manifest, first, mesh);
    let Some(entry) = manifest.fields.last().unwrap().get(INTERFACE) else {
        return binding;
    };
    let second = field(entry, &result.interface_temperature_snapshots);
    let side = beside(binding.artifact(), second);
    binding.with_second_side(side).unwrap()
}

/// `field` as another field of the run that saved `artifact`.
fn beside(artifact: &RecoveredFieldArtifact, field: RecoveredField) -> RecoveredFieldArtifact {
    RecoveredFieldArtifact::new(
        artifact.recovery_request,
        artifact.source,
        artifact.topology_digest,
        artifact.entity_counts,
        vec![field],
    )
    .unwrap()
}

/// The binding of a run whose second side is not known.
fn first_side_only(binding: &InitialFieldBinding) -> InitialFieldBinding {
    InitialFieldBinding::new(binding.reference().clone(), binding.artifact().clone()).unwrap()
}

fn host(field: &AnalysisField) -> &[f64] {
    field.as_host_f64().unwrap()
}

/// The conductance joint heated through its lower face, its upper face held at 350 K.
fn heated(mesh: &SolverMeshArtifact) -> ThermalWorkload {
    let mut heated = workload(mesh, conductance());
    heated.model.constraints.remove(0);
    let AnalysisConstraint::Thermal(ThermalConstraint {
        kind: ThermalConstraintKind::Prescribed { value, .. },
        ..
    }) = &mut heated.model.constraints[0]
    else {
        panic!("a prescribed temperature");
    };
    *value = PrescribedValue::Constant(Temperature::new(350.0));
    heated.model.boundaries.push(AnalysisBoundary {
        boundary_id: "heater".into(),
        target: boundary(mesh, "lower_y_min"),
        operator: BoundaryOperator::ThermalHeatFlux {
            value: PrescribedValue::Constant(HeatFlux::new(20_000.0)),
        },
    });
    heated
}

/// `steady` as a transient step of 40 s with unchanged supports, started from `value`.
pub(super) fn continued(
    steady: &ThermalWorkload,
    value: InitialValue<Temperature>,
    fields: Vec<InitialFieldBinding>,
) -> ThermalWorkload {
    let mut transient = steady.clone();
    let mut step = ProcedureStep::thermal_transient("heat");
    step.independent_domain = IndependentDomain::TimeSeconds {
        origin: 0.0,
        start: 0.0,
        end: 40.0,
        interval_count: 4,
    };
    transient.model.sequence = AnalysisSequence::from_steps("continued", vec![step]);
    transient.procedure = ThermalProcedureControl::BackwardEuler { snapshot_count: 5 };
    transient.model.initial_conditions =
        vec![InitialCondition::Temperature(InitialConditionValue {
            initial_condition_id: "start".into(),
            target: InitialConditionTarget::WholeModel,
            frame: CoordinateFrame::Global,
            value,
            applies_before_step_id: "heat".into(),
        })];
    transient.initial_fields = fields;
    transient
}

fn conductance() -> ThermalInterfaceTransfer {
    ThermalInterfaceTransfer::Conductance(HeatTransferCoefficient::new(500.0))
}

#[test]
fn a_saved_temperature_without_the_second_side_does_not_start_a_conductance_joint() {
    let mesh = mesh_with([2, 5, 2]);
    let steady = workload(&mesh, conductance());
    let field = first_side_only(&saved(&steady, &mesh));
    let value = InitialValue::FieldArtifact(field.reference().clone());
    let error = continued(&steady, value, vec![field])
        .execute(&mesh)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains(
            "Initial condition `start` can't use this saved temperature: at the joint with a thermal resistance, the two parts have different temperatures, and the saved field holds only one of them. Run the saved study again with this resistance in it and start from the new result, or start from a `uniform` temperature."
        ),
        "{error}"
    );

    // The way the message gives: a uniform start holds both sides of the joint.
    // Both supports have the temperature of the start, so nothing changes from it.
    let mut resting = steady.clone();
    for constraint in &mut resting.model.constraints {
        let AnalysisConstraint::Thermal(ThermalConstraint {
            kind: ThermalConstraintKind::Prescribed { value, .. },
            ..
        }) = constraint
        else {
            panic!("a prescribed temperature");
        };
        *value = PrescribedValue::Constant(Temperature::new(350.0));
    }
    let value = InitialValue::Uniform(Temperature::new(350.0));
    let result = continued(&resting, value, Vec::new())
        .execute(&mesh)
        .unwrap();
    for field in result
        .temperature_snapshots
        .iter()
        .chain(&result.interface_temperature_snapshots)
    {
        for &kelvin in field.as_host_f64().unwrap() {
            assert!((kelvin - 350.0).abs() < 1.0e-7, "{kelvin}");
        }
    }

    // With a perfect joint the saved steady state is complete, and nothing changes from it.
    let steady = workload(&mesh, ThermalInterfaceTransfer::Perfect);
    let field = saved(&steady, &mesh);
    let start = field.artifact().fields()[0]
        .storage()
        .as_host_f64()
        .unwrap()
        .to_vec();
    let value = InitialValue::FieldArtifact(field.reference().clone());
    let result = continued(&steady, value, vec![field])
        .execute(&mesh)
        .unwrap();
    assert_eq!(result.temperature_snapshots.len(), 5);
    for field in &result.temperature_snapshots {
        for (kelvin, start) in field.as_host_f64().unwrap().iter().zip(&start) {
            assert!((kelvin - start).abs() < 1.0e-6, "{kelvin} from {start}");
        }
    }
}

#[test]
fn a_saved_steady_joint_stays_as_it_was_saved_on_both_sides() {
    let mesh = mesh_with([2, 5, 2]);
    let steady = workload(&mesh, conductance());
    let field = saved(&steady, &mesh);
    let value = InitialValue::FieldArtifact(field.reference().clone());
    let steady_state = steady.execute(&mesh).unwrap();
    let first = host(&steady_state.temperature_snapshots[0]);
    let second = host(&steady_state.interface_temperature_snapshots[0]);
    let jump = first
        .iter()
        .zip(second)
        .map(|(first, second)| (first - second).abs())
        .fold(0.0, f64::max);
    assert!(jump > 1.0, "the joint has a jump of {jump} K");

    // The same study, and one that names the two faces of the joint in the other order.
    let mut swapped = steady.clone();
    let joint = &mut swapped.model.interfaces[0];
    std::mem::swap(&mut joint.primary, &mut joint.secondary);
    for study in [&steady, &swapped] {
        let result = continued(study, value.clone(), vec![field.clone()])
            .execute(&mesh)
            .unwrap();
        for (snapshots, saved) in [
            &result.temperature_snapshots,
            &result.interface_temperature_snapshots,
        ]
        .into_iter()
        .zip([first, second])
        {
            assert_eq!(snapshots.len(), 5);
            for (time, snapshot) in snapshots.iter().enumerate() {
                for (node, (kelvin, start)) in host(snapshot).iter().zip(saved).enumerate() {
                    // Away from the joint both fields hold the same value.
                    if first[node] == second[node] {
                        continue;
                    }
                    if time == 0 {
                        assert_eq!(kelvin, start, "node {node}");
                    }
                    assert!((kelvin - start).abs() < 1.0e-6, "{kelvin} from {start}");
                }
            }
        }
    }
}

#[test]
fn a_joint_continued_from_a_saved_state_equals_the_uninterrupted_run() {
    let mesh = mesh_with([2, 5, 2]);
    let uniform = InitialValue::Uniform(Temperature::new(350.0));
    let first_half = continued(&heated(&mesh), uniform, Vec::new());
    let mut whole = first_half.clone();
    whole.model.sequence.steps[0].independent_domain = IndependentDomain::TimeSeconds {
        origin: 0.0,
        start: 0.0,
        end: 80.0,
        interval_count: 8,
    };
    whole.procedure = ThermalProcedureControl::BackwardEuler { snapshot_count: 9 };
    let whole = whole.execute(&mesh).unwrap();

    let field = saved(&first_half, &mesh);
    let value = InitialValue::FieldArtifact(field.reference().clone());
    let second_half = continued(&heated(&mesh), value, vec![field])
        .execute(&mesh)
        .unwrap();

    let mut difference = 0.0_f64;
    for (whole, half) in [
        (
            &whole.temperature_snapshots,
            &second_half.temperature_snapshots,
        ),
        (
            &whole.interface_temperature_snapshots,
            &second_half.interface_temperature_snapshots,
        ),
    ] {
        assert_eq!((whole.len(), half.len()), (9, 5));
        for (whole, half) in whole[4..].iter().zip(half) {
            for (whole, half) in host(whole).iter().zip(host(half)) {
                difference = difference.max((whole - half).abs());
            }
        }
    }
    let jump = host(&whole.temperature_snapshots[4])
        .iter()
        .zip(host(&whole.interface_temperature_snapshots[4]))
        .map(|(first, second)| (first - second).abs())
        .fold(0.0, f64::max);
    println!("jump at the start {jump} K, largest difference {difference} K");
    assert!(jump > 0.5, "the joint has a jump of {jump} K");
    assert!(difference < 1.0e-9, "largest difference {difference} K");
}

#[test]
fn a_second_side_belongs_to_the_sample_and_run_of_its_temperature() {
    let mesh = mesh_with([2, 5, 2]);
    let steady = workload(&mesh, conductance());
    let whole = saved(&steady, &mesh);
    let bytes = serde_json::to_vec(&whole).unwrap();
    assert_eq!(
        serde_json::from_slice::<InitialFieldBinding>(&bytes).unwrap(),
        whole
    );
    // A start without a joint is written as before.
    let first = first_side_only(&whole);
    let written = serde_json::to_value(&first).unwrap();
    let mut members = written.as_object().unwrap().keys().collect::<Vec<_>>();
    members.sort();
    assert_eq!(members, ["artifact", "reference"]);

    let result = steady.execute(&mesh).unwrap();
    let manifest = ThermalSolverResultManifest::from_result(&result).unwrap();
    let entry = &manifest.fields[0][INTERFACE];
    let side = |sample| {
        RecoveredField::new(
            entry.definition.clone(),
            sample,
            result.interface_temperature_snapshots[0].clone(),
        )
        .unwrap()
    };
    let another = RecoveredFieldSample::TimeSeconds(20.0);
    assert_ne!(entry.sample, another);
    let other_sample = beside(first.artifact(), side(another));
    let error = first.clone().with_second_side(other_sample).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("is not the declared temperature's"),
        "{error}"
    );

    let other_run = saved(&heated(&mesh), &mesh);
    let foreign = beside(other_run.artifact(), side(entry.sample));
    assert_ne!(foreign.source, first.artifact().source);
    let error = first.with_second_side(foreign).unwrap_err();
    assert!(
        error.to_string().contains("comes from another result"),
        "{error}"
    );
}
