//! A transient step that starts from a saved temperature beside a joint between two bodies.
use runmat_analysis_core::*;
use runmat_meshing_core::SolverMeshArtifact;

use super::interface_tests::{mesh_with, workload};
use crate::{
    execution::{InitialFieldBinding, ThermalSolverResultManifest, ThermalWorkload},
    physics::thermal::qualification::initial::temperature_binding,
    results::field::RecoveredField,
    ThermalProcedureControl,
};

fn saved(steady: &ThermalWorkload, mesh: &SolverMeshArtifact) -> InitialFieldBinding {
    let result = steady.execute(mesh).unwrap();
    let manifest = ThermalSolverResultManifest::from_result(&result).unwrap();
    let entry = manifest.terminal_temperature().unwrap();
    let field = RecoveredField::new(
        entry.definition.clone(),
        entry.sample,
        result.temperature_snapshots[0].clone(),
    )
    .unwrap();
    temperature_binding(&manifest, field, mesh)
}

/// `steady` as a transient step of 40 s with unchanged supports, started from `value`.
fn continued(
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
fn a_saved_temperature_does_not_start_the_second_side_of_a_conductance_joint() {
    let mesh = mesh_with([2, 5, 2]);
    let steady = workload(&mesh, conductance());
    let field = saved(&steady, &mesh);
    let value = InitialValue::FieldArtifact(field.reference().clone());
    let error = continued(&steady, value, vec![field])
        .execute(&mesh)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains(
            "Initial condition `start` can't use this saved temperature yet: at the joint with a thermal resistance, the two parts have different temperatures, and the saved field holds only one of them. Start from a `uniform` temperature instead."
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
