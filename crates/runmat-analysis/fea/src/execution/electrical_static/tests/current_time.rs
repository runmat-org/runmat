use super::*;
use runmat_analysis_core::*;

/// A slab grounded on the left with 6 A entering on the right, read at `time_s`.
fn supplied(time_s: Option<f64>) -> ElectricalStaticWorkload {
    let mut model = model(StaticElectricalEquation::SteadyConduction);
    prescribe(
        &mut model,
        "left".into(),
        RegionTarget::boundary(runmat_meshing_core::fixtures::fixture_face("slab_left")),
        0.0,
    );
    let supply = ExcitationId("supply".into());
    model.signals.push(PhysicalSignal::ElectricCurrent(Signal {
        signal_id: SignalId("supply".into()),
        shape: SignalShape::Scalar,
        frame: None,
        representation: SignalRepresentation::Constant(SignalValue::Scalar(ElectricCurrent::new(
            6.0,
        ))),
        precision: SignalPrecision::Real64,
        provenance: SignalProvenance::Authored,
        evidence: SignalApproximationEvidence {
            max_absolute_error: Some(0.0),
            max_relative_error: Some(0.0),
            derivative_max_absolute_error: None,
            sample_count: 1,
        },
    }));
    model
        .excitations
        .push(ExcitationAction::ElectricCurrent(AnalysisExcitation {
            excitation_id: supply.clone(),
            target: ExcitationTarget::Region(RegionTarget::boundary(
                runmat_meshing_core::fixtures::fixture_face("slab_right"),
            )),
            frame: CoordinateFrame::Global,
            direction: None,
            distribution: ExcitationDistribution::PreserveResultant,
            kinematics: ExcitationKinematics::FixedFrame,
            signal_id: SignalId("supply".into()),
            active_step_ids: vec!["potential".into()],
            combination_group: None,
            projection: ProjectionRequirement {
                preserve_resultant: true,
                preserve_moment: false,
                relative_tolerance: 1e-12,
            },
        }));
    model.excitation_cases.push(ExcitationCase {
        case_id: ExcitationCaseId("supply".into()),
        action_ids: vec![supply],
        activation: ExcitationCaseActivation::Always,
    });
    ElectricalStaticWorkload {
        model,
        step_id: ProcedureStepId("potential".into()),
        relative_residual_target: 1e-11,
        element_temperature_k: None,
        operating_time_s: time_s,
    }
}

#[test]
fn a_current_read_at_one_time_belongs_to_that_time_only() {
    let mesh = mesh(ElementOrder::Tet4, 1);
    let input = supplied(Some(2.0));
    let result = input.execute(&mesh).unwrap();
    let bytes = result.canonical_bytes().unwrap();
    let cold =
        ElectricalStaticSolverResult::from_canonical_bytes_for(&bytes, &input, &mesh).unwrap();
    assert_eq!(cold, result);
    for other in [None, Some(3.0)] {
        assert!(cold.validate_for(&supplied(other), &mesh).is_err());
    }

    // The same current at a time the study does not have.
    let baseline = serde_json::to_value(&result).unwrap();
    let evidence = "/response/charge_sources/projection_evidence/0/sample";
    let sample = baseline.pointer(evidence).unwrap().clone();
    assert_eq!(sample["value"], serde_json::json!(2.0));
    for foreign in [
        serde_json::json!({"domain": "time_seconds", "value": 3.0, "approach": sample["approach"]}),
        serde_json::json!({"domain": "static"}),
    ] {
        let mut value = baseline.clone();
        *value.pointer_mut(evidence).unwrap() = foreign;
        let cold: ElectricalStaticSolverResult = serde_json::from_value(value).unwrap();
        let error = cold.validate_for(&input, &mesh).unwrap_err().to_string();
        assert!(
            error.contains("retained charge source disagrees"),
            "{error}"
        );
    }

    // Conduction has no frequency, and a time is read there, not beside it.
    for foreign in [
        serde_json::json!({"domain": "frequency_hertz", "value": 2.0, "approach": sample["approach"]}),
        serde_json::json!({"domain": "time_seconds", "value": 2.0, "approach": "left_limit"}),
    ] {
        let mut value = baseline.clone();
        *value.pointer_mut(evidence).unwrap() = foreign;
        assert!(serde_json::from_value::<ElectricalStaticSolverResult>(value).is_err());
    }
}
