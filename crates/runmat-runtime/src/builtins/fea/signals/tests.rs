use super::*;
mod current_density;
mod volume_flow;
use crate::builtins::fea::signal_policies::{
    extrapolation_reject, interpolation_linear, point_continuity_right,
};
use futures::executor::block_on;
use runmat_value::CellArray;

#[test]
fn force_signal_is_typed_portable_and_rejects_bad_shape() {
    let components = Value::Tensor(Tensor::new_2d(vec![0.0, -1250.0, 0.0], 1, 3).unwrap());
    let value = block_on(force_constant("tip.force".into(), components)).unwrap();
    let signal = physical_signal_from_value("test", &value).unwrap();
    assert_eq!(
        signal.quantity(),
        runmat_analysis_core::PhysicalQuantityKind::Force
    );
    assert!(matches!(signal.shape(), SignalShape::Vector3));
    assert_eq!(
        crate::execution::value_codec::decode_inline_value(
            &crate::execution::value_codec::encode_inline_value(&value).unwrap()
        )
        .unwrap(),
        value
    );
    assert!(block_on(force_constant(
        "bad".into(),
        Value::Tensor(Tensor::new_2d(vec![1.0, 2.0], 1, 2).unwrap())
    ))
    .is_err());
}

#[test]
fn signal_class_cannot_lie_about_its_quantity() {
    let value = block_on(pressure_constant("pressure".into(), Value::Num(3.0))).unwrap();
    let Value::Object(mut object) = value else {
        unreachable!()
    };
    object = crate::builtins::common::test_support::reclassify_object_unbounded(
        &object,
        FORCE_SIGNAL_CLASS,
    );
    assert!(physical_signal_from_value("test", &Value::Object(object)).is_err());
}

#[test]
fn time_samples_preserve_vector_samples_and_closed_policies() {
    let times = Value::Tensor(Tensor::new_2d(vec![0.0, 0.25], 2, 1).unwrap());
    let values =
        Value::Tensor(Tensor::new_2d(vec![0.0, 10.0, 1.0, 11.0, 2.0, 12.0], 2, 3).unwrap());
    let signal = block_on(time_samples::force_time_samples(
        "pulse".into(),
        times,
        values,
        block_on(interpolation_linear()).unwrap(),
        block_on(extrapolation_reject()).unwrap(),
    ))
    .unwrap();
    let PhysicalSignal::Force(signal) = physical_signal_from_value("test", &signal).unwrap() else {
        panic!("typed class must contain a force signal")
    };
    assert_eq!(signal.evidence.sample_count, 2);
    let SignalRepresentation::Tabulated(table) = signal.representation else {
        panic!("time samples must create a tabulated signal")
    };
    assert_eq!(table.interpolation, SignalInterpolation::Linear);
    assert_eq!(table.extrapolation, SignalExtrapolation::Reject);
    assert_eq!(
        table
            .knots
            .into_iter()
            .map(|knot| knot.value)
            .collect::<Vec<_>>(),
        vec![
            runmat_analysis_core::SignalKnotValue::Continuous(SignalOrdinate::Real(
                SignalValue::Vector3([Force::new(0.0), Force::new(1.0), Force::new(2.0),])
            )),
            runmat_analysis_core::SignalKnotValue::Continuous(SignalOrdinate::Real(
                SignalValue::Vector3([Force::new(10.0), Force::new(11.0), Force::new(12.0),])
            )),
        ]
    );
}

#[test]
fn time_samples_reject_unsorted_axes_and_mismatched_values() {
    let interpolation = block_on(interpolation_linear()).unwrap();
    let extrapolation = block_on(extrapolation_reject()).unwrap();
    let unsorted = Value::Tensor(Tensor::new_2d(vec![0.0, 0.5, 0.25], 3, 1).unwrap());
    let values = Value::Tensor(Tensor::new_2d(vec![1.0, 2.0, 3.0], 3, 1).unwrap());
    assert!(block_on(time_samples::pressure_time_samples(
        "bad-axis".into(),
        unsorted,
        values,
        interpolation.clone(),
        extrapolation.clone(),
    ))
    .is_err());

    let times = Value::Tensor(Tensor::new_2d(vec![0.0, 0.5], 2, 1).unwrap());
    let values = Value::Tensor(Tensor::new_2d(vec![1.0], 1, 1).unwrap());
    assert!(block_on(time_samples::pressure_time_samples(
        "bad-values".into(),
        times,
        values,
        interpolation,
        extrapolation,
    ))
    .is_err());
}

#[test]
fn time_knots_author_a_typed_jump_without_losing_its_sides() {
    let scalar = |value| Value::Num(value);
    let first = block_on(knots::continuous(scalar(0.0), scalar(273.0))).unwrap();
    let jump = block_on(knots::jump(
        scalar(0.5),
        scalar(273.0),
        scalar(373.0),
        block_on(point_continuity_right()).unwrap(),
    ))
    .unwrap();
    let last = block_on(knots::continuous(scalar(1.0), scalar(373.0))).unwrap();
    let knots = Value::Cell(CellArray::new(vec![first, jump, last], 3, 1).unwrap());
    let value = block_on(knots::temperature(
        "thermal.step".into(),
        knots,
        block_on(interpolation_linear()).unwrap(),
        block_on(extrapolation_reject()).unwrap(),
    ))
    .unwrap();
    let PhysicalSignal::Temperature(signal) = physical_signal_from_value("test", &value).unwrap()
    else {
        panic!("typed class must contain a temperature signal")
    };
    let SignalRepresentation::Tabulated(table) = signal.representation else {
        panic!("time knots must create a tabulated signal")
    };
    assert!(matches!(
        &table.knots[1].value,
        runmat_analysis_core::SignalKnotValue::Jump {
            left_limit: SignalOrdinate::Real(SignalValue::Scalar(left)),
            right_limit: SignalOrdinate::Real(SignalValue::Scalar(right)),
            continuity: runmat_analysis_core::SignalPointContinuity::Right,
        } if left.canonical_value() == 273.0 && right.canonical_value() == 373.0
    ));
}

#[test]
fn time_knots_reject_endpoint_jumps_and_mixed_shapes() {
    let scalar = |value| Value::Num(value);
    let jump = block_on(knots::jump(
        scalar(0.0),
        scalar(0.0),
        scalar(1.0),
        block_on(point_continuity_right()).unwrap(),
    ))
    .unwrap();
    let last = block_on(knots::continuous(scalar(1.0), scalar(1.0))).unwrap();
    let endpoint_jump = Value::Cell(CellArray::new(vec![jump, last], 1, 2).unwrap());
    assert!(block_on(knots::temperature(
        "bad.endpoint".into(),
        endpoint_jump,
        block_on(interpolation_linear()).unwrap(),
        block_on(extrapolation_reject()).unwrap(),
    ))
    .is_err());

    let first = block_on(knots::continuous(scalar(0.0), scalar(0.0))).unwrap();
    let vector = block_on(knots::continuous(
        scalar(1.0),
        Value::Tensor(Tensor::new_2d(vec![1.0, 2.0, 3.0], 1, 3).unwrap()),
    ))
    .unwrap();
    let mixed = Value::Cell(CellArray::new(vec![first, vector], 1, 2).unwrap());
    assert!(block_on(knots::temperature(
        "bad.shape".into(),
        mixed,
        block_on(interpolation_linear()).unwrap(),
        block_on(extrapolation_reject()).unwrap(),
    ))
    .is_err());
}
