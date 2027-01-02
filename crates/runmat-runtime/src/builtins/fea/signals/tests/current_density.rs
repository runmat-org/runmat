use super::*;

/// Regression: current density is a vector quantity in every constructor form.
/// Time samples were once admitted as scalars, unlike the constant and callable forms.
#[test]
fn current_density_time_samples_are_three_component_vectors() {
    let times = Value::Tensor(Tensor::new_2d(vec![0.0, 0.1], 2, 1).unwrap());
    let values = Value::Tensor(Tensor::new_2d(vec![0.0, 0.0, 0.0, 0.0, 0.0, 2.0e6], 2, 3).unwrap());
    let signal = block_on(time_samples::current_density_time_samples(
        "winding".into(),
        times.clone(),
        values,
        block_on(interpolation_linear()).unwrap(),
        block_on(extrapolation_reject()).unwrap(),
    ))
    .unwrap();
    let PhysicalSignal::ElectricCurrentDensity(signal) =
        physical_signal_from_value("test", &signal).unwrap()
    else {
        panic!("expected a current-density signal")
    };
    assert_eq!(signal.shape, SignalShape::Vector3);
    assert_eq!(signal.frame, Some(CoordinateFrame::Global));
    let SignalRepresentation::Tabulated(table) = signal.representation else {
        panic!("time samples must create a tabulated signal")
    };
    assert_eq!(table.knots.len(), 2);

    let scalar_values = Value::Tensor(Tensor::new_2d(vec![0.0, 2.0e6], 2, 1).unwrap());
    assert!(block_on(time_samples::current_density_time_samples(
        "winding".into(),
        times,
        scalar_values,
        block_on(interpolation_linear()).unwrap(),
        block_on(extrapolation_reject()).unwrap(),
    ))
    .is_err());
}

#[test]
fn current_density_knots_preserve_global_components() {
    let build = |start, end| {
        let first = block_on(knots::continuous(Value::Num(0.), start)).unwrap();
        let last = block_on(knots::continuous(Value::Num(0.1), end)).unwrap();
        block_on(knots::current_density(
            "winding".into(),
            Value::Cell(CellArray::new(vec![first, last], 1, 2).unwrap()),
            block_on(interpolation_linear()).unwrap(),
            block_on(extrapolation_reject()).unwrap(),
        ))
    };
    let values = [1.5, -2., 5e6];
    let value = build(
        Value::Tensor(Tensor::new_2d(vec![0.; 3], 1, 3).unwrap()),
        Value::Tensor(Tensor::new_2d(values.to_vec(), 3, 1).unwrap()),
    )
    .unwrap();
    let PhysicalSignal::ElectricCurrentDensity(signal) =
        physical_signal_from_value("test", &value).unwrap()
    else {
        panic!("expected a current-density signal")
    };
    assert_eq!(signal.shape, SignalShape::Vector3);
    assert_eq!(signal.frame, Some(CoordinateFrame::Global));
    let SignalRepresentation::Tabulated(table) = signal.representation else {
        panic!("expected tabulated knots")
    };
    assert_eq!(table.knots.len(), 2);
    assert_eq!(
        table.knots[1].value,
        runmat_analysis_core::SignalKnotValue::Continuous(SignalOrdinate::Real(
            SignalValue::Vector3(values.map(ElectricCurrentDensity::new))
        ))
    );
    assert!(build(Value::Num(0.), Value::Num(5e6)).is_err());
}
