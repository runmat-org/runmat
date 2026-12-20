use super::*;
#[test]
fn malformed_resident_aggregate_needs_no_provider_and_unusable_span_never_probes() {
    use runmat_accelerate_api::{
        test_support::TestAllocationOwner, GpuTensorStorage, NumericElementType,
    };
    let allocation = TestAllocationOwner::new()
        .allocate_zeroed(vec![1, 1], NumericElementType::F64, GpuTensorStorage::Real)
        .unwrap();
    assert!(
        crate::builtins::common::gpu_helpers::exact_provider_for_handle(&allocation.handle)
            .is_none()
    );
    let child = Value::GpuTensor(allocation.handle.clone());
    let mut fields = runmat_value::UnboundedStructValueBuilder::new();
    fields.insert("resident_child", child.clone());
    let structure = Value::Struct(fields.finish());
    let cell =
        Value::Cell(runmat_value::CellArray::new_with_shape(vec![child], vec![1, 1]).unwrap());
    for malformed in [structure, cell] {
        assert!(metadata("fminunc", &malformed).is_err());
        assert!(validate("fminunc", &malformed).is_err());
    }
    assert!(
        crate::builtins::common::gpu_helpers::exact_provider_for_handle(&allocation.handle)
            .is_none()
    );

    let tiny = DerivativeScaling {
        relative: Some(AxisScale::Scalar(1e-300)),
        typical: AxisScale::Scalar(1e-300),
        typical_explicit: true,
        absolute: Default::default(),
    };
    assert_eq!(tiny.magnitude("fminunc", 0.0, 0, true).unwrap(), 0.0);
    let adjacent = tiny.unbounded("fminunc", 0.0, 0, true).unwrap();
    assert_eq!(adjacent.first, 0.0f64.next_up());
    assert_eq!(adjacent.second, Some(0.0f64.next_down()));
    let identity = |x: f64| x;
    assert_eq!(
        (identity(adjacent.first) - identity(adjacent.second.unwrap()))
            / (adjacent.first - adjacent.second.unwrap()),
        1.0
    );

    let huge = DerivativeScaling {
        relative: Some(AxisScale::Scalar(f64::MAX)),
        typical: AxisScale::Scalar(1.0),
        typical_explicit: true,
        absolute: Default::default(),
    };
    assert!((f64::MAX - (-f64::MAX)).is_infinite());
    let mut calls = 0;
    // The linear objective would be misreported as zero gradient if the
    // finite endpoints were divided by their overflowing central span.
    let measured = huge
        .points("fmincon", 0.0, 0, -f64::MAX, f64::MAX, true)
        .map(|points| {
            let points = points.unwrap();
            let mut objective = |x: f64| {
                calls += 1;
                x
            };
            (objective(points.first) - objective(points.second.unwrap()))
                / (points.first - points.second.unwrap())
        });
    assert!(measured.is_err());
    assert_eq!(calls, 0);
    assert!(huge.unbounded("fminunc", 0.0, 0, true).is_err());
}

#[test]
fn scalar_vector_defaults_signed_zero_and_feasible_central_points() {
    let scaling = DerivativeScaling {
        relative: Some(AxisScale::Vector(Arc::from([0.1, 0.2]))),
        typical: AxisScale::Vector(Arc::from([2.0, 3.0])),
        typical_explicit: true,
        absolute: Default::default(),
    };
    scaling.validate_variables("fsolve", 2).unwrap();
    assert!(scaling.validate_variables("fsolve", 3).is_err());
    let mut fields = runmat_value::UnboundedStructValueBuilder::new();
    fields.insert("FinDiffRelStep", Value::Num(0.25));
    fields.insert("TypicalX", Value::Num(2.0));
    let fields = fields.finish();
    let selected = ScalarOptionFields::from_struct(Some(&fields));
    let explicit = DerivativeScaling::from_fields("fsolve", &selected, true).unwrap();
    assert!(explicit.validate_variables("fsolve", 2).is_err());
    assert_eq!(
        explicit.unbounded("fsolve", 0.0, 0, false).unwrap().first,
        0.5
    );
    let mut malformed = runmat_value::UnboundedStructValueBuilder::new();
    malformed.insert("FiniteDifferenceStepSize", Value::from("not numeric"));
    malformed.insert("TypicalX", Value::Num(-1.0));
    let malformed = malformed.finish();
    let fields = ScalarOptionFields::from_struct(Some(&malformed));
    assert!(DerivativeScaling::from_fields("fsolve", &fields, true).is_err());
    assert!(DerivativeScaling::from_fields("fsolve", &fields, false).is_ok());
    let negative = scaling.unbounded("fsolve", -1.0, 0, false).unwrap();
    assert!((negative.first + 1.2).abs() < 1e-14);
    assert!((scaling.unbounded("fsolve", 0.0, 1, false).unwrap().first - 0.6).abs() < 1e-14);
    let bounded = scaling
        .points("fmincon", 1.0, 0, 0.9, 1.05, true)
        .unwrap()
        .unwrap();
    assert_eq!(bounded.first, 1.05);
    assert_eq!(bounded.second, Some(0.9));
    assert!(scaling
        .points("fmincon", 1.0, 0, 1.0, 1.0, true)
        .unwrap()
        .is_none());
    let defaults = DerivativeScaling::default();
    assert_eq!(
        defaults.magnitude("fsolve", 0.0, 0, false).unwrap(),
        f64::EPSILON.sqrt()
    );
    assert_eq!(
        defaults.magnitude("fsolve", 0.0, 0, true).unwrap(),
        f64::EPSILON.cbrt()
    );
    let limited = defaults.clone().with_absolute_steps(1e-4, 1e-3).unwrap();
    assert_eq!(limited.magnitude("fseminf", 0.0, 0, false).unwrap(), 1e-4);
    let capped = scaling.clone().with_absolute_steps(0.0, 0.01).unwrap();
    assert_eq!(capped.magnitude("fseminf", 0.0, 0, false).unwrap(), 0.01);
    assert!(capped.unbounded("fseminf", f64::MAX, 0, false).is_err());
    assert!(defaults.clone().with_absolute_steps(0.1, 0.01).is_err());
    let point = defaults.unbounded("fsolve", f64::MAX, 0, false).unwrap();
    assert!(point.first < f64::MAX);
}
