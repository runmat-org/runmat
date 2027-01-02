use crate::builtins::common::test_support;
use futures::executor::block_on;
use runmat_builtins::{DEG2RAD_ERROR_INVALID_INPUT, RAD2DEG_ERROR_INVALID_INPUT};
use runmat_value::Value;

#[test]
fn registered_conversions_reject_resident_complex_integers_before_provider_lookup() {
    let _guard = test_support::accel_test_lock();
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    for (builtin, error_descriptor) in [
        ("deg2rad", &DEG2RAD_ERROR_INVALID_INPUT),
        ("rad2deg", &RAD2DEG_ERROR_INVALID_INPUT),
    ] {
        let allocation = runmat_accelerate_api::test_support::TestAllocationOwner::new()
            .allocate_zeroed(
                vec![1, 2],
                runmat_accelerate_api::NumericElementType::U64,
                runmat_accelerate_api::GpuTensorStorage::ComplexInterleaved,
            )
            .unwrap();
        assert!(runmat_accelerate_api::provider().is_none());
        let error = block_on(crate::call_builtin_async(
            builtin,
            &[Value::GpuTensor(allocation.handle.clone())],
        ))
        .unwrap_err();
        assert_eq!(error.identifier(), error_descriptor.identifier);
        assert!(error
            .message()
            .contains("complex numbers with integer types"));
        assert_eq!(allocation.probe.retirements(), 0);
        assert!(allocation.handle.allocation_lease().validate_live().is_ok());
        drop(allocation.handle);
        assert_eq!(allocation.probe.retirements(), 1);
    }
}

#[test]
fn angle_functions_preserve_endpoints_and_handle_large_imaginary_angles() {
    use std::f64::consts::{PI, TAU};
    for (name, x, expected) in [
        ("cot", PI / 4., 1.),
        ("csc", PI / 6., 2.),
        ("sec", PI / 3., 2.),
        ("sech", 0., 1.),
        ("sech", f64::INFINITY, 0.),
        ("coth", f64::NEG_INFINITY, -1.),
        ("cotd", -45., -1.),
        ("cotd", 270., 0.),
        ("wrapToPi", 3. * PI, PI),
        ("wrapToPi", -3. * PI, -PI),
        ("wrapTo2Pi", TAU, TAU),
        ("wrapTo2Pi", -TAU, 0.),
    ] {
        let Value::Num(y) = *block_on(crate::call_builtin_async(name, &[Value::Num(x)])).unwrap()
        else {
            panic!()
        };
        assert!((y - expected).abs() < 1e-12);
    }
    let z = block_on(crate::call_builtin_async(
        "cot",
        &[Value::Complex(0., 800.)],
    ))
    .unwrap();
    assert_eq!(z, Value::Complex(0., -1.));
    assert!(block_on(crate::call_builtin_async(
        "wrapToPi",
        &[Value::Complex(1., 1.)]
    ))
    .is_err());
}

#[test]
fn cotd_preserves_neighbors_of_zeros_and_poles() {
    use runmat_value::Tensor;
    let a = 90_f64;
    let b = 180_f64;
    let x = Tensor::new(
        vec![a.next_down(), a, a.next_up(), b.next_down(), b, b.next_up()],
        vec![3, 2],
    )
    .unwrap();
    let y = block_on(crate::call_builtin_async("cotd", &[Value::Tensor(x)])).unwrap();
    let Value::Tensor(y) = &*y else {
        panic!("expected cotd matrix")
    };
    assert_eq!(y.shape(), &[3, 2]);
    let data = y.as_f64_slice().unwrap();
    let delta = (a.next_up() - a).to_radians();
    assert!((data[0] / delta - 1.).abs() < 1e-14 && (data[2] / delta + 1.).abs() < 1e-14);
    assert_eq!(data[1], 0.);
    assert_eq!(data[4], f64::NEG_INFINITY);
    assert!((data[3] * 2. * delta + 1.).abs() < 1e-14 && (data[5] * 2. * delta - 1.).abs() < 1e-14);
}

#[test]
fn reciprocal_angles_keep_float_storage_and_complex_phase() {
    use num_complex::Complex64;
    use runmat_value::{ComplexTensor, IntValue, Tensor};
    let z = Complex64::new(1., -0.75);
    let rad = z * std::f64::consts::PI / 180.;
    for (name, expected, large, limit) in [
        ("sec", z.cos(), (1., 800.), 0.),
        ("sech", z.cosh(), (800., 1.), 0.),
        ("coth", z.tanh(), (-800., 1.), -1.),
        ("cotd", rad.tan(), (45., 80000.), 0.),
    ] {
        let input = ComplexTensor::from_f32(vec![(1., -0.75), large], vec![1, 1, 2]).unwrap();
        let values = block_on(crate::call_builtin_async(
            name,
            &[Value::ComplexTensor(input)],
        ))
        .unwrap();
        let Value::ComplexTensor(values) = &*values else {
            panic!("{name}")
        };
        assert_eq!(values.shape(), &[1, 1, 2]);
        let data = values.as_f32_slice().unwrap();
        let product = Complex64::new(f64::from(data[0].0), f64::from(data[0].1)) * expected;
        assert!((product - 1.).norm() < 1e-6, "{name}");
        assert_eq!(data[1].0, limit, "{name}");
        assert_eq!(data[1].1, if name == "cotd" { -1. } else { 0. }, "{name}");
        let empty = Tensor::from_f32(vec![], vec![2, 0, 3]).unwrap();
        let result = block_on(crate::call_builtin_async(name, &[Value::Tensor(empty)])).unwrap();
        assert!(
            matches!(&*result, Value::Tensor(t) if t.shape()==[2,0,3] && t.as_f32_slice().is_some())
        );
        let result = block_on(crate::call_builtin_async(name, &[Value::Num(f64::NAN)])).unwrap();
        assert!(matches!(&*result, Value::Num(x) if x.is_nan()));
        assert!(block_on(crate::call_builtin_async(
            name,
            &[Value::Int(IntValue::I32(1))]
        ))
        .is_err());
    }
}

#[test]
fn angle_forms_match_registered_calls_for_storage_domain_and_output_count() {
    use runmat_builtins::{builtin_catalog_entry_by_name, infer_catalog_call};
    use runmat_types::{
        CallRequest, DynamicReason, LiteralContext, OutputSelection, RequestedOutputCount,
        ValueFact,
    };
    use runmat_value::{IntValue, SparseTensor, Tensor};

    let sparse = SparseTensor::new(2, 1, vec![0, 1], vec![0], vec![1.]).unwrap();
    for name in [
        "cot",
        "cotd",
        "csc",
        "sec",
        "sech",
        "coth",
        "wrapToPi",
        "wrapTo2Pi",
    ] {
        let entry = builtin_catalog_entry_by_name(name).unwrap();
        let [signature] = entry.descriptor.signatures else {
            panic!("Add cases for every {name} signature");
        };
        assert!(signature.label.contains(name));
        let unknown = CallRequest {
            arguments: vec![ValueFact::unknown(DynamicReason::RuntimeValue)],
            literals: LiteralContext::default(),
            outputs: OutputSelection::new(RequestedOutputCount::One),
        };
        assert!(
            infer_catalog_call(entry, &unknown).diagnostics.is_empty(),
            "{name}"
        );
        for (args, valid) in [
            (vec![], false),
            (vec![Value::Num(1.), Value::Num(2.)], false),
            (vec![Value::Num(1.)], true),
            (
                vec![Value::Tensor(Tensor::new(vec![1.], vec![1, 1]).unwrap())],
                true,
            ),
            (
                vec![Value::Tensor(
                    Tensor::from_f32(vec![1.], vec![1, 1]).unwrap(),
                )],
                true,
            ),
            (
                vec![Value::Tensor(
                    Tensor::from_f32(vec![1., 2.], vec![1, 2]).unwrap(),
                )],
                true,
            ),
            (
                vec![Value::Tensor(Tensor::new(vec![], vec![2, 0, 3]).unwrap())],
                true,
            ),
            (
                vec![Value::Complex(1., 0.5)],
                !matches!(name, "wrapToPi" | "wrapTo2Pi"),
            ),
            (vec![Value::Int(IntValue::I32(1))], false),
            (vec![Value::Bool(true)], false),
            (vec![Value::from("angle")], false),
            (vec![Value::SparseTensor(sparse.clone())], false),
        ] {
            for n in 0..=2 {
                let request = CallRequest {
                    arguments: args.iter().map(crate::value_fact::value_fact).collect(),
                    literals: LiteralContext::default(),
                    outputs: OutputSelection::new(RequestedOutputCount::Exactly(n)),
                };
                let inferred = infer_catalog_call(entry, &request);
                let actual = block_on(crate::call_builtin_sequence_async_with_outputs(
                    name, &args, n,
                ));
                let expected = valid && n <= 1;
                assert_eq!(
                    inferred.diagnostics.is_empty(),
                    expected,
                    "{name} {args:?} {n} {:?}",
                    inferred.diagnostics
                );
                assert_eq!(
                    actual.is_ok(),
                    expected,
                    "{name} {args:?} {n} {:?}",
                    actual.as_ref().err()
                );
                if expected && n == 1 {
                    let result = actual.unwrap();
                    assert_eq!(result.value().len(), 1);
                    let observed =
                        crate::value_fact::value_fact(result.value().iter().next().unwrap());
                    let [output] = inferred.outputs.as_slice() else {
                        panic!("unexpected {name} outputs")
                    };
                    assert_eq!(observed.kind, output.kind, "{name}");
                    assert!(observed.shape.is_proven_equivalent(&output.shape), "{name}");
                    assert_eq!(observed.storage, output.storage, "{name}");
                }
            }
        }
    }
}
