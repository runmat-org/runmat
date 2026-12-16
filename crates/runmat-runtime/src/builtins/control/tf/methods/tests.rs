use super::*;
use futures::executor::block_on;
use runmat_value::{IntValue, IntegerStorage, Tensor};

fn model(value: f64) -> Value {
    block_on(super::super::tf_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Num(value),
            Value::Num(1.0),
        ]),
    ))
    .expect("scalar transfer function")
}

fn coefficients(value: &Value, name: &str) -> Vec<f64> {
    let Value::Object(object) = value else {
        panic!("tf object expected")
    };
    let Value::Tensor(tensor) = &object.properties()[name] else {
        panic!("real coefficients expected")
    };
    tensor.materialize_f64().clone()
}

fn assign_numerator(model: Value, numerator: Value) -> crate::execution::RootedValue {
    block_on(crate::object::resolve::store_member(
        model,
        "Numerator".into(),
        numerator,
        None,
        |_, _| {},
    ))
    .expect("public tf coefficient property assignment")
}

#[test]
fn twelve_siso_bindings_preserve_operand_orientation() {
    let a = model(6.0);
    let b = model(2.0);
    let binary = [
        (block_on(tf_plus(a.clone(), b.clone())), 8.0),
        (block_on(tf_minus(a.clone(), b.clone())), 4.0),
        (block_on(tf_times(a.clone(), b.clone())), 12.0),
        (block_on(tf_mtimes(a.clone(), b.clone())), 12.0),
        (block_on(tf_rdivide(a.clone(), b.clone())), 3.0),
        (block_on(tf_mrdivide(a.clone(), b.clone())), 3.0),
        (block_on(tf_ldivide(b.clone(), a.clone())), 3.0),
        (block_on(tf_mldivide(b.clone(), a.clone())), 3.0),
    ];
    for (result, expected) in binary {
        let actual = result.expect("operator result");
        let numerator = coefficients(&actual, "Numerator")[0];
        let denominator = coefficients(&actual, "Denominator")[0];
        assert_eq!(numerator / denominator, expected);
    }
    assert_eq!(
        coefficients(&block_on(tf_uplus(a.clone())).unwrap(), "Numerator"),
        vec![6.0]
    );
    assert_eq!(
        coefficients(&block_on(tf_uminus(a.clone())).unwrap(), "Numerator"),
        vec![-6.0]
    );
    for result in [
        block_on(tf_power(b.clone(), Value::Num(3.0))),
        block_on(tf_mpower(b.clone(), Value::Num(3.0))),
    ] {
        assert_eq!(coefficients(&result.unwrap(), "Numerator"), vec![8.0]);
    }
}

#[test]
fn typed_integer_exponent_is_decoded_without_floating_point() {
    let exact = Value::Tensor(
        Tensor::new_integer(IntegerStorage::U64(vec![9_007_199_254_740_993]), vec![1, 1]).unwrap(),
    );
    assert_eq!(integer_exponent(&exact).unwrap(), 9_007_199_254_740_993);
    let overflow = Value::Tensor(
        Tensor::new_integer(IntegerStorage::U64(vec![u64::MAX]), vec![1, 1]).unwrap(),
    );
    assert_eq!(
        integer_exponent(&overflow).unwrap_err().identifier(),
        Some("RunMat:tf:InvalidExponent")
    );
    assert_eq!(
        integer_exponent(&Value::Num(1.5)).unwrap_err().identifier(),
        Some("RunMat:tf:InvalidExponent")
    );
    assert_eq!(
        integer_exponent(&Value::Int(IntValue::I64(i64::MIN))).unwrap(),
        i64::MIN
    );
    for result in [
        block_on(tf_power(model(-1.0), Value::Int(IntValue::I64(i64::MIN)))),
        block_on(tf_mpower(model(-1.0), Value::Int(IntValue::I64(i64::MIN)))),
    ] {
        let result = result.expect("minimum signed exponent");
        assert_eq!(coefficients(&result, "Numerator"), vec![1.0]);
        assert_eq!(coefficients(&result, "Denominator"), vec![1.0]);
    }
}

#[test]
fn wide_integer_scalar_gain_rounds_at_double_coefficient_boundary() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let gain = Value::Tensor(
        Tensor::new_integer(IntegerStorage::U64(vec![9_007_199_254_740_993]), vec![1, 1]).unwrap(),
    );
    let expected = 9_007_199_254_740_992.0;
    for result in [
        block_on(tf_plus(model(0.0), gain.clone())),
        block_on(tf_plus(gain, model(0.0))),
    ] {
        let result = result.expect("wide scalar gain remains admissible");
        assert_eq!(coefficients(&result, "Numerator"), vec![expected]);
        assert_eq!(coefficients(&result, "Denominator"), vec![1.0]);
    }
}

#[test]
fn mutated_integer_coefficients_keep_constructor_exactness_in_both_orders() {
    let wide = Value::Tensor(
        Tensor::new_integer(IntegerStorage::U64(vec![9_007_199_254_740_993]), vec![1, 1]).unwrap(),
    );
    {
        let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
        let mutated = assign_numerator(model(1.0), wide.clone());
        for result in [
            block_on(tf_plus(mutated.value().clone(), Value::Num(1.0))),
            mutated.with_owned(|mutated| block_on(tf_plus(Value::Num(1.0), mutated))),
        ] {
            let error = result.expect_err("model coefficient cannot round as a scalar gain");
            assert_eq!(error.identifier(), Some("RunMat:tf:InvalidCoefficients"));
        }
        let exact = assign_numerator(
            model(1.0),
            Value::Tensor(
                Tensor::new_integer(IntegerStorage::U64(vec![9_007_199_254_740_992]), vec![1, 1])
                    .unwrap(),
            ),
        );
        assert_eq!(
            coefficients(
                &exact
                    .with_owned(|exact| block_on(tf_plus(exact, Value::Num(0.0))))
                    .unwrap(),
                "Numerator"
            ),
            vec![9_007_199_254_740_992.0],
        );
    }
    let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
    let mutated = assign_numerator(model(1.0), wide);
    let error = mutated
        .with_owned(|mutated| block_on(tf_plus(mutated, Value::Num(1.0))))
        .unwrap_err();
    assert_eq!(
        error.identifier(),
        INTEGER_COEFFICIENT_EXTENSION.error_identifier
    );
}

#[test]
fn unary_and_power_bindings_reject_numeric_receivers() {
    for result in [
        block_on(tf_uplus(Value::Num(2.0))),
        block_on(tf_uminus(Value::Num(2.0))),
        block_on(tf_power(Value::Num(2.0), Value::Num(3.0))),
        block_on(tf_mpower(Value::Num(2.0), Value::Num(3.0))),
    ] {
        assert_eq!(
            result.unwrap_err().identifier(),
            Some("RunMat:tf:InvalidModel")
        );
    }
}

#[test]
fn invalid_host_gain_and_exponent_preflight_before_resident_download() {
    crate::builtins::common::test_support::with_test_provider(|provider| {
        let resident = crate::builtins::common::gpu_helpers::upload_tensor(
            provider,
            &Tensor::new(vec![2.0], vec![1, 1]).unwrap(),
        )
        .unwrap();
        let mut sys = model(2.0);
        let Value::Object(object) = &mut sys else {
            unreachable!()
        };
        object.replace_property_unbounded("Numerator".into(), Value::GpuTensor(resident.clone()));
        provider.reset_telemetry();
        let error = block_on(tf_plus(sys, Value::from("bad"))).unwrap_err();
        assert_eq!(error.identifier(), Some("RunMat:tf:InvalidArgument"));
        assert_eq!(provider.telemetry_snapshot().download_bytes, 0);

        let mut sys = model(2.0);
        let Value::Object(object) = &mut sys else {
            unreachable!()
        };
        object.replace_property_unbounded("Numerator".into(), Value::GpuTensor(resident.clone()));
        provider.reset_telemetry();
        let error = block_on(tf_plus(sys, Value::Num(f64::INFINITY))).unwrap_err();
        assert_eq!(error.identifier(), Some("RunMat:tf:InvalidCoefficients"));
        assert_eq!(provider.telemetry_snapshot().download_bytes, 0);

        let mut sys = model(2.0);
        let Value::Object(object) = &mut sys else {
            unreachable!()
        };
        object.replace_property_unbounded("Numerator".into(), Value::GpuTensor(resident));
        provider.reset_telemetry();
        let error = block_on(tf_power(sys, Value::Num(1.5))).unwrap_err();
        assert_eq!(error.identifier(), Some("RunMat:tf:InvalidExponent"));
        assert_eq!(provider.telemetry_snapshot().download_bytes, 0);
    });
}

#[test]
fn resident_exponent_shape_is_rejected_before_model_download() {
    crate::builtins::common::test_support::with_test_provider(|provider| {
        let numerator = crate::builtins::common::gpu_helpers::upload_tensor(
            provider,
            &Tensor::new(vec![2.0], vec![1, 1]).unwrap(),
        )
        .unwrap();
        let exponent = crate::builtins::common::gpu_helpers::upload_tensor(
            provider,
            &Tensor::new(vec![2.0, 3.0], vec![2, 1]).unwrap(),
        )
        .unwrap();
        let mut sys = model(2.0);
        let Value::Object(object) = &mut sys else {
            unreachable!()
        };
        object.replace_property_unbounded("Numerator".into(), Value::GpuTensor(numerator));
        provider.reset_telemetry();
        for result in [
            block_on(tf_power(sys.clone(), Value::GpuTensor(exponent.clone()))),
            block_on(tf_mpower(sys.clone(), Value::GpuTensor(exponent.clone()))),
        ] {
            let error = result.unwrap_err();
            assert_eq!(error.identifier(), Some("RunMat:tf:InvalidExponent"));
            assert_eq!(provider.telemetry_snapshot().download_bytes, 0);
        }

        let complex = runmat_accelerate_api::test_support::TestAllocationOwner::new()
            .allocate_zeroed(
                vec![1, 1],
                runmat_accelerate_api::NumericElementType::F64,
                runmat_accelerate_api::GpuTensorStorage::ComplexInterleaved,
            )
            .unwrap();
        let error = block_on(tf_power(
            sys.clone(),
            Value::GpuTensor(complex.handle.clone()),
        ))
        .unwrap_err();
        assert_eq!(error.identifier(), Some("RunMat:tf:InvalidExponent"));
        assert_eq!(provider.telemetry_snapshot().download_bytes, 0);
        complex.handle.release().unwrap();

        let valid_exponent = crate::builtins::common::gpu_helpers::upload_tensor(
            provider,
            &Tensor::new(vec![3.0], vec![1, 1]).unwrap(),
        )
        .unwrap();
        provider.reset_telemetry();
        let result = block_on(tf_power(sys, Value::GpuTensor(valid_exponent)))
            .expect("valid resident exponent");
        assert_eq!(coefficients(&result, "Numerator"), vec![8.0]);
        assert_eq!(provider.telemetry_snapshot().download_bytes, 16);
    });
}

#[test]
fn integer_gain_extension_gate_precedes_resident_download() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
    crate::builtins::common::test_support::with_test_provider(|provider| {
        let resident = crate::builtins::common::gpu_helpers::upload_tensor(
            provider,
            &Tensor::new(vec![2.0], vec![1, 1]).unwrap(),
        )
        .unwrap();
        let gain =
            Value::Tensor(Tensor::new_integer(IntegerStorage::U16(vec![3]), vec![1, 1]).unwrap());
        let mut sys = model(2.0);
        let Value::Object(object) = &mut sys else {
            unreachable!()
        };
        object.replace_property_unbounded("Numerator".into(), Value::GpuTensor(resident));
        provider.reset_telemetry();
        let error = block_on(tf_mtimes(sys, gain)).unwrap_err();
        assert_eq!(
            error.identifier(),
            INTEGER_COEFFICIENT_EXTENSION.error_identifier
        );
        assert_eq!(provider.telemetry_snapshot().download_bytes, 0);
    });
}

#[test]
fn admitted_resident_property_is_downloaded_once_by_its_owner() {
    crate::builtins::common::test_support::with_test_provider(|provider| {
        let resident = crate::builtins::common::gpu_helpers::upload_tensor(
            provider,
            &Tensor::new(vec![2.0], vec![1, 1]).unwrap(),
        )
        .unwrap();
        let mut sys = model(2.0);
        let Value::Object(object) = &mut sys else {
            unreachable!()
        };
        object.replace_property_unbounded("Numerator".into(), Value::GpuTensor(resident));
        provider.reset_telemetry();
        let result = block_on(tf_plus(sys, model(3.0))).expect("resident model operand");
        assert_eq!(coefficients(&result, "Numerator"), vec![5.0]);
        assert_eq!(provider.telemetry_snapshot().download_bytes, 8);
    });
}

#[test]
fn unpolled_method_future_has_no_provider_effect() {
    crate::builtins::common::test_support::with_test_provider(|provider| {
        let resident = crate::builtins::common::gpu_helpers::upload_tensor(
            provider,
            &Tensor::new(vec![2.0], vec![1, 1]).unwrap(),
        )
        .unwrap();
        let mut sys = model(2.0);
        let Value::Object(object) = &mut sys else {
            unreachable!()
        };
        object.replace_property_unbounded("Numerator".into(), Value::GpuTensor(resident));
        provider.reset_telemetry();
        drop(tf_mtimes(sys, model(3.0)));
        assert_eq!(provider.telemetry_snapshot().download_bytes, 0);
    });
}
