use super::*;
use futures::executor::block_on;
use runmat_value::{IntegerComplexStorage, IntegerStorage};

fn poisoned_integer_tensor(storage: IntegerStorage, shape: Vec<usize>) -> Value {
    let tensor = Tensor::new_integer(storage, shape).expect("integer tensor");
    Value::Tensor(tensor)
}

#[test]
fn tiny_nonzero_coefficients_and_imaginary_parts_survive_model_roundtrip() {
    let tiny = 1.0e-14;
    let model = TfModel::new(
        vec![Complex64::new(0.0, tiny), Complex64::new(tiny, 0.0)],
        vec![Complex64::new(tiny, 0.0), Complex64::new(1.0, 0.0)],
        TfOptions::default(),
    )
    .expect("tiny coefficients are nonzero");
    let Value::Object(object) = model.to_value("feedback").expect("serialize") else {
        panic!("model object")
    };
    let Value::ComplexTensor(numerator) = object.properties().get("Numerator").unwrap() else {
        panic!("complex numerator")
    };
    assert_eq!(numerator.shape(), [1, 2]);
    assert_eq!(
        tensor::complex_tensor_value_complex64(numerator, 0).im,
        tiny
    );
    let restored = TfModel::from_value(Value::Object(object), "feedback").expect("roundtrip");
    assert_eq!(restored.numerator[0].im, tiny);
    assert_eq!(restored.denominator[0].re, tiny);
}

#[test]
fn scaled_polynomial_roots_do_not_treat_tiny_leading_coefficient_as_zero() {
    let scale = 1.0e-14;
    let roots = polynomial_roots(
        &[
            Complex64::new(scale, 0.0),
            Complex64::new(3.0 * scale, 0.0),
            Complex64::new(2.0 * scale, 0.0),
        ],
        "pole",
    )
    .expect("nonzero leading coefficient");
    assert_eq!(roots.len(), 2);
    assert!(roots
        .iter()
        .any(|root| (*root - Complex64::new(-1.0, 0.0)).norm() < 1.0e-9));
    assert!(roots
        .iter()
        .any(|root| (*root - Complex64::new(-2.0, 0.0)).norm() < 1.0e-9));
}

#[test]
fn feedback_reports_its_own_structural_compatibility_errors() {
    let lhs = TfModel::scalar(Complex64::new(1.0, 0.0), TfOptions::default()).unwrap();
    let mut rhs = TfModel::scalar(
        Complex64::new(1.0, 0.0),
        TfOptions {
            variable: "z".into(),
            sample_time: 1.0e-14,
        },
    )
    .unwrap();
    assert_eq!(
        lhs.feedback(&rhs, -1.0).unwrap_err().identifier(),
        Some("RunMat:feedback:UnsupportedModel")
    );
    rhs = TfModel::scalar(
        Complex64::new(1.0, 0.0),
        TfOptions {
            variable: "p".into(),
            sample_time: 0.0,
        },
    )
    .unwrap();
    assert_eq!(
        lhs.feedback(&rhs, -1.0).unwrap_err().identifier(),
        Some("RunMat:feedback:UnsupportedModel")
    );
    rhs = lhs.clone();
    rhs.input_delay = 1.0e-14;
    assert_eq!(
        lhs.feedback(&rhs, -1.0).unwrap_err().identifier(),
        Some("RunMat:feedback:UnsupportedModel")
    );
}

#[test]
fn ss_host_sample_time_is_rejected_before_resident_state_download() {
    crate::builtins::common::test_support::with_test_provider(|provider| {
        let a = Tensor::new(vec![1.0], vec![1, 1]).unwrap();
        let resident = crate::builtins::common::gpu_helpers::upload_tensor(provider, &a).unwrap();
        let mut object = runmat_value::UnboundedObjectBuilder::new(SS_CLASS);
        object.insert("A".into(), Value::GpuTensor(resident));
        object.insert("Ts".into(), Value::String("bad".into()));
        let object = object.finish();
        provider.reset_telemetry();
        let error = block_on(ss_poles_from_object_async(&object, "pole")).expect_err("invalid Ts");
        assert_eq!(error.identifier(), Some("RunMat:pole:InvalidArgument"));
        assert_eq!(provider.telemetry_snapshot().download_bytes, 0);
    });
}

#[test]
fn pole_real_state_rule_precedes_resident_sample_time_download() {
    crate::builtins::common::test_support::with_test_provider(|provider| {
        let ts = Tensor::new(vec![0.0], vec![1, 1]).unwrap();
        let resident = crate::builtins::common::gpu_helpers::upload_tensor(provider, &ts).unwrap();
        let mut object = runmat_value::UnboundedObjectBuilder::new(SS_CLASS);
        object.insert("A".into(), Value::Complex(1.0, 1.0));
        object.insert("Ts".into(), Value::GpuTensor(resident));
        let object = object.finish();
        provider.reset_telemetry();
        let error = block_on(ss_poles_from_object_async(&object, "pole"))
            .expect_err("complex A not supported by pole parser");
        assert_eq!(error.identifier(), Some("RunMat:pole:UnsupportedModel"));
        assert_eq!(provider.telemetry_snapshot().download_bytes, 0);
    });
}

fn poisoned_complex_integer_tensor(
    real: IntegerStorage,
    imag: IntegerStorage,
    shape: Vec<usize>,
) -> Value {
    let storage = IntegerComplexStorage::new(real, imag).expect("complex integer storage");
    let tensor = ComplexTensor::new_integer(storage, shape).expect("complex integer tensor");
    Value::ComplexTensor(tensor)
}

#[test]
fn dc_gain_returns_signed_infinity_for_continuous_integrators() {
    for (numerator, denominator, expected_negative) in [
        (
            vec![Complex64::new(2.0, 0.0)],
            vec![Complex64::new(1.0, 0.0), Complex64::new(0.0, 0.0)],
            false,
        ),
        (
            vec![Complex64::new(-2.0, 0.0)],
            vec![Complex64::new(1.0, 0.0), Complex64::new(0.0, 0.0)],
            true,
        ),
        (
            vec![Complex64::new(2.0, 0.0)],
            vec![Complex64::new(-1.0, 0.0), Complex64::new(0.0, 0.0)],
            true,
        ),
        (
            vec![Complex64::new(2.0, 0.0)],
            vec![
                Complex64::new(1.0, 0.0),
                Complex64::new(0.0, 0.0),
                Complex64::new(0.0, 0.0),
            ],
            false,
        ),
    ] {
        let model = TfModel::new(numerator, denominator, TfOptions::default()).unwrap();
        let gain = model.dc_gain().unwrap();
        assert!(gain.re.is_infinite());
        assert_eq!(gain.re.is_sign_negative(), expected_negative);
        assert_eq!(gain.im, 0.0);
    }
}

#[test]
fn dc_gain_preserves_complex_axis_and_handles_discrete_integrators() {
    let complex_model = TfModel::new(
        vec![Complex64::new(0.0, -3.0)],
        vec![Complex64::new(1.0, 0.0), Complex64::new(0.0, 0.0)],
        TfOptions::default(),
    )
    .unwrap();
    let complex_gain = complex_model.dc_gain().unwrap();
    assert_eq!(complex_gain.re, 0.0);
    assert!(complex_gain.im.is_infinite() && complex_gain.im.is_sign_negative());

    let discrete_model = TfModel::new(
        vec![Complex64::new(4.0, 0.0)],
        vec![Complex64::new(1.0, 0.0), Complex64::new(-1.0, 0.0)],
        TfOptions {
            variable: DEFAULT_DISCRETE_VARIABLE.to_string(),
            sample_time: 0.25,
        },
    )
    .unwrap();
    let discrete_gain = discrete_model.dc_gain().unwrap();
    assert!(discrete_gain.re.is_infinite() && discrete_gain.re.is_sign_positive());
    assert_eq!(discrete_gain.im, 0.0);
}

#[test]
fn complex_infinity_direction_survives_overflowed_components() {
    let finite_overflow = complex_infinity_in_direction(Complex64::new(f64::MAX, -f64::MAX));
    assert!(finite_overflow.re.is_infinite() && finite_overflow.re.is_sign_positive());
    assert!(finite_overflow.im.is_infinite() && finite_overflow.im.is_sign_negative());

    let nonfinite = complex_infinity_in_direction(Complex64::new(f64::INFINITY, -f64::INFINITY));
    assert!(nonfinite.re.is_infinite() && nonfinite.re.is_sign_positive());
    assert!(nonfinite.im.is_infinite() && nonfinite.im.is_sign_negative());

    let axis = complex_infinity_in_direction(Complex64::new(f64::INFINITY, 1.0));
    assert!(axis.re.is_infinite() && axis.re.is_sign_positive());
    assert_eq!(axis.im, 0.0);
}

#[test]
fn dc_gain_keeps_exact_evaluation_point_cancellation_indeterminate() {
    let model = TfModel::new(
        vec![Complex64::new(1.0, 0.0), Complex64::new(0.0, 0.0)],
        vec![Complex64::new(1.0, 0.0), Complex64::new(0.0, 0.0)],
        TfOptions::default(),
    )
    .unwrap();
    let gain = model.dc_gain().unwrap();
    assert!(gain.re.is_nan() && gain.im.is_nan());
}

#[test]
fn scalar_f64_reads_typed_integer_storage_exactly() {
    let value = poisoned_integer_tensor(IntegerStorage::I16(vec![-7]), vec![1, 1]);
    assert_eq!(scalar_f64(&value, "Ts", "tf").expect("scalar"), -7.0);
}

#[test]
fn scalar_complex_reads_typed_integer_storage_exactly() {
    let value = poisoned_integer_tensor(IntegerStorage::U64(vec![42]), vec![1, 1]);
    assert_eq!(
        scalar_complex(&value, "tf").expect("scalar"),
        Complex64::new(42.0, 0.0)
    );
}

#[test]
fn scalar_complex_reads_complex_typed_integer_storage_exactly() {
    let value = poisoned_complex_integer_tensor(
        IntegerStorage::I16(vec![3]),
        IntegerStorage::I16(vec![-4]),
        vec![1, 1],
    );
    assert_eq!(
        scalar_complex(&value, "tf").expect("scalar"),
        Complex64::new(3.0, -4.0)
    );
}

#[test]
fn parse_coefficients_reads_complex_typed_integer_storage_exactly() {
    let value = poisoned_complex_integer_tensor(
        IntegerStorage::I16(vec![1, 3]),
        IntegerStorage::I16(vec![2, -4]),
        vec![1, 2],
    );
    assert_eq!(
        block_on(parse_coefficients("numerator", value, "tf")).expect("coefficients"),
        vec![Complex64::new(1.0, 2.0), Complex64::new(3.0, -4.0)]
    );
}

#[test]
fn coefficients_from_property_reads_complex_typed_integer_storage_exactly() {
    let mut object = runmat_value::UnboundedObjectBuilder::new(TF_CLASS);
    object.insert(
        "Numerator".to_string(),
        poisoned_complex_integer_tensor(
            IntegerStorage::I16(vec![5, 7]),
            IntegerStorage::I16(vec![-6, 8]),
            vec![1, 2],
        ),
    );
    let object = object.finish();

    assert_eq!(
        coefficients_from_property(&object, "Numerator", "tf").expect("coefficients"),
        vec![Complex64::new(5.0, -6.0), Complex64::new(7.0, 8.0)]
    );
}

#[test]
fn ss_state_matrix_property_reads_typed_integer_storage_exactly() {
    let mut object = runmat_value::UnboundedObjectBuilder::new(SS_CLASS);
    object.insert(
        "A".to_string(),
        poisoned_integer_tensor(IntegerStorage::I16(vec![1, 3, 2, 4]), vec![2, 2]),
    );
    let object = object.finish();

    let matrix = ss_state_matrix_property(&object, "A", "pole").expect("state matrix");
    assert_eq!(matrix.shape(), (2, 2));
    assert_eq!(matrix[(0, 0)], Complex64::new(1.0, 0.0));
    assert_eq!(matrix[(1, 0)], Complex64::new(3.0, 0.0));
    assert_eq!(matrix[(0, 1)], Complex64::new(2.0, 0.0));
    assert_eq!(matrix[(1, 1)], Complex64::new(4.0, 0.0));
}
