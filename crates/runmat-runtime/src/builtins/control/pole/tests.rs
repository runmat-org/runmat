use super::*;
use futures::executor::block_on;
use runmat_value::{ObjectInstance, Tensor};

#[test]
fn state_space_preflights_properties_before_resident_download() {
    let a = Tensor::new(vec![-2.0], vec![1, 1]).unwrap();
    crate::builtins::common::test_support::with_test_provider(|provider| {
        let resident = crate::builtins::common::gpu_helpers::upload_tensor(provider, &a)
            .expect("upload state matrix");
        let mut incomplete = ObjectInstance::new(SS_CLASS.to_string());
        incomplete.replace_property_unbounded("A".into(), Value::GpuTensor(resident.clone()));
        provider.reset_telemetry();
        let error = block_on(pole_builtin(Value::Object(incomplete))).expect_err("missing Ts");
        assert_eq!(error.identifier(), Some("RunMat:pole:InvalidModel"));
        assert_eq!(provider.telemetry_snapshot().download_bytes, 0);

        let mut complete = ObjectInstance::new(SS_CLASS.to_string());
        complete.replace_property_unbounded("A".into(), Value::GpuTensor(resident));
        complete.replace_property_unbounded("Ts".into(), Value::Num(0.0));
        provider.reset_telemetry();
        let Value::Tensor(poles) =
            block_on(pole_builtin(Value::Object(complete))).expect("resident A")
        else {
            panic!("expected real poles");
        };
        assert_eq!(poles.shape(), &[1, 1]);
        assert!((poles.materialize_f64()[0] + 2.0).abs() < 1e-8);
        assert!(provider.telemetry_snapshot().download_bytes > 0);
    });
}

#[test]
fn pole_returns_roots_of_denominator() {
    let sys = block_on(crate::call_builtin_async(
        "tf",
        &[
            Value::Num(1.0),
            Value::Tensor(Tensor::new(vec![1.0, 3.0, 2.0], vec![1, 3]).unwrap()),
        ],
    ))
    .expect("tf");
    let Value::Tensor(poles) = sys
        .with_owned(|sys| block_on(pole_builtin(sys)))
        .expect("pole")
    else {
        panic!("expected real poles");
    };
    assert_eq!(poles.shape(), &[2, 1]);
    assert!(poles
        .materialize_f64()
        .iter()
        .any(|p| (*p + 1.0).abs() < 1.0e-8));
    assert!(poles
        .materialize_f64()
        .iter()
        .any(|p| (*p + 2.0).abs() < 1.0e-8));
}

#[test]
fn pole_returns_repeated_roots_of_denominator() {
    let sys = block_on(crate::call_builtin_async(
        "tf",
        &[
            Value::Num(1.0),
            Value::Tensor(Tensor::new(vec![1.0, 2.0, 1.0], vec![1, 3]).unwrap()),
        ],
    ))
    .expect("tf");
    let Value::Tensor(poles) = sys
        .with_owned(|sys| block_on(pole_builtin(sys)))
        .expect("pole")
    else {
        panic!("expected real poles");
    };
    assert_eq!(poles.shape(), &[2, 1]);
    assert!(poles
        .materialize_f64()
        .iter()
        .all(|p| (*p + 1.0).abs() < 1.0e-8));
}

#[test]
fn pole_returns_complex_conjugate_roots() {
    let sys = block_on(crate::call_builtin_async(
        "tf",
        &[
            Value::Num(1.0),
            Value::Tensor(Tensor::new(vec![1.0, 0.0, 1.0], vec![1, 3]).unwrap()),
        ],
    ))
    .expect("tf");
    let Value::ComplexTensor(poles) = sys
        .with_owned(|sys| block_on(pole_builtin(sys)))
        .expect("pole")
    else {
        panic!("expected complex poles");
    };
    assert_eq!(poles.shape(), &[2, 1]);
    assert!(poles
        .materialize_f64()
        .iter()
        .all(|(re, _)| re.abs() < 1.0e-8));
    assert!(poles
        .materialize_f64()
        .iter()
        .any(|(_, im)| (*im - 1.0).abs() < 1.0e-8));
    assert!(poles
        .materialize_f64()
        .iter()
        .any(|(_, im)| (*im + 1.0).abs() < 1.0e-8));
}

#[test]
fn pole_uses_state_matrix_eigenvalues_for_ss() {
    let sys = block_on(crate::call_builtin_async(
        "ss",
        &[
            Value::Tensor(Tensor::new(vec![0.0, -4.0, 1.0, -0.5], vec![2, 2]).unwrap()),
            Value::Tensor(Tensor::new(vec![0.0, 1.0], vec![2, 1]).unwrap()),
            Value::Tensor(Tensor::new(vec![1.0, 0.0], vec![1, 2]).unwrap()),
            Value::Num(0.0),
        ],
    ))
    .expect("ss");
    let Value::ComplexTensor(poles) = sys
        .with_owned(|sys| block_on(pole_builtin(sys)))
        .expect("pole")
    else {
        panic!("expected complex poles");
    };
    assert_eq!(poles.shape(), &[2, 1]);
    assert!(poles
        .materialize_f64()
        .iter()
        .all(|(re, _)| (*re + 0.25).abs() < 1.0e-8));
    assert!(poles
        .materialize_f64()
        .iter()
        .any(|(_, im)| (*im - 1.984313483298443).abs() < 1.0e-8));
    assert!(poles
        .materialize_f64()
        .iter()
        .any(|(_, im)| (*im + 1.984313483298443).abs() < 1.0e-8));
}
