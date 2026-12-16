use super::*;
use futures::executor::block_on;
use runmat_value::{ObjectInstance, Tensor};

#[test]
fn unrelated_resident_property_is_not_downloaded() {
    let unrelated = Tensor::new(vec![5.0, 6.0], vec![1, 2]).unwrap();
    crate::builtins::common::test_support::with_test_provider(|provider| {
        let resident = crate::builtins::common::gpu_helpers::upload_tensor(provider, &unrelated)
            .expect("upload unrelated property");
        let mut model =
            ObjectInstance::new(crate::builtins::control::tf_model::TF_CLASS.to_string());
        model.replace_property_unbounded("Numerator".into(), Value::Num(2.0));
        model.replace_property_unbounded("Denominator".into(), Value::Num(1.0));
        model.replace_property_unbounded("Ts".into(), Value::Num(0.0));
        model.replace_property_unbounded("InputDelay".into(), Value::Num(0.0));
        model.replace_property_unbounded("OutputDelay".into(), Value::Num(0.0));
        model.replace_property_unbounded("Unrelated".into(), Value::GpuTensor(resident));
        provider.reset_telemetry();
        let Value::Tensor(zeros) =
            block_on(zero_builtin(Value::Object(model))).expect("static gain")
        else {
            panic!("expected real empty column");
        };
        assert_eq!(zeros.shape(), &[0, 1]);
        assert_eq!(provider.telemetry_snapshot().download_bytes, 0);
    });
}

#[test]
fn zero_returns_roots_of_numerator() {
    let sys = block_on(crate::call_builtin_async(
        "tf",
        &[
            Value::Tensor(Tensor::new(vec![1.0, 3.0, 2.0], vec![1, 3]).unwrap()),
            Value::Tensor(Tensor::new(vec![1.0, 4.0], vec![1, 2]).unwrap()),
        ],
    ))
    .expect("tf");
    let Value::Tensor(zeros) = sys
        .with_owned(|sys| block_on(zero_builtin(sys)))
        .expect("zero")
    else {
        panic!("expected real zeros");
    };
    assert_eq!(zeros.shape(), &[2, 1]);
    assert!(zeros
        .materialize_f64()
        .iter()
        .any(|z| (*z + 1.0).abs() < 1.0e-8));
    assert!(zeros
        .materialize_f64()
        .iter()
        .any(|z| (*z + 2.0).abs() < 1.0e-8));
}

#[test]
fn zero_returns_complex_conjugate_roots() {
    let sys = block_on(crate::call_builtin_async(
        "tf",
        &[
            Value::Tensor(Tensor::new(vec![1.0, 0.0, 1.0], vec![1, 3]).unwrap()),
            Value::Tensor(Tensor::new(vec![1.0, 1.0], vec![1, 2]).unwrap()),
        ],
    ))
    .expect("tf");
    let Value::ComplexTensor(zeros) = sys
        .with_owned(|sys| block_on(zero_builtin(sys)))
        .expect("zero")
    else {
        panic!("expected complex zeros");
    };
    assert_eq!(zeros.shape(), &[2, 1]);
    assert!(zeros
        .materialize_f64()
        .iter()
        .all(|(re, _)| re.abs() < 1.0e-8));
    assert!(zeros
        .materialize_f64()
        .iter()
        .any(|(_, im)| (*im - 1.0).abs() < 1.0e-8));
    assert!(zeros
        .materialize_f64()
        .iter()
        .any(|(_, im)| (*im + 1.0).abs() < 1.0e-8));
}

#[test]
fn zero_static_gain_returns_empty_column() {
    let sys = block_on(crate::call_builtin_async(
        "tf",
        &[Value::Num(5.0), Value::Num(2.0)],
    ))
    .expect("tf");
    let Value::Tensor(zeros) = sys
        .with_owned(|sys| block_on(zero_builtin(sys)))
        .expect("zero")
    else {
        panic!("expected real empty column");
    };
    assert_eq!(zeros.shape(), &[0, 1]);
    assert!(zeros.materialize_f64().is_empty());
}
