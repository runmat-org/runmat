use super::*;
use crate::builtins::common::random;
use futures::executor::block_on;
use runmat_value::IntegerStorage;

fn reset() -> impl Drop {
    let guard = random::test_guard();
    runmat_accelerate_api::clear_provider();
    random::reset_rng();
    guard
}

fn poisoned_int_tensor(storage: IntegerStorage, shape: Vec<usize>) -> Tensor {
    Tensor::new_integer(storage, shape).expect("integer tensor")
}

#[test]
fn normrnd_scalar_deterministic() {
    let _guard = random::test_guard();
    let _guard = reset();
    let result = block_on(normrnd_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Num(0.0),
            Value::Num(1.0),
        ]),
    ))
    .expect("normrnd");
    let expected = random::expected_normal_scaled_sequence(0.0, 1.0, 1)[0];
    match result {
        Value::Num(v) => assert!((v - expected).abs() < 1e-12),
        other => panic!("expected scalar, got {other:?}"),
    }
}

#[test]
fn normrnd_matrix_dims() {
    let _guard = random::test_guard();
    let _guard = reset();
    let args = vec![
        Value::Num(5.0),
        Value::Num(2.0),
        Value::Num(3.0),
        Value::Num(4.0),
    ];
    let result = block_on(normrnd_builtin(
        crate::builtins::common::test_support::builtin_arguments(args),
    ))
    .expect("normrnd");
    match result {
        Value::Tensor(t) => assert_eq!(t.shape(), &[3, 4]),
        other => panic!("expected tensor, got {other:?}"),
    }
}

#[test]
fn normrnd_size_vec() {
    let _guard = random::test_guard();
    let _guard = reset();
    let size = Tensor::new(vec![3.0, 4.0], vec![1, 2]).unwrap();
    let args = vec![Value::Num(0.0), Value::Num(1.0), Value::Tensor(size)];
    let result = block_on(normrnd_builtin(
        crate::builtins::common::test_support::builtin_arguments(args),
    ))
    .expect("normrnd");
    match result {
        Value::Tensor(t) => assert_eq!(t.shape(), &[3, 4]),
        other => panic!("expected tensor, got {other:?}"),
    }
}

#[test]
fn normrnd_reads_typed_integer_parameters_and_size_exactly() {
    let _extensions = crate::compatibility::push_runmat_extensions_enabled(true);
    let _guard = random::test_guard();
    reset();
    let mu = poisoned_int_tensor(IntegerStorage::I16(vec![5]), vec![1, 1]);
    let sigma = poisoned_int_tensor(IntegerStorage::U16(vec![2]), vec![1, 1]);
    let size = poisoned_int_tensor(IntegerStorage::U64(vec![2, 3]), vec![1, 2]);
    let result = block_on(normrnd_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Tensor(mu),
            Value::Tensor(sigma),
            Value::Tensor(size),
        ]),
    ))
    .expect("normrnd");
    match result {
        Value::Tensor(t) => assert_eq!(t.shape(), &[2, 3]),
        other => panic!("expected tensor, got {other:?}"),
    }
}

#[test]
fn normrnd_integer_roles_gate_before_conversion_and_wide_values_reject() {
    let integer = Value::Int(IntValue::I16(0));
    {
        let _strict = crate::compatibility::push_runmat_extensions_enabled(false);
        let error = block_on(normrnd_builtin(
            crate::builtins::common::test_support::builtin_arguments(vec![
                integer.clone(),
                Value::Num(1.0),
            ]),
        ))
        .expect_err("integer mu must gate");
        assert_eq!(
            error.identifier(),
            Some("RunMat:compatibility:NormrndIntegerMuExtension")
        );
    }
    let _extensions = crate::compatibility::push_runmat_extensions_enabled(true);
    let wide = poisoned_int_tensor(IntegerStorage::U64(vec![(1_u64 << 53) + 1]), vec![1, 1]);
    let error = block_on(normrnd_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Tensor(wide),
            Value::Num(1.0),
        ]),
    ))
    .expect_err("wide integer mu must reject");
    assert!(error.message.contains("exactly representable"));
}

#[test]
fn normrnd_single_data_parameter_selects_single_output() {
    let _guard = random::test_guard();
    reset();
    let mu = Value::Tensor(Tensor::from_f32(vec![0.0], vec![1, 1]).unwrap());
    let out = block_on(normrnd_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![
            mu,
            Value::Num(1.0),
            Value::Num(1.0),
            Value::Num(3.0),
        ]),
    ))
    .unwrap();
    let Value::Tensor(out) = out else {
        panic!("expected single tensor output");
    };
    assert_eq!(out.numeric_dtype(), NumericDType::F32);
    assert_eq!(out.shape(), &[1, 3]);
    let expected = random::expected_normal_scaled_sequence(0.0, 1.0, 3);
    assert_eq!(
        out.materialize_f64(),
        expected
            .iter()
            .map(|value| (*value as f32) as f64)
            .collect::<Vec<_>>()
    );
}

#[test]
#[cfg(feature = "wgpu")]
fn normrnd_wgpu_integer_parameter_preserves_class_and_explicit_intent() {
    let _guard = random::test_guard();
    reset();
    let _extensions = crate::compatibility::push_runmat_extensions_enabled(true);
    let provider = runmat_accelerate::backend::wgpu::provider::register_wgpu_provider(
        runmat_accelerate::backend::wgpu::provider::WgpuProviderOptions::default(),
    )
    .expect("wgpu provider");
    let mu = Tensor::new_integer(IntegerStorage::I16(vec![0]), vec![1, 1]).unwrap();
    let handle = gpu_helpers::upload_tensor(provider, &mu).expect("integer upload");
    let out = block_on(normrnd_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::GpuTensor(handle.clone()),
            Value::Num(1.0),
            Value::Num(2.0),
            Value::Num(2.0),
        ]),
    ))
    .expect("normrnd");
    let Value::GpuTensor(out) = out else {
        panic!("expected automatic resident double output");
    };
    let host = crate::builtins::common::test_support::gather(Value::GpuTensor(out))
        .expect("gather automatic output");
    assert_eq!(host.numeric_dtype(), NumericDType::F64);
    assert_eq!(host.shape(), &[2, 2]);
    let handle = handle
        .with_provenance(runmat_accelerate_api::GpuHandleProvenance::Explicit)
        .expect("validated provenance");
    let out = block_on(normrnd_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::GpuTensor(handle),
            Value::Num(1.0),
            Value::Num(2.0),
            Value::Num(2.0),
        ]),
    ))
    .expect("explicit resident double output");
    let Value::GpuTensor(out) = out else {
        panic!("expected explicit resident output");
    };
    assert!(runmat_accelerate_api::handle_is_explicit(&out));
    assert_eq!(
        runmat_accelerate_api::handle_precision(&out),
        Some(runmat_accelerate_api::ProviderPrecision::F64)
    );
}

#[test]
fn normrnd_rejects_negative_sigma() {
    let args = vec![Value::Num(0.0), Value::Num(-1.0)];
    let err = block_on(normrnd_builtin(
        crate::builtins::common::test_support::builtin_arguments(args),
    ))
    .expect_err("negative sigma should error");
    assert_eq!(
        err.identifier(),
        NORMRND_ERROR_SIGMA_MUST_BE_NONNEGATIVE.identifier
    );
}

#[test]
fn normrnd_distribution_mean_and_std() {
    let _guard = random::test_guard();
    let _guard = reset();
    let mu = 5.0_f64;
    let sigma = 2.0_f64;
    let n = 50_000_usize;
    let args = vec![
        Value::Num(mu),
        Value::Num(sigma),
        Value::Num(n as f64),
        Value::Num(1.0),
    ];
    let result = block_on(normrnd_builtin(
        crate::builtins::common::test_support::builtin_arguments(args),
    ))
    .expect("normrnd");
    let data = match result {
        Value::Tensor(t) => t.materialize_f64(),
        other => panic!("expected tensor, got {other:?}"),
    };
    let mean = data.iter().sum::<f64>() / data.len() as f64;
    let variance = data.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / data.len() as f64;
    let std_dev = variance.sqrt();
    assert!(
        (mean - mu).abs() / sigma.max(1.0) < 0.05,
        "sample mean {mean:.4} not within 5% tolerance of mu={mu}"
    );
    assert!(
        (std_dev - sigma).abs() / sigma < 0.05,
        "sample std {std_dev:.4} not within 5% of sigma={sigma}"
    );
}
