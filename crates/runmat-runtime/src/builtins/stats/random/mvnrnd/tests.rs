use super::*;
use crate::builtins::common::random;
use futures::executor::block_on;
use runmat_value::IntegerStorage;

fn reset_rng() -> impl Drop {
    let guard = random::test_guard();
    random::reset_rng();
    guard
}

fn tensor(data: Vec<f64>, shape: Vec<usize>) -> Value {
    Value::Tensor(Tensor::new(data, shape).unwrap())
}

fn poisoned_int_tensor(storage: IntegerStorage, shape: Vec<usize>, _poison: f64) -> Tensor {
    Tensor::new_integer(storage, shape).expect("integer tensor")
}

fn cleared_int_tensor(storage: IntegerStorage, shape: Vec<usize>) -> Tensor {
    Tensor::new_integer(storage, shape).expect("integer tensor")
}

#[test]
fn mvnrnd_vector_mean_single_covariance_with_n() {
    let _guard = reset_rng();
    let out = block_on(mvnrnd_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![
            tensor(vec![1.0, 2.0], vec![1, 2]),
            tensor(vec![4.0, 0.0, 0.0, 9.0], vec![2, 2]),
            Value::Num(5.0),
        ]),
    ))
    .expect("mvnrnd");
    match out {
        Value::Tensor(t) => {
            assert_eq!(t.shape(), &[5, 2]);
            assert!(t.materialize_f64().iter().all(|value| value.is_finite()));
        }
        other => panic!("expected tensor, got {other:?}"),
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn mvnrnd_preserves_rank_zero_scalar_and_rank_one_mean_geometry() {
    let _guard = reset_rng();

    let scalar = block_on(mvnrnd_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![
            tensor(vec![0.0], Vec::new()),
            tensor(vec![1.0], Vec::new()),
        ]),
    ))
    .expect("rank-zero univariate distribution");
    assert!(matches!(scalar, Value::Num(value) if value.is_finite()));

    let vector = block_on(mvnrnd_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![
            tensor(vec![0.0, 1.0], vec![2]),
            tensor(vec![1.0, 0.0, 0.0, 1.0], vec![2, 2]),
        ]),
    ))
    .expect("rank-one mean vector");
    let Value::Tensor(vector) = vector else {
        panic!("rank-one multivariate output");
    };
    assert_eq!(vector.shape(), &[1, 2]);
}

#[test]
fn mvnrnd_identity_covariance_uses_column_major_normal_stream() {
    let _guard = reset_rng();
    let out = block_on(mvnrnd_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![
            tensor(vec![0.0, 0.0], vec![1, 2]),
            tensor(vec![1.0, 0.0, 0.0, 1.0], vec![2, 2]),
            Value::Num(3.0),
        ]),
    ))
    .expect("mvnrnd");
    let expected = random::expected_normal_scaled_sequence(0.0, 1.0, 6);
    match out {
        Value::Tensor(t) => assert_eq!(t.materialize_f64(), expected),
        other => panic!("expected tensor, got {other:?}"),
    }
}

#[test]
fn mvnrnd_matrix_means_reuse_single_covariance() {
    let _guard = reset_rng();
    let out = block_on(mvnrnd_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![
            tensor(vec![1.0, 10.0, 2.0, 20.0, 3.0, 30.0], vec![3, 2]),
            tensor(vec![1.0, 0.25, 0.25, 1.0], vec![2, 2]),
        ]),
    ))
    .expect("mvnrnd");
    match out {
        Value::Tensor(t) => assert_eq!(t.shape(), &[3, 2]),
        other => panic!("expected tensor, got {other:?}"),
    }
}

#[test]
fn mvnrnd_column_mu_is_multiple_univariate_means() {
    let _guard = reset_rng();
    let out = block_on(mvnrnd_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![
            tensor(vec![1.0, 10.0, 100.0], vec![3, 1]),
            Value::Num(4.0),
        ]),
    ))
    .expect("mvnrnd");
    match out {
        Value::Tensor(t) => assert_eq!(t.shape(), &[3, 1]),
        other => panic!("expected tensor, got {other:?}"),
    }
}

#[test]
fn mvnrnd_accepts_covariance_pages() {
    let _guard = reset_rng();
    let sigma = tensor(
        vec![
            1.0, 0.0, 0.0, 1.0, //
            4.0, 0.0, 0.0, 9.0,
        ],
        vec![2, 2, 2],
    );
    let out = block_on(mvnrnd_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![
            tensor(vec![0.0, 10.0, 0.0, 20.0], vec![2, 2]),
            sigma,
        ]),
    ))
    .expect("mvnrnd");
    match out {
        Value::Tensor(t) => assert_eq!(t.shape(), &[2, 2]),
        other => panic!("expected tensor, got {other:?}"),
    }
}

#[test]
fn mvnrnd_accepts_diagonal_covariance_vector_and_pages() {
    let _guard = reset_rng();
    let out = block_on(mvnrnd_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![
            tensor(vec![0.0, 10.0, 0.0, 20.0], vec![2, 2]),
            tensor(vec![1.0, 4.0, 9.0, 16.0], vec![1, 2, 2]),
        ]),
    ))
    .expect("mvnrnd");
    match out {
        Value::Tensor(t) => assert_eq!(t.shape(), &[2, 2]),
        other => panic!("expected tensor, got {other:?}"),
    }
}

#[test]
fn mvnrnd_accepts_semidefinite_covariance() {
    let _guard = reset_rng();
    let out = block_on(mvnrnd_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![
            tensor(vec![0.0, 0.0], vec![1, 2]),
            tensor(vec![1.0, 1.0, 1.0, 1.0], vec![2, 2]),
            Value::Num(3.0),
        ]),
    ))
    .expect("mvnrnd");
    match out {
        Value::Tensor(t) => {
            assert_eq!(t.shape(), &[3, 2]);
            for row in 0..3 {
                assert!((t.materialize_f64()[row] - t.materialize_f64()[3 + row]).abs() < 1.0e-10);
            }
        }
        other => panic!("expected tensor, got {other:?}"),
    }
}

#[test]
fn mvnrnd_rejects_bad_covariance() {
    let err = block_on(mvnrnd_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![
            tensor(vec![0.0, 0.0], vec![1, 2]),
            tensor(vec![1.0, 2.0, 3.0, 1.0], vec![2, 2]),
        ]),
    ))
    .expect_err("non-symmetric covariance should fail");
    assert_eq!(err.identifier(), ERROR_INVALID_ARGUMENT.identifier);
}

#[test]
fn mvnrnd_rejects_n_with_matrix_mu() {
    let err = block_on(mvnrnd_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![
            tensor(vec![0.0, 0.0, 1.0, 1.0], vec![2, 2]),
            tensor(vec![1.0, 0.0, 0.0, 1.0], vec![2, 2]),
            Value::Num(2.0),
        ]),
    ))
    .expect_err("n with matrix mu should fail");
    assert_eq!(err.identifier(), ERROR_INVALID_ARGUMENT.identifier);
}

#[test]
fn mvnrnd_rejects_zero_n() {
    let err = block_on(mvnrnd_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Num(0.0),
            Value::Num(1.0),
            Value::Num(0.0),
        ]),
    ))
    .expect_err("zero n should fail");
    assert_eq!(err.identifier(), ERROR_INVALID_ARGUMENT.identifier);
}

#[test]
fn mvnrnd_typed_count_is_exact_and_lossy_f64_is_rejected() {
    assert_eq!(
        block_on(parse_n(&Value::Int(runmat_value::IntValue::U16(3)))).unwrap(),
        3
    );
    for value in [
        Value::Int(runmat_value::IntValue::I8(-1)),
        Value::Num(1.5),
        Value::Num(usize::MAX as f64 + 1.0),
    ] {
        assert!(block_on(parse_n(&value)).is_err());
    }
}

#[test]
fn mvnrnd_parsers_read_typed_integer_tensor_storage_exactly() {
    let n = cleared_int_tensor(IntegerStorage::U16(vec![4]), vec![1, 1]);
    assert_eq!(block_on(parse_n(&Value::Tensor(n))).unwrap(), 4);

    let mu = poisoned_int_tensor(IntegerStorage::I16(vec![1, 2, 3, 4]), vec![2, 2], f64::NAN);
    assert_eq!(
        parse_means(&mu).unwrap(),
        vec![vec![1.0, 3.0], vec![2.0, 4.0]]
    );

    let sigma = poisoned_int_tensor(IntegerStorage::U16(vec![4, 0, 0, 9]), vec![2, 2], f64::NAN);
    let covariances = parse_covariances(&sigma, 2).unwrap();
    assert_eq!(covariances.len(), 1);
    assert_eq!(covariances[0][(0, 0)], 4.0);
    assert_eq!(covariances[0][(1, 1)], 9.0);
    assert_eq!(covariances[0][(0, 1)], 0.0);
    assert_eq!(covariances[0][(1, 0)], 0.0);
}

#[test]
fn mvnrnd_integer_roles_gate_and_wide_distribution_values_reject() {
    {
        let _strict = crate::compatibility::push_runmat_extensions_enabled(false);
        let error = block_on(mvnrnd_builtin(
            crate::builtins::common::test_support::builtin_arguments(vec![
                Value::Int(runmat_value::IntValue::I16(0)),
                Value::Num(1.0),
            ]),
        ))
        .expect_err("integer mu must gate");
        assert_eq!(
            error.identifier(),
            Some("RunMat:compatibility:MvnrndIntegerMuExtension")
        );
    }
    let _extensions = crate::compatibility::push_runmat_extensions_enabled(true);
    let wide = Value::Tensor(
        Tensor::new_integer(IntegerStorage::U64(vec![(1_u64 << 53) + 1]), vec![1, 1]).unwrap(),
    );
    let error = block_on(mvnrnd_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![wide, Value::Num(1.0)]),
    ))
    .expect_err("wide integer mu must reject");
    assert!(error.message.contains("exactly representable"));
}

#[test]
fn mvnrnd_single_distribution_input_selects_single_output() {
    let _guard = reset_rng();
    let mu = Value::Tensor(Tensor::from_f32(vec![0.0], vec![1, 1]).unwrap());
    let out = block_on(mvnrnd_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![mu, Value::Num(1.0)]),
    ))
    .unwrap();
    let Value::Tensor(out) = out else {
        panic!("expected single tensor output");
    };
    assert_eq!(out.numeric_dtype(), NumericDType::F32);
}

#[test]
#[cfg(feature = "wgpu")]
fn mvnrnd_wgpu_integer_fallback_preserves_class_and_explicit_intent() {
    let _guard = reset_rng();
    let _extensions = crate::compatibility::push_runmat_extensions_enabled(true);
    let provider = runmat_accelerate::backend::wgpu::provider::register_wgpu_provider(
        runmat_accelerate::backend::wgpu::provider::WgpuProviderOptions::default(),
    )
    .expect("wgpu provider");
    let mu = Tensor::new_integer(IntegerStorage::I16(vec![0, 0]), vec![1, 2]).unwrap();
    let handle = gpu_helpers::upload_tensor(provider, &mu).expect("integer upload");
    let sigma = Value::Tensor(Tensor::new(vec![1.0, 0.0, 0.0, 1.0], vec![2, 2]).unwrap());
    let out = block_on(mvnrnd_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::GpuTensor(handle.clone()),
            sigma.clone(),
            Value::Num(2.0),
        ]),
    ))
    .expect("mvnrnd");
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
    let out = block_on(mvnrnd_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::GpuTensor(handle),
            sigma,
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
