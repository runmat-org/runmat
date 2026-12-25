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

fn integer_tensor(storage: IntegerStorage, shape: Vec<usize>) -> Tensor {
    Tensor::new_integer(storage, shape).expect("integer tensor")
}

#[test]
fn trnd_scalar_is_deterministic_and_finite() {
    let _guard = random::test_guard();
    let _guard = reset();
    let result = block_on(trnd_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![Value::Num(10.0)]),
    ))
    .expect("trnd");
    match result {
        Value::Num(value) => assert!(value.is_finite()),
        other => panic!("expected scalar, got {other:?}"),
    }
}

#[test]
fn trnd_accepts_size_forms() {
    let _guard = random::test_guard();
    let _guard = reset();
    let out = block_on(trnd_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Num(5.0),
            Value::Num(3.0),
            Value::Num(4.0),
        ]),
    ))
    .expect("trnd");
    match out {
        Value::Tensor(tensor) => assert_eq!(tensor.shape(), &[3, 4]),
        other => panic!("expected tensor, got {other:?}"),
    }

    let size = Tensor::new(vec![2.0, 3.0], vec![1, 2]).unwrap();
    let out = block_on(trnd_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Num(5.0),
            Value::Tensor(size),
        ]),
    ))
    .expect("trnd size vector");
    match out {
        Value::Tensor(tensor) => assert_eq!(tensor.shape(), &[2, 3]),
        other => panic!("expected tensor, got {other:?}"),
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn trnd_normalizes_rank_zero_and_rank_one_nu_shapes() {
    let _guard = random::test_guard();
    let _guard = reset();

    let scalar = block_on(trnd_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![Value::Tensor(
            Tensor::new(vec![5.0], Vec::new()).unwrap(),
        )]),
    ))
    .expect("rank-zero nu");
    assert!(matches!(scalar, Value::Num(value) if value.is_finite()));

    let vector = block_on(trnd_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![Value::Tensor(
            Tensor::new(vec![5.0, 6.0], vec![2]).unwrap(),
        )]),
    ))
    .expect("rank-one nu");
    let Value::Tensor(vector) = vector else {
        panic!("rank-one output");
    };
    assert_eq!(vector.shape(), &[2, 1]);
}

#[test]
fn trnd_non_scalar_nu_shape_must_match_requested_shape() {
    let nu = Tensor::new(vec![1.0, 2.0, 3.0], vec![3, 1]).unwrap();
    let out = block_on(trnd_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![Value::Tensor(nu.clone())]),
    ))
    .expect("trnd");
    match out {
        Value::Tensor(tensor) => assert_eq!(tensor.shape(), &[3, 1]),
        other => panic!("expected tensor, got {other:?}"),
    }

    let err = block_on(trnd_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Tensor(nu),
            Value::Num(1.0),
            Value::Num(3.0),
        ]),
    ))
    .expect_err("mismatched shape should fail");
    assert_eq!(err.identifier(), ERROR_INVALID_ARGUMENT.identifier);
}

#[test]
fn trnd_reads_typed_integer_nu_and_size_exactly() {
    let _guard = random::test_guard();
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    reset();
    let nu = integer_tensor(IntegerStorage::U16(vec![5, 6, 7]), vec![3, 1]);
    let out = block_on(trnd_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![Value::Tensor(nu)]),
    ))
    .expect("trnd");
    match out {
        Value::Tensor(tensor) => {
            assert_eq!(tensor.shape(), &[3, 1]);
            assert!(tensor
                .materialize_f64()
                .iter()
                .all(|value| value.is_finite()));
        }
        other => panic!("expected tensor, got {other:?}"),
    }

    let nu = integer_tensor(IntegerStorage::I16(vec![5]), vec![1, 1]);
    let size = integer_tensor(IntegerStorage::U64(vec![2, 3]), vec![1, 2]);
    let out = block_on(trnd_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Tensor(nu),
            Value::Tensor(size),
        ]),
    ))
    .expect("trnd");
    match out {
        Value::Tensor(tensor) => assert_eq!(tensor.shape(), &[2, 3]),
        other => panic!("expected tensor, got {other:?}"),
    }
}

#[test]
fn trnd_typed_integer_arguments_follow_compatibility_mode() {
    let _guard = random::test_guard();
    reset();
    {
        let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
        let error = block_on(trnd_builtin(
            crate::builtins::common::test_support::builtin_arguments(vec![Value::Int(
                runmat_value::IntValue::U16(0),
            )]),
        ))
        .expect_err("invalid typed-integer nu retains ordinary validation");
        assert_eq!(error.identifier(), ERROR_INVALID_ARGUMENT.identifier);

        let error = block_on(trnd_builtin(
            crate::builtins::common::test_support::builtin_arguments(vec![Value::Int(
                runmat_value::IntValue::U16(5),
            )]),
        ))
        .expect_err("MATLAB mode rejects typed-integer degrees of freedom");
        assert_eq!(
            error.identifier(),
            Some("RunMat:compatibility:TrndIntegerDegreesOfFreedomExtension")
        );

        let size = integer_tensor(IntegerStorage::U64(vec![2, 3]), vec![1, 2]);
        let error = block_on(trnd_builtin(
            crate::builtins::common::test_support::builtin_arguments(vec![
                Value::Num(5.0),
                Value::Tensor(size),
            ]),
        ))
        .expect_err("MATLAB mode rejects typed-integer size controls");
        assert_eq!(
            error.identifier(),
            Some("RunMat:compatibility:TrndIntegerSizeExtension")
        );

        let resident_nu = runmat_accelerate_api::test_support::TestAllocationOwner::new()
            .allocate_zeroed(
                vec![1, 1],
                runmat_accelerate_api::NumericElementType::U16,
                runmat_accelerate_api::GpuTensorStorage::Real,
            )
            .expect("genuine unregistered resident fixture")
            .handle;
        let error = block_on(trnd_builtin(
            crate::builtins::common::test_support::builtin_arguments(vec![Value::GpuTensor(
                resident_nu.clone(),
            )]),
        ))
        .expect_err("MATLAB mode rejects resident integer nu before gather");
        assert_eq!(
            error.identifier(),
            Some("RunMat:compatibility:TrndIntegerDegreesOfFreedomExtension")
        );

        let resident_size = runmat_accelerate_api::test_support::TestAllocationOwner::new()
            .allocate_zeroed(
                vec![1, 2],
                runmat_accelerate_api::NumericElementType::U16,
                runmat_accelerate_api::GpuTensorStorage::Real,
            )
            .expect("genuine unregistered resident fixture")
            .handle;
        let error = block_on(trnd_builtin(
            crate::builtins::common::test_support::builtin_arguments(vec![
                Value::Num(5.0),
                Value::GpuTensor(resident_size.clone()),
            ]),
        ))
        .expect_err("MATLAB mode rejects resident integer size before gather");
        assert_eq!(
            error.identifier(),
            Some("RunMat:compatibility:TrndIntegerSizeExtension")
        );
    }
    {
        let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
        let size = integer_tensor(IntegerStorage::U64(vec![2, 3]), vec![1, 2]);
        let out = block_on(trnd_builtin(
            crate::builtins::common::test_support::builtin_arguments(vec![
                Value::Int(runmat_value::IntValue::U16(5)),
                Value::Tensor(size),
            ]),
        ))
        .expect("RunMat mode accepts typed-integer trnd arguments");
        let Value::Tensor(tensor) = out else {
            panic!("expected tensor output");
        };
        assert_eq!(tensor.shape(), &[2, 3]);
    }
}

#[test]
fn trnd_preserves_native_single_output() {
    let _guard = random::test_guard();
    reset();
    let nu = Tensor::from_f32(vec![5.0, 6.0], vec![2, 1]).unwrap();
    let out = block_on(trnd_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![Value::Tensor(nu)]),
    ))
    .expect("single trnd");
    let Value::Tensor(tensor) = out else {
        panic!("expected native-single tensor");
    };
    assert_eq!(tensor.numeric_dtype(), NumericDType::F32);
    assert_eq!(tensor.shape(), &[2, 1]);
    assert!(tensor
        .materialize_f64()
        .iter()
        .all(|value| value.is_finite()));
}

#[test]
fn trnd_gpu_input_returns_resident_output_with_matching_precision() {
    let _guard = random::test_guard();
    reset();
    crate::builtins::common::test_support::with_test_provider(|provider| {
        let nu = Tensor::from_f32(vec![5.0, 6.0], vec![2, 1]).unwrap();
        let input = gpu_helpers::upload_tensor(provider, &nu).expect("upload single parameter");
        let out = block_on(trnd_builtin(
            crate::builtins::common::test_support::builtin_arguments(vec![Value::GpuTensor(input)]),
        ))
        .expect("resident single trnd");
        let Value::GpuTensor(handle) = out else {
            panic!("expected resident GPU output");
        };
        assert_eq!(
            runmat_accelerate_api::handle_precision(&handle),
            Some(ProviderPrecision::F32)
        );
        assert_eq!(handle.shape(), &[2, 1]);
    });
}

#[test]
fn trnd_rejects_nonpositive_degrees_of_freedom() {
    let err = block_on(trnd_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![Value::Num(0.0)]),
    ))
    .expect_err("nonpositive nu should fail");
    assert_eq!(err.identifier(), ERROR_INVALID_ARGUMENT.identifier);
}

#[test]
fn trnd_distribution_has_heavier_tails_than_normal() {
    let _guard = random::test_guard();
    let _guard = reset();
    let n = 20_000;
    let out = block_on(trnd_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Num(3.0),
            Value::Num(n as f64),
            Value::Num(1.0),
        ]),
    ))
    .expect("trnd");
    let data = match out {
        Value::Tensor(tensor) => tensor.materialize_f64(),
        other => panic!("expected tensor, got {other:?}"),
    };
    let mean = data.iter().sum::<f64>() / data.len() as f64;
    let variance = data.iter().map(|value| (value - mean).powi(2)).sum::<f64>() / data.len() as f64;
    assert!(mean.abs() < 0.1, "sample mean {mean}");
    assert!((variance - 3.0).abs() < 0.35, "sample variance {variance}");
}
