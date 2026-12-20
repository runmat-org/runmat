use super::*;
use futures::executor::block_on;
use runmat_value::IntegerStorage;

fn tensor(value: Value) -> Tensor {
    match value {
        Value::Tensor(tensor) => tensor,
        other => panic!("expected tensor, got {other:?}"),
    }
}

fn reset_rng() -> impl Drop {
    let guard = random::test_guard();
    random::reset_rng();
    guard
}

fn poisoned_int_tensor(storage: IntegerStorage, shape: Vec<usize>) -> Value {
    let tensor = Tensor::new_integer(storage, shape).expect("integer tensor");
    Value::Tensor(tensor)
}

#[test]
fn basic_design_has_latin_bins_per_column() {
    let _guard = reset_rng();
    let out = block_on(lhsdesign_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Num(6.0),
            Value::Num(3.0),
        ]),
    ))
    .unwrap();
    let tensor = tensor(out);
    assert_eq!(tensor.shape(), &[6, 3]);
    assert!(tensor
        .materialize_f64()
        .iter()
        .all(|value| *value > 0.0 && *value < 1.0));
    for col in 0..3 {
        let mut bins = (0..6)
            .map(|row| (tensor.materialize_f64()[row + col * 6] * 6.0).floor() as usize)
            .collect::<Vec<_>>();
        bins.sort_unstable();
        assert_eq!(bins, vec![0, 1, 2, 3, 4, 5]);
    }
}

#[test]
fn smooth_off_uses_interval_midpoints() {
    let _guard = reset_rng();
    let out = block_on(lhsdesign_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Num(4.0),
            Value::Num(2.0),
            Value::from("Smooth"),
            Value::from("off"),
            Value::from("Criterion"),
            Value::from("none"),
        ]),
    ))
    .unwrap();
    let tensor = tensor(out);
    for value in tensor.materialize_f64() {
        let scaled = value * 4.0;
        assert!((scaled.fract() - 0.5).abs() < 1.0e-12);
    }
}

#[test]
fn criterion_correlation_and_iterations_are_accepted() {
    let _guard = reset_rng();
    let out = block_on(lhsdesign_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Num(8.0),
            Value::Num(3.0),
            Value::from("Criterion"),
            Value::from("correlation"),
            Value::from("Iterations"),
            Value::Num(4.0),
        ]),
    ))
    .unwrap();
    let tensor = tensor(out);
    assert_eq!(tensor.shape(), &[8, 3]);
    for value in tensor.materialize_f64() {
        let scaled = value * 8.0;
        assert!((scaled.fract() - 0.5).abs() < 1.0e-12);
    }
}

#[test]
fn typed_integer_scalar_arguments_are_exact() {
    let _guard = reset_rng();
    let _runmat = crate::compatibility::push_runmat_extensions_enabled(true);
    let out = block_on(lhsdesign_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![
            poisoned_int_tensor(IntegerStorage::U16(vec![4]), vec![1, 1]),
            poisoned_int_tensor(IntegerStorage::U16(vec![2]), vec![1, 1]),
            Value::from("Smooth"),
            poisoned_int_tensor(IntegerStorage::U8(vec![0]), vec![1, 1]),
            Value::from("Criterion"),
            Value::from("correlation"),
            Value::from("Iterations"),
            poisoned_int_tensor(IntegerStorage::U8(vec![2]), vec![1, 1]),
        ]),
    ))
    .expect("lhsdesign");
    let tensor = tensor(out);
    assert_eq!(tensor.shape(), &[4, 2]);
    for value in tensor.materialize_f64() {
        let scaled = value * 4.0;
        assert!((scaled.fract() - 0.5).abs() < 1.0e-12);
    }
}

#[test]
fn smooth_reads_every_integer_storage_variant_not_the_float_mirror() {
    for storage in [
        IntegerStorage::I8(vec![1]),
        IntegerStorage::I16(vec![1]),
        IntegerStorage::I32(vec![1]),
        IntegerStorage::I64(vec![1]),
        IntegerStorage::U8(vec![1]),
        IntegerStorage::U16(vec![1]),
        IntegerStorage::U32(vec![1]),
        IntegerStorage::U64(vec![1]),
    ] {
        assert!(parse_on_off_bool(&poisoned_int_tensor(storage, vec![1, 1]), "Smooth").unwrap());
    }
}

#[test]
fn invalid_options_are_rejected() {
    let err = block_on(lhsdesign_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Num(4.0),
            Value::Num(2.0),
            Value::from("Criterion"),
            Value::from("bad"),
        ]),
    ))
    .unwrap_err();
    assert_eq!(err.identifier(), Some("RunMat:lhsdesign:InvalidArgument"));
}

#[test]
fn invalid_name_value_arity_is_rejected() {
    let err = block_on(lhsdesign_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Num(4.0),
            Value::Num(2.0),
            Value::from("Smooth"),
        ]),
    ))
    .unwrap_err();
    assert_eq!(err.identifier(), Some("RunMat:lhsdesign:InvalidArgument"));
}

#[test]
fn excessive_scoring_work_is_rejected() {
    let err = block_on(lhsdesign_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Num(20_000.0),
            Value::Num(8.0),
            Value::from("Iterations"),
            Value::Num(5.0),
        ]),
    ))
    .unwrap_err();
    assert_eq!(err.identifier(), Some("RunMat:lhsdesign:InvalidArgument"));
}

#[test]
fn typed_integer_counts_are_exact_and_lossy_f64_is_rejected() {
    assert_eq!(
        positive_usize(&Value::Int(runmat_value::IntValue::U16(3)), "n").unwrap(),
        3
    );
    assert!(positive_usize(&Value::Int(runmat_value::IntValue::I8(-1)), "n").is_err());
    assert!(positive_usize(&Value::Num(1.5), "n").is_err());
    assert!(positive_usize(&Value::Num(usize::MAX as f64 + 1.0), "n").is_err());
}

#[test]
fn typed_integer_roles_are_independently_gated() {
    let _strict = crate::compatibility::push_runmat_extensions_enabled(false);
    let cases = [
        (
            vec![Value::Int(runmat_value::IntValue::U16(4)), Value::Num(2.0)],
            "RunMat:compatibility:LhsdesignIntegerDimensionExtension",
        ),
        (
            vec![
                Value::Num(4.0),
                Value::Num(2.0),
                Value::from("Iterations"),
                Value::Int(runmat_value::IntValue::U8(2)),
            ],
            "RunMat:compatibility:LhsdesignIntegerIterationsExtension",
        ),
        (
            vec![
                Value::Num(4.0),
                Value::Num(2.0),
                Value::from("Smooth"),
                Value::Int(runmat_value::IntValue::U8(1)),
            ],
            "RunMat:compatibility:LhsdesignIntegerSmoothExtension",
        ),
    ];
    for (args, identifier) in cases {
        let error = block_on(lhsdesign_builtin(
            crate::builtins::common::test_support::builtin_arguments(args),
        ))
        .unwrap_err();
        assert_eq!(error.identifier(), Some(identifier));
    }
}

#[test]
fn typed_integer_counts_use_authoritative_storage_and_platform_bounds() {
    assert_eq!(
        positive_usize(
            &poisoned_int_tensor(IntegerStorage::U64(vec![7]), vec![1, 1]),
            "n",
        )
        .unwrap(),
        7
    );
    let platform_limit = positive_usize(
        &poisoned_int_tensor(IntegerStorage::U64(vec![u64::MAX]), vec![1, 1]),
        "n",
    );
    if usize::BITS == 64 {
        assert_eq!(platform_limit.unwrap(), usize::MAX);
    } else {
        assert!(platform_limit.is_err());
    }
}

#[test]
fn explicit_gpu_fallback_is_gated_but_automatic_residency_is_transparent() {
    use crate::builtins::common::{gpu_helpers, test_support};

    let _guard = reset_rng();
    test_support::with_test_provider(|provider| {
        let count = Tensor::new(vec![4.0], vec![1, 1]).unwrap();
        let explicit = gpu_helpers::upload_tensor(provider, &count).expect("upload");
        let explicit = explicit
            .with_provenance(runmat_accelerate_api::GpuHandleProvenance::Explicit)
            .expect("validated provenance");
        let _strict = crate::compatibility::push_runmat_extensions_enabled(false);
        let error = block_on(lhsdesign_builtin(
            crate::builtins::common::test_support::builtin_arguments(vec![
                Value::GpuTensor(explicit),
                Value::Num(2.0),
            ]),
        ))
        .unwrap_err();
        assert_eq!(
            error.identifier(),
            Some("RunMat:compatibility:LhsdesignExplicitGpuInputExtension")
        );

        let automatic = gpu_helpers::upload_tensor(provider, &count).expect("upload");
        let automatic = automatic
            .with_provenance(runmat_accelerate_api::GpuHandleProvenance::Automatic)
            .expect("validated provenance");
        let output = block_on(lhsdesign_builtin(
            crate::builtins::common::test_support::builtin_arguments(vec![
                Value::GpuTensor(automatic),
                Value::Num(2.0),
            ]),
        ))
        .expect("automatic residency may gather transparently");
        let Value::Tensor(output) = output else {
            panic!("lhsdesign remains a host implementation");
        };
        assert_eq!(output.shape(), &[4, 2]);
    });
}
