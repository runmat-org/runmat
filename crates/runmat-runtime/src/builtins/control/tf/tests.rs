use super::methods::*;
use super::*;
use futures::executor::block_on;
use runmat_builtins::{TF_DESCRIPTOR, TF_ERROR_INVALID_COEFFICIENTS};
use runmat_value::{CharArray, IntValue, IntegerStorage, Tensor};

fn run_tf(numerator: Value, denominator: Value, rest: Vec<Value>) -> BuiltinResult<Value> {
    let mut args = vec![numerator, denominator];
    args.extend(rest);
    block_on(tf_builtin(
        crate::builtins::common::test_support::builtin_arguments(args),
    ))
}

fn run_tf_args(args: Vec<Value>) -> BuiltinResult<Value> {
    block_on(tf_builtin(
        crate::builtins::common::test_support::builtin_arguments(args),
    ))
}

fn property<'a>(value: &'a Value, name: &str) -> &'a Value {
    let Value::Object(object) = value else {
        panic!("expected object, got {value:?}");
    };
    object
        .properties()
        .get(name)
        .unwrap_or_else(|| panic!("missing property {name}"))
}

fn tensor_property(value: &Value, name: &str) -> Vec<f64> {
    match property(value, name) {
        Value::Tensor(tensor) => tensor.materialize_f64().clone(),
        other => panic!("expected tensor property {name}, got {other:?}"),
    }
}

fn integer_tensor(storage: IntegerStorage, shape: Vec<usize>) -> Value {
    Value::Tensor(Tensor::new_integer(storage, shape).expect("integer tensor"))
}

#[test]
fn exponent_parser_reads_typed_integer_scalar_storage_exactly() {
    assert_eq!(
        integer_exponent(&Value::Int(IntValue::I64(-3))).unwrap(),
        -3
    );

    let exponent =
        Tensor::new_integer(IntegerStorage::I16(vec![-2]), vec![1, 1]).expect("typed exponent");
    assert_eq!(integer_exponent(&Value::Tensor(exponent)).unwrap(), -2);

    let too_large = Tensor::new_integer(IntegerStorage::U64(vec![i64::MAX as u64 + 1]), vec![1, 1])
        .expect("wide exponent");
    assert!(integer_exponent(&Value::Tensor(too_large)).is_err());
}

#[test]
fn exponent_parser_rejects_unrepresentable_double_boundary() {
    assert!(integer_exponent(&Value::Num(i64::MAX as f64)).is_err());
    assert!(integer_exponent(&Value::Num((i64::MAX as f64) + 1024.0)).is_err());
}

#[test]
fn tf_descriptor_signatures_cover_core_forms() {
    let labels: Vec<&str> = TF_DESCRIPTOR
        .signatures
        .iter()
        .map(|sig| sig.label)
        .collect();
    assert!(labels.contains(&"s = tf('s')"));
    assert!(labels.contains(&"z = tf('z', Ts)"));
    assert!(labels.contains(&"sys = tf(numerator, denominator)"));
    assert!(labels.contains(&"sys = tf(numerator, denominator, Ts)"));
    assert!(labels.contains(&"sys = tf(numerator, denominator, \"Variable\", variableName)"));
    assert!(labels.contains(&"sys = tf(numerator, denominator, name, value, ...)"));
}

#[test]
fn tf_constructs_continuous_siso_object() {
    let sys = run_tf(
        Value::Num(20.0),
        Value::Tensor(Tensor::new(vec![1.0, 5.0], vec![1, 2]).unwrap()),
        Vec::new(),
    )
    .expect("tf");

    let Value::Object(object) = &sys else {
        panic!("expected object");
    };
    assert_eq!(object.class_name().display_name(), "tf");
    assert_eq!(
        property(&sys, "Variable"),
        &Value::CharArray(CharArray::new_row("s"))
    );
    assert_eq!(property(&sys, "Ts"), &Value::Num(0.0));
    match property(&sys, "Numerator") {
        Value::Tensor(tensor) => {
            assert_eq!(tensor.shape(), &[1, 1]);
            assert_eq!(tensor.materialize_f64(), vec![20.0]);
        }
        other => panic!("expected numerator tensor, got {other:?}"),
    }
    match property(&sys, "Denominator") {
        Value::Tensor(tensor) => {
            assert_eq!(tensor.shape(), &[1, 2]);
            assert_eq!(tensor.materialize_f64(), vec![1.0, 5.0]);
        }
        other => panic!("expected denominator tensor, got {other:?}"),
    }
}

#[test]
fn tf_accepts_continuous_variable_constructor() {
    let sys = run_tf_args(vec![Value::from("s")]).expect("tf('s')");
    assert_eq!(
        property(&sys, "Variable"),
        &Value::CharArray(CharArray::new_row("s"))
    );
    assert_eq!(property(&sys, "Ts"), &Value::Num(0.0));
    assert_eq!(tensor_property(&sys, "Numerator"), vec![1.0, 0.0]);
    assert_eq!(tensor_property(&sys, "Denominator"), vec![1.0]);
}

#[test]
fn tf_accepts_discrete_variable_constructor() {
    let sys = run_tf_args(vec![Value::from("z"), Value::Num(0.2)]).expect("tf('z', Ts)");
    assert_eq!(
        property(&sys, "Variable"),
        &Value::CharArray(CharArray::new_row("z"))
    );
    assert_eq!(property(&sys, "Ts"), &Value::Num(0.2));
    assert_eq!(tensor_property(&sys, "Numerator"), vec![1.0, 0.0]);
    assert_eq!(tensor_property(&sys, "Denominator"), vec![1.0]);
}

#[test]
fn tf_rejects_continuous_variable_constructor_with_positive_sample_time() {
    let err = run_tf_args(vec![Value::from("s"), Value::Num(0.2)])
        .expect_err("tf('s', positive Ts) should fail");
    assert_eq!(err.identifier(), TF_ERROR_INVALID_SAMPLE_TIME.identifier);
}

#[test]
fn tf_arithmetic_builds_polynomial_transfer_functions() {
    let s = run_tf_args(vec![Value::from("s")]).expect("tf('s')");
    let s_squared = block_on(tf_power(s.clone(), Value::Num(2.0))).expect("s^2");
    let quadratic = block_on(tf_plus(
        block_on(tf_plus(
            block_on(tf_mtimes(Value::Num(0.4), s_squared)).expect("0.4*s^2"),
            block_on(tf_mtimes(Value::Num(1.8), s.clone())).expect("1.8*s"),
        ))
        .expect("sum terms"),
        Value::Num(1.0),
    ))
    .expect("add constant");
    let g = block_on(tf_mrdivide(Value::Num(2.5), quadratic)).expect("2.5/poly");

    assert_eq!(tensor_property(&g, "Numerator"), vec![2.5]);
    assert_eq!(tensor_property(&g, "Denominator"), vec![0.4, 1.8, 1.0]);
}

#[test]
fn tf_normalizes_column_coefficients_to_rows() {
    let sys = run_tf(
        Value::Tensor(Tensor::new(vec![1.0, 2.0], vec![2, 1]).unwrap()),
        Value::Tensor(Tensor::new(vec![1.0, 3.0, 2.0], vec![3, 1]).unwrap()),
        Vec::new(),
    )
    .expect("tf");

    match property(&sys, "Numerator") {
        Value::Tensor(tensor) => {
            assert_eq!(tensor.shape(), &[1, 2]);
            assert_eq!(tensor.materialize_f64(), vec![1.0, 2.0]);
        }
        other => panic!("expected numerator tensor, got {other:?}"),
    }
    match property(&sys, "Denominator") {
        Value::Tensor(tensor) => {
            assert_eq!(tensor.shape(), &[1, 3]);
            assert_eq!(tensor.materialize_f64(), vec![1.0, 3.0, 2.0]);
        }
        other => panic!("expected denominator tensor, got {other:?}"),
    }
}

#[test]
fn tf_accepts_discrete_sample_time() {
    let sys = run_tf(
        Value::Num(1.0),
        Value::Tensor(Tensor::new(vec![1.0, -0.5], vec![1, 2]).unwrap()),
        vec![Value::Num(0.1)],
    )
    .expect("tf");

    assert_eq!(
        property(&sys, "Variable"),
        &Value::CharArray(CharArray::new_row("z"))
    );
    assert_eq!(property(&sys, "Ts"), &Value::Num(0.1));
}

#[test]
fn tf_admitted_resident_coefficients_and_sample_time_download_once_each() {
    crate::builtins::common::test_support::with_test_provider(|provider| {
        let numerator = Tensor::new(vec![1.0, 2.0], vec![1, 2]).unwrap();
        let sample_time = Tensor::new(vec![0.25], vec![1, 1]).unwrap();
        let numerator =
            crate::builtins::common::gpu_helpers::upload_tensor(provider, &numerator).unwrap();
        let sample_time =
            crate::builtins::common::gpu_helpers::upload_tensor(provider, &sample_time).unwrap();
        provider.reset_telemetry();
        let model = run_tf(
            Value::GpuTensor(numerator),
            Value::Num(1.0),
            vec![Value::GpuTensor(sample_time)],
        )
        .expect("resident tf inputs");
        assert_eq!(tensor_property(&model, "Numerator"), vec![1.0, 2.0]);
        assert_eq!(property(&model, "Ts"), &Value::Num(0.25));
        assert_eq!(provider.telemetry_snapshot().download_bytes, 24);
    });
}

#[test]
fn tf_variable_alias_option_is_gated_before_resident_sample_time_download() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
    crate::builtins::common::test_support::with_test_provider(|provider| {
        let sample_time = Tensor::new(vec![0.25], vec![1, 1]).unwrap();
        let sample_time =
            crate::builtins::common::gpu_helpers::upload_tensor(provider, &sample_time).unwrap();
        provider.reset_telemetry();
        let error = run_tf(
            Value::Num(1.0),
            Value::Num(1.0),
            vec![
                Value::from("Ts"),
                Value::GpuTensor(sample_time),
                Value::from("Variable"),
                Value::from("p"),
            ],
        )
        .expect_err("alias is a RunMat-only extension");
        assert_eq!(
            error.identifier(),
            VARIABLE_SHORTHAND_EXTENSION.error_identifier
        );
        assert_eq!(provider.telemetry_snapshot().download_bytes, 0);
    });
}

#[test]
fn tf_nontext_option_name_uses_catalog_invalid_option_error() {
    let error = run_tf(
        Value::Num(1.0),
        Value::Num(2.0),
        vec![Value::Num(7.0), Value::Num(0.1)],
    )
    .expect_err("nontext option name");
    assert_eq!(error.identifier(), TF_ERROR_INVALID_OPTION.identifier);
}

#[test]
fn tf_zero_host_denominator_preflights_before_resident_numerator() {
    crate::builtins::common::test_support::with_test_provider(|provider| {
        let numerator = crate::builtins::common::gpu_helpers::upload_tensor(
            provider,
            &Tensor::new(vec![1.0, 2.0], vec![1, 2]).unwrap(),
        )
        .unwrap();
        provider.reset_telemetry();
        let error = run_tf(
            Value::GpuTensor(numerator),
            Value::Tensor(Tensor::new(vec![0.0, 0.0], vec![1, 2]).unwrap()),
            vec![],
        )
        .expect_err("zero denominator");
        assert_eq!(error.identifier(), TF_ERROR_DENOMINATOR_INVALID.identifier);
        assert_eq!(provider.telemetry_snapshot().download_bytes, 0);
    });
}

#[test]
fn tf_invalid_host_coefficient_preflights_before_resident_sample_time() {
    crate::builtins::common::test_support::with_test_provider(|provider| {
        let sample_time = crate::builtins::common::gpu_helpers::upload_tensor(
            provider,
            &Tensor::new(vec![0.25], vec![1, 1]).unwrap(),
        )
        .unwrap();
        provider.reset_telemetry();
        let error = run_tf(
            Value::Tensor(Tensor::new(vec![1.0; 4], vec![2, 2]).unwrap()),
            Value::Num(1.0),
            vec![Value::GpuTensor(sample_time)],
        )
        .expect_err("matrix coefficients are unsupported");
        assert_eq!(error.identifier(), TF_ERROR_INVALID_COEFFICIENTS.identifier);
        assert_eq!(provider.telemetry_snapshot().download_bytes, 0);
    });
}

#[test]
fn tf_invalid_host_sample_time_preflights_before_resident_numerator() {
    crate::builtins::common::test_support::with_test_provider(|provider| {
        let numerator = crate::builtins::common::gpu_helpers::upload_tensor(
            provider,
            &Tensor::new(vec![1.0], vec![1, 1]).unwrap(),
        )
        .unwrap();
        provider.reset_telemetry();
        let error = run_tf(
            Value::GpuTensor(numerator),
            Value::Num(1.0),
            vec![Value::Num(-2.0)],
        )
        .expect_err("invalid host sample time");
        assert_eq!(error.identifier(), TF_ERROR_INVALID_SAMPLE_TIME.identifier);
        assert_eq!(provider.telemetry_snapshot().download_bytes, 0);
    });
}

#[test]
fn tf_typed_integer_coefficients_and_sample_time_cross_double_boundary_exactly() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let sys = run_tf(
        integer_tensor(IntegerStorage::U64(vec![1, 2]), vec![1, 2]),
        integer_tensor(IntegerStorage::I16(vec![1, 3, 2]), vec![1, 3]),
        vec![integer_tensor(IntegerStorage::U8(vec![1]), vec![1, 1])],
    )
    .expect("tf");

    assert_eq!(tensor_property(&sys, "Numerator"), vec![1.0, 2.0]);
    assert_eq!(tensor_property(&sys, "Denominator"), vec![1.0, 3.0, 2.0]);
    assert_eq!(property(&sys, "Ts"), &Value::Num(1.0));
    assert_eq!(
        property(&sys, "Variable"),
        &Value::CharArray(CharArray::new_row("z"))
    );
}

#[test]
fn tf_integer_roles_and_shorthand_extensions_follow_compatibility_mode() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
    let coefficients = run_tf(
        integer_tensor(IntegerStorage::U8(vec![1]), vec![1, 1]),
        Value::Num(1.0),
        Vec::new(),
    )
    .unwrap_err();
    assert_eq!(
        coefficients.identifier(),
        INTEGER_COEFFICIENT_EXTENSION.error_identifier
    );
    let sample_time = run_tf(
        Value::Num(1.0),
        Value::Num(1.0),
        vec![Value::Int(IntValue::I8(1))],
    )
    .unwrap_err();
    assert_eq!(
        sample_time.identifier(),
        INTEGER_SAMPLE_TIME_EXTENSION.error_identifier
    );
    let shorthand = run_tf_args(vec![Value::from("p")]).unwrap_err();
    assert_eq!(
        shorthand.identifier(),
        VARIABLE_SHORTHAND_EXTENSION.error_identifier
    );
    let implicit_discrete = run_tf_args(vec![Value::from("z")]).unwrap_err();
    assert_eq!(
        implicit_discrete.identifier(),
        DEFAULT_DISCRETE_SAMPLE_TIME_EXTENSION.error_identifier
    );
}

#[test]
fn tf_accepts_unspecified_discrete_sample_time_and_rejects_inexact_integer_coefficients() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let discrete = run_tf_args(vec![Value::from("z"), Value::Num(-1.0)]).expect("tf('z', -1)");
    assert_eq!(property(&discrete, "Ts"), &Value::Num(-1.0));

    let inexact = run_tf(
        integer_tensor(IntegerStorage::U64(vec![9_007_199_254_740_993]), vec![1, 1]),
        Value::Num(1.0),
        Vec::new(),
    )
    .unwrap_err();
    assert!(inexact.message().contains("exactly representable"));
    assert_eq!(
        inexact.identifier(),
        TF_ERROR_INVALID_COEFFICIENTS.identifier
    );
    assert_eq!(inexact.gpu_gather_retry, crate::GpuGatherRetry::Never);

    let sample_time = run_tf(
        Value::Num(1.0),
        Value::Num(1.0),
        vec![integer_tensor(
            IntegerStorage::U64(vec![9_007_199_254_740_993]),
            vec![1, 1],
        )],
    )
    .unwrap_err();
    assert_eq!(
        sample_time.identifier(),
        TF_ERROR_INVALID_SAMPLE_TIME.identifier
    );
    assert_eq!(sample_time.gpu_gather_retry, crate::GpuGatherRetry::Never);
}

#[test]
fn tf_positional_zero_sample_time_remains_continuous() {
    let sys = run_tf(
        Value::Num(1.0),
        Value::Tensor(Tensor::new(vec![1.0, 5.0], vec![1, 2]).unwrap()),
        vec![Value::Num(0.0)],
    )
    .expect("tf");

    assert_eq!(
        property(&sys, "Variable"),
        &Value::CharArray(CharArray::new_row("s"))
    );
    assert_eq!(property(&sys, "Ts"), &Value::Num(0.0));
}

#[test]
fn tf_accepts_variable_name_value_option() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let sys = run_tf(
        Value::Num(1.0),
        Value::Tensor(Tensor::new(vec![1.0, 1.0], vec![1, 2]).unwrap()),
        vec![Value::from("Variable"), Value::from("p")],
    )
    .expect("tf");

    assert_eq!(
        property(&sys, "Variable"),
        &Value::CharArray(CharArray::new_row("p"))
    );
}

#[test]
fn tf_explicit_discrete_variable_defaults_positive_sample_time() {
    let sys = run_tf(
        Value::Num(1.0),
        Value::Tensor(Tensor::new(vec![1.0, 1.0], vec![1, 2]).unwrap()),
        vec![Value::from("Variable"), Value::from("z")],
    )
    .expect("tf");

    assert_eq!(
        property(&sys, "Variable"),
        &Value::CharArray(CharArray::new_row("z"))
    );
    assert_eq!(property(&sys, "Ts"), &Value::Num(1.0));
}

#[test]
fn tf_rejects_explicit_continuous_variable_with_positive_sample_time() {
    let err = run_tf(
        Value::Num(1.0),
        Value::Tensor(Tensor::new(vec![1.0, 1.0], vec![1, 2]).unwrap()),
        vec![
            Value::from("Variable"),
            Value::from("s"),
            Value::from("Ts"),
            Value::Num(0.5),
        ],
    )
    .expect_err("continuous variable with positive Ts should fail");

    assert_eq!(err.identifier(), TF_ERROR_INVALID_VARIABLE.identifier);
}

#[test]
fn tf_rejects_explicit_discrete_variable_with_zero_sample_time() {
    let err = run_tf(
        Value::Num(1.0),
        Value::Tensor(Tensor::new(vec![1.0, 1.0], vec![1, 2]).unwrap()),
        vec![
            Value::from("Variable"),
            Value::from("z"),
            Value::from("Ts"),
            Value::Num(0.0),
        ],
    )
    .expect_err("discrete variable with zero Ts should fail");

    assert_eq!(err.identifier(), TF_ERROR_INVALID_SAMPLE_TIME.identifier);
}

#[test]
fn tf_accepts_explicit_discrete_variable_with_positive_sample_time() {
    let sys = run_tf(
        Value::Num(1.0),
        Value::Tensor(Tensor::new(vec![1.0, 1.0], vec![1, 2]).unwrap()),
        vec![
            Value::from("Variable"),
            Value::from("z"),
            Value::from("Ts"),
            Value::Num(0.5),
        ],
    )
    .expect("tf");

    assert_eq!(
        property(&sys, "Variable"),
        &Value::CharArray(CharArray::new_row("z"))
    );
    assert_eq!(property(&sys, "Ts"), &Value::Num(0.5));
}

#[test]
fn tf_rejects_zero_denominator() {
    let err = run_tf(
        Value::Num(1.0),
        Value::Tensor(Tensor::new(vec![0.0, 0.0], vec![1, 2]).unwrap()),
        Vec::new(),
    )
    .expect_err("zero denominator should fail");
    assert!(err.message().contains("must not all be zero"));
    assert_eq!(err.identifier(), TF_ERROR_DENOMINATOR_INVALID.identifier);
}

#[test]
fn tf_rejects_matrix_coefficients() {
    let err = run_tf(
        Value::Tensor(Tensor::new(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]).unwrap()),
        Value::Tensor(Tensor::new(vec![1.0, 5.0], vec![1, 2]).unwrap()),
        Vec::new(),
    )
    .expect_err("matrix numerator should fail");
    assert!(err
        .message()
        .contains("numerator coefficients must be a vector"));
    assert_eq!(err.identifier(), TF_ERROR_INVALID_COEFFICIENTS.identifier);
}
