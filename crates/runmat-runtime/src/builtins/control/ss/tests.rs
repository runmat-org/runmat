use super::*;
use crate::builtins::common::test_support;
use futures::executor::block_on;
use runmat_builtins::SS_DESCRIPTOR;
use runmat_value::{IntValue, IntegerStorage};

fn run_ss(a: Value, b: Value, c: Value, d: Value, rest: Vec<Value>) -> BuiltinResult<Value> {
    block_on(ss_builtin(
        None,
        a,
        b,
        c,
        d,
        crate::builtins::common::test_support::builtin_arguments(rest),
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

fn assert_tensor(value: &Value, shape: &[usize], data: &[f64]) {
    match value {
        Value::Tensor(tensor) => {
            assert_eq!(tensor.shape(), shape);
            assert_eq!(tensor.materialize_f64(), data);
        }
        other => panic!("expected tensor, got {other:?}"),
    }
}

#[test]
fn ss_descriptor_signatures_cover_core_forms() {
    let labels: Vec<&str> = SS_DESCRIPTOR
        .signatures
        .iter()
        .map(|sig| sig.label)
        .collect();
    assert!(labels.contains(&"sys = ss(A, B, C, D)"));
    assert!(labels.contains(&"sys = ss(A, B, C, D, Ts)"));
    assert!(labels.contains(&"sys = ss(A, B, C, D, \"Ts\", Ts)"));
    assert!(labels.contains(&"sys = ss(A, B, C, D, name, value, ...)"));
}

#[test]
fn ss_constructs_continuous_state_space_object() {
    let sys = run_ss(
        Value::Tensor(Tensor::new(vec![0.0, -2.0, 1.0, -3.0], vec![2, 2]).unwrap()),
        Value::Tensor(Tensor::new(vec![0.0, 1.0], vec![2, 1]).unwrap()),
        Value::Tensor(Tensor::new(vec![1.0, 0.0], vec![1, 2]).unwrap()),
        Value::Num(0.0),
        Vec::new(),
    )
    .expect("ss");

    let Value::Object(object) = &sys else {
        panic!("expected object");
    };
    assert_eq!(object.class_name().display_name(), "ss");
    assert_eq!(property(&sys, "Ts"), &Value::Num(0.0));
    assert_tensor(property(&sys, "A"), &[2, 2], &[0.0, -2.0, 1.0, -3.0]);
    assert_tensor(property(&sys, "B"), &[2, 1], &[0.0, 1.0]);
    assert_tensor(property(&sys, "C"), &[1, 2], &[1.0, 0.0]);
    assert_tensor(property(&sys, "D"), &[1, 1], &[0.0]);
    assert_tensor(property(&sys, "InputDelay"), &[1, 1], &[0.0]);
    assert_tensor(property(&sys, "OutputDelay"), &[1, 1], &[0.0]);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn ss_preserves_dense_rank_zero_and_rank_one_matrix_projection() {
    let rank_zero = || Value::Tensor(Tensor::new(vec![1.0], Vec::new()).unwrap());
    let system = run_ss(
        rank_zero(),
        rank_zero(),
        rank_zero(),
        rank_zero(),
        Vec::new(),
    )
    .expect("rank-zero state-space matrices");
    assert_tensor(property(&system, "A"), &[], &[1.0]);

    let error = run_ss(
        Value::Tensor(Tensor::new(vec![1.0, 2.0], vec![2]).unwrap()),
        Value::Num(1.0),
        Value::Num(1.0),
        Value::Num(1.0),
        Vec::new(),
    )
    .expect_err("rank-one A is a one-by-two matrix");
    assert!(error.message().contains("A must be square, got 1x2"));
}

#[test]
fn ss_preserves_matrix_orientation_for_mimo_systems() {
    let sys = run_ss(
        Value::Num(-1.0),
        Value::Tensor(Tensor::new(vec![1.0, 2.0], vec![1, 2]).unwrap()),
        Value::Tensor(Tensor::new(vec![3.0, 4.0], vec![2, 1]).unwrap()),
        Value::Tensor(Tensor::new(vec![0.0, 0.1, 0.2, 0.3], vec![2, 2]).unwrap()),
        Vec::new(),
    )
    .expect("ss");

    assert_tensor(property(&sys, "A"), &[1, 1], &[-1.0]);
    assert_tensor(property(&sys, "B"), &[1, 2], &[1.0, 2.0]);
    assert_tensor(property(&sys, "C"), &[2, 1], &[3.0, 4.0]);
    assert_tensor(property(&sys, "D"), &[2, 2], &[0.0, 0.1, 0.2, 0.3]);
    assert_tensor(property(&sys, "InputDelay"), &[2, 1], &[0.0, 0.0]);
    assert_tensor(property(&sys, "OutputDelay"), &[2, 1], &[0.0, 0.0]);
}

#[test]
fn ss_accepts_discrete_sample_time() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let sys = run_ss(
        Value::Int(IntValue::I32(1)),
        Value::Int(IntValue::I32(2)),
        Value::Int(IntValue::I32(3)),
        Value::Int(IntValue::I32(4)),
        vec![Value::Num(0.25)],
    )
    .expect("ss");

    assert_eq!(property(&sys, "Ts"), &Value::Num(0.25));
}

#[test]
fn ss_typed_integer_matrices_and_sample_time_cross_double_boundary_exactly() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    fn mirrorless_integer_tensor(storage: IntegerStorage, shape: Vec<usize>) -> Value {
        let tensor = Tensor::new_integer(storage, shape).unwrap();
        Value::Tensor(tensor)
    }

    let sys = run_ss(
        mirrorless_integer_tensor(IntegerStorage::I16(vec![0, -2, 1, -3]), vec![2, 2]),
        mirrorless_integer_tensor(IntegerStorage::U16(vec![0, 1]), vec![2, 1]),
        mirrorless_integer_tensor(IntegerStorage::I8(vec![1, 0]), vec![1, 2]),
        mirrorless_integer_tensor(IntegerStorage::U8(vec![0]), vec![1, 1]),
        vec![Value::from("Ts"), {
            let ts = Tensor::new_integer(IntegerStorage::U16(vec![1]), vec![1, 1]).unwrap();
            Value::Tensor(ts)
        }],
    )
    .expect("ss");

    assert_tensor(property(&sys, "A"), &[2, 2], &[0.0, -2.0, 1.0, -3.0]);
    assert_tensor(property(&sys, "B"), &[2, 1], &[0.0, 1.0]);
    assert_tensor(property(&sys, "C"), &[1, 2], &[1.0, 0.0]);
    assert_tensor(property(&sys, "D"), &[1, 1], &[0.0]);
    assert_eq!(property(&sys, "Ts"), &Value::Num(1.0));
    assert!(
        matches!(property(&sys, "A"), Value::Tensor(tensor) if tensor.integer_storage().is_none())
    );
}

#[test]
fn ss_gates_typed_integer_matrices_in_strict_mode() {
    let _strict = crate::compatibility::push_runmat_extensions_enabled(false);
    let error = run_ss(
        Value::Int(IntValue::I32(1)),
        Value::Num(2.0),
        Value::Num(3.0),
        Value::Num(4.0),
        Vec::new(),
    )
    .expect_err("typed-integer ss matrices must be gated in strict mode");
    assert_eq!(
        error.identifier(),
        Some("RunMat:compatibility:SsIntegerMatrixInputExtension")
    );
}

#[test]
fn ss_rejects_integer_matrix_values_that_round_at_double_boundary() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let error = run_ss(
        Value::Int(IntValue::U64((1_u64 << 53) + 1)),
        Value::Num(2.0),
        Value::Num(3.0),
        Value::Num(4.0),
        Vec::new(),
    )
    .expect_err("inexact typed-integer ss matrices must not round silently");
    assert!(error.message().contains("exactly representable as double"));
    assert_eq!(error.identifier(), SS_ERROR_INVALID_MATRIX.identifier);
}

#[test]
fn ss_rejects_inexact_integer_sample_time_with_owning_identifier() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let error = run_ss(
        Value::Num(1.0),
        Value::Num(2.0),
        Value::Num(3.0),
        Value::Num(4.0),
        vec![Value::Int(IntValue::U64((1_u64 << 53) + 1))],
    )
    .expect_err("inexact integer sample time must not round silently");
    assert!(error.message().contains("exactly representable as double"));
    assert_eq!(error.identifier(), SS_ERROR_INVALID_SAMPLE_TIME.identifier);
    assert_eq!(error.gpu_gather_retry(), crate::GpuGatherRetry::Never);
}

#[test]
fn ss_accepts_exact_wide_integer_matrix_and_sample_time() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let exactly_representable = 1_u64 << 53;
    let sys = run_ss(
        Value::Int(IntValue::U64(exactly_representable)),
        Value::Num(2.0),
        Value::Num(3.0),
        Value::Num(4.0),
        vec![Value::Int(IntValue::U64(exactly_representable))],
    )
    .expect("exact wide integer values are permitted");
    assert_tensor(
        property(&sys, "A"),
        &[1, 1],
        &[exactly_representable as f64],
    );
    assert_eq!(
        property(&sys, "Ts"),
        &Value::Num(exactly_representable as f64)
    );
}

#[test]
fn ss_accepts_sample_time_name_value_options() {
    let sys = run_ss(
        Value::Num(1.0),
        Value::Num(2.0),
        Value::Num(3.0),
        Value::Num(4.0),
        vec![Value::from("SampleTime"), Value::Num(0.5)],
    )
    .expect("ss");

    assert_eq!(property(&sys, "Ts"), &Value::Num(0.5));
}

#[test]
fn ss_rejects_nonsquare_a_matrix() {
    let err = run_ss(
        Value::Tensor(Tensor::new(vec![1.0, 2.0], vec![1, 2]).unwrap()),
        Value::Tensor(Tensor::new(vec![1.0], vec![1, 1]).unwrap()),
        Value::Tensor(Tensor::new(vec![1.0, 2.0], vec![1, 2]).unwrap()),
        Value::Tensor(Tensor::new(vec![0.0], vec![1, 1]).unwrap()),
        Vec::new(),
    )
    .expect_err("nonsquare A should fail");
    assert!(err.message().contains("A must be square"));
    assert_eq!(err.identifier(), SS_ERROR_INVALID_DIMENSIONS.identifier);
}

#[test]
fn ss_rejects_b_row_mismatch() {
    let err = run_ss(
        Value::Tensor(Tensor::new(vec![1.0, 0.0, 0.0, 1.0], vec![2, 2]).unwrap()),
        Value::Tensor(Tensor::new(vec![1.0], vec![1, 1]).unwrap()),
        Value::Tensor(Tensor::new(vec![1.0, 0.0], vec![1, 2]).unwrap()),
        Value::Tensor(Tensor::new(vec![0.0], vec![1, 1]).unwrap()),
        Vec::new(),
    )
    .expect_err("B mismatch should fail");
    assert!(err.message().contains("B must have 2 rows"));
    assert_eq!(err.identifier(), SS_ERROR_INVALID_DIMENSIONS.identifier);
}

#[test]
fn ss_rejects_d_shape_mismatch() {
    let err = run_ss(
        Value::Tensor(Tensor::new(vec![1.0, 0.0, 0.0, 1.0], vec![2, 2]).unwrap()),
        Value::Tensor(Tensor::new(vec![1.0, 0.0], vec![2, 1]).unwrap()),
        Value::Tensor(Tensor::new(vec![1.0, 0.0], vec![1, 2]).unwrap()),
        Value::Tensor(Tensor::new(vec![0.0, 0.0], vec![1, 2]).unwrap()),
        Vec::new(),
    )
    .expect_err("D mismatch should fail");
    assert!(err.message().contains("D must have shape 1x1"));
    assert_eq!(err.identifier(), SS_ERROR_INVALID_DIMENSIONS.identifier);
}

#[test]
fn ss_rejects_invalid_sample_time() {
    let err = run_ss(
        Value::Num(1.0),
        Value::Num(1.0),
        Value::Num(1.0),
        Value::Num(0.0),
        vec![Value::Num(-0.1)],
    )
    .expect_err("negative Ts should fail");
    assert_eq!(err.identifier(), SS_ERROR_INVALID_SAMPLE_TIME.identifier);
}

#[test]
fn ss_rejects_complex_inputs() {
    let err = run_ss(
        Value::Complex(1.0, 1.0),
        Value::Num(1.0),
        Value::Num(1.0),
        Value::Num(0.0),
        Vec::new(),
    )
    .expect_err("complex A should fail");
    assert!(err.message().contains("complex input is unsupported"));
    assert_eq!(err.identifier(), SS_ERROR_UNSUPPORTED_INPUT.identifier);
}

#[test]
fn ss_gpu_matrix_input_gathers_to_host() {
    test_support::with_test_provider(|provider| {
        let tensor = Tensor::new(vec![1.0], vec![1, 1]).unwrap();
        let view = runmat_accelerate_api::HostTensorView {
            data: &tensor.materialize_f64(),
            shape: tensor.shape(),
        };
        let handle = provider.upload(&view).expect("upload");
        let sys = run_ss(
            Value::GpuTensor(handle),
            Value::Num(2.0),
            Value::Num(3.0),
            Value::Num(4.0),
            Vec::new(),
        )
        .expect("ss");

        assert_tensor(property(&sys, "A"), &[1, 1], &[1.0]);
    });
}

#[test]
fn ss_admitted_resident_matrix_and_sample_time_download_once_each() {
    test_support::with_test_provider(|provider| {
        let matrix = Tensor::new(vec![1.0], vec![1, 1]).unwrap();
        let sample_time = Tensor::new(vec![0.25], vec![1, 1]).unwrap();
        let matrix =
            crate::builtins::common::gpu_helpers::upload_tensor(provider, &matrix).unwrap();
        let sample_time =
            crate::builtins::common::gpu_helpers::upload_tensor(provider, &sample_time).unwrap();
        provider.reset_telemetry();
        let model = run_ss(
            Value::GpuTensor(matrix),
            Value::Num(2.0),
            Value::Num(3.0),
            Value::Num(4.0),
            vec![Value::GpuTensor(sample_time)],
        )
        .expect("resident ss inputs");
        assert_tensor(property(&model, "A"), &[1, 1], &[1.0]);
        assert_eq!(property(&model, "Ts"), &Value::Num(0.25));
        assert_eq!(provider.telemetry_snapshot().download_bytes, 16);
    });
}

#[test]
fn ss_invalid_option_preflights_before_resident_matrix_download() {
    test_support::with_test_provider(|provider| {
        let matrix = Tensor::new(vec![1.0], vec![1, 1]).unwrap();
        let resident =
            crate::builtins::common::gpu_helpers::upload_tensor(provider, &matrix).unwrap();
        provider.reset_telemetry();
        let error = run_ss(
            Value::GpuTensor(resident),
            Value::Num(2.0),
            Value::Num(3.0),
            Value::Num(4.0),
            vec![Value::from("Unsupported"), Value::Num(0.1)],
        )
        .expect_err("unsupported option");
        assert_eq!(error.identifier(), SS_ERROR_INVALID_OPTION.identifier);
        assert_eq!(provider.telemetry_snapshot().download_bytes, 0);
    });
}

#[test]
fn ss_nontext_option_name_uses_catalog_invalid_option_error() {
    let error = run_ss(
        Value::Num(1.0),
        Value::Num(2.0),
        Value::Num(3.0),
        Value::Num(4.0),
        vec![Value::Num(7.0), Value::Num(0.1)],
    )
    .expect_err("nontext option name");
    assert_eq!(error.identifier(), SS_ERROR_INVALID_OPTION.identifier);
}

#[test]
fn ss_later_invalid_host_matrix_preflights_before_resident_a() {
    test_support::with_test_provider(|provider| {
        let resident = crate::builtins::common::gpu_helpers::upload_tensor(
            provider,
            &Tensor::new(vec![1.0], vec![1, 1]).unwrap(),
        )
        .unwrap();
        provider.reset_telemetry();
        let error = run_ss(
            Value::GpuTensor(resident),
            Value::from("not a numeric matrix"),
            Value::Num(1.0),
            Value::Num(1.0),
            vec![],
        )
        .expect_err("invalid B");
        assert_eq!(error.identifier(), SS_ERROR_UNSUPPORTED_INPUT.identifier);
        assert_eq!(provider.telemetry_snapshot().download_bytes, 0);
    });
}

#[test]
fn ss_all_host_dimension_error_preflights_before_resident_sample_time() {
    test_support::with_test_provider(|provider| {
        let sample_time = crate::builtins::common::gpu_helpers::upload_tensor(
            provider,
            &Tensor::new(vec![0.25], vec![1, 1]).unwrap(),
        )
        .unwrap();
        provider.reset_telemetry();
        let error = run_ss(
            Value::Num(1.0),
            Value::Tensor(Tensor::new(vec![1.0, 2.0], vec![2, 1]).unwrap()),
            Value::Num(1.0),
            Value::Num(1.0),
            vec![Value::GpuTensor(sample_time)],
        )
        .expect_err("inconsistent host dimensions");
        assert_eq!(error.identifier(), SS_ERROR_INVALID_DIMENSIONS.identifier);
        assert_eq!(provider.telemetry_snapshot().download_bytes, 0);
    });
}

#[test]
fn ss_invalid_host_sample_time_preflights_before_resident_matrix() {
    test_support::with_test_provider(|provider| {
        let resident = crate::builtins::common::gpu_helpers::upload_tensor(
            provider,
            &Tensor::new(vec![1.0], vec![1, 1]).unwrap(),
        )
        .unwrap();
        provider.reset_telemetry();
        let error = run_ss(
            Value::GpuTensor(resident),
            Value::Num(2.0),
            Value::Num(3.0),
            Value::Num(4.0),
            vec![Value::Num(-1.0)],
        )
        .expect_err("invalid host sample time");
        assert_eq!(error.identifier(), SS_ERROR_INVALID_SAMPLE_TIME.identifier);
        assert_eq!(provider.telemetry_snapshot().download_bytes, 0);
    });
}

#[test]
fn ss_inexact_host_integer_matrix_preflights_before_resident_matrix() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    test_support::with_test_provider(|provider| {
        let resident = crate::builtins::common::gpu_helpers::upload_tensor(
            provider,
            &Tensor::new(vec![1.0], vec![1, 1]).unwrap(),
        )
        .unwrap();
        provider.reset_telemetry();
        let error = run_ss(
            Value::GpuTensor(resident),
            Value::Int(IntValue::U64((1_u64 << 53) + 1)),
            Value::Num(1.0),
            Value::Num(1.0),
            vec![],
        )
        .expect_err("inexact host B preflights before A download");
        assert_eq!(error.identifier(), SS_ERROR_INVALID_MATRIX.identifier);
        assert_eq!(provider.telemetry_snapshot().download_bytes, 0);
    });
}

#[test]
fn ss_inexact_host_integer_sample_time_preflights_before_resident_matrix() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    test_support::with_test_provider(|provider| {
        let resident = crate::builtins::common::gpu_helpers::upload_tensor(
            provider,
            &Tensor::new(vec![1.0], vec![1, 1]).unwrap(),
        )
        .unwrap();
        provider.reset_telemetry();
        let error = run_ss(
            Value::GpuTensor(resident),
            Value::Num(2.0),
            Value::Num(3.0),
            Value::Num(4.0),
            vec![Value::Int(IntValue::U64((1_u64 << 53) + 1))],
        )
        .expect_err("inexact host Ts preflights before A download");
        assert_eq!(error.identifier(), SS_ERROR_INVALID_SAMPLE_TIME.identifier);
        assert_eq!(provider.telemetry_snapshot().download_bytes, 0);
    });
}
