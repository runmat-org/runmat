use super::*;
use futures::executor::block_on;
use runmat_value::ObjectInstance;

#[cfg(feature = "plot-core")]
#[test]
fn invalid_gain_or_style_rejects_before_model_download() {
    crate::builtins::common::test_support::with_test_provider(|provider| {
        let den = Tensor::new(vec![1.0, 1.0], vec![1, 2]).unwrap();
        let resident = crate::builtins::common::gpu_helpers::upload_tensor(provider, &den).unwrap();
        let mut model = ObjectInstance::new(TF_CLASS.to_string());
        model.replace_property_unbounded("Numerator".into(), Value::Num(1.0));
        model.replace_property_unbounded("Denominator".into(), Value::GpuTensor(resident));
        for name in ["Ts", "InputDelay", "OutputDelay"] {
            model.replace_property_unbounded(name.into(), Value::Num(0.0));
        }
        provider.reset_telemetry();
        let error = block_on(rlocus_builtin(
            Value::Object(model.clone()),
            crate::builtins::common::test_support::builtin_arguments(vec![Value::from(
                "not-a-gain",
            )]),
        ))
        .expect_err("invalid gain");
        assert_eq!(error.identifier(), Some("RunMat:rlocus:InvalidArgument"));
        assert_eq!(provider.telemetry_snapshot().download_bytes, 0);

        provider.reset_telemetry();
        let error = block_on(plot_root_locus_statement(
            Value::Object(model),
            crate::builtins::common::test_support::builtin_arguments(vec![Value::from(
                "not-a-style",
            )]),
        ))
        .expect_err("invalid style");
        assert_eq!(error.identifier(), Some("RunMat:rlocus:InvalidArgument"));
        assert_eq!(provider.telemetry_snapshot().download_bytes, 0);
    });
}

#[test]
fn tiny_nonzero_imaginary_gain_is_not_real() {
    let error = real_gain_vector(Value::Complex(1.0, 1.0e-14))
        .expect_err("complex gain must not be rounded to real");
    assert_eq!(error.identifier(), Some("RunMat:rlocus:InvalidArgument"));
}

#[test]
fn unrelated_resident_model_property_is_not_downloaded() {
    let unrelated = Tensor::new(vec![5.0, 6.0], vec![1, 2]).unwrap();
    crate::builtins::common::test_support::with_test_provider(|provider| {
        let resident = crate::builtins::common::gpu_helpers::upload_tensor(provider, &unrelated)
            .expect("upload unrelated property");
        let mut model = ObjectInstance::new(TF_CLASS.to_string());
        model.replace_property_unbounded("Numerator".into(), Value::Num(1.0));
        model.replace_property_unbounded(
            "Denominator".into(),
            Value::Tensor(Tensor::new(vec![1.0, 1.0], vec![1, 2]).unwrap()),
        );
        model.replace_property_unbounded("Ts".into(), Value::Num(0.0));
        model.replace_property_unbounded("InputDelay".into(), Value::Num(0.0));
        model.replace_property_unbounded("OutputDelay".into(), Value::Num(0.0));
        model.replace_property_unbounded("Unrelated".into(), Value::GpuTensor(resident));
        provider.reset_telemetry();
        let Value::Tensor(roots) = block_on(rlocus_builtin(
            Value::Object(model),
            crate::builtins::common::test_support::builtin_arguments(vec![Value::Num(1.0)]),
        ))
        .expect("root locus") else {
            panic!("expected root matrix");
        };
        assert_eq!(roots.shape(), &[1, 1]);
        assert_eq!(provider.telemetry_snapshot().download_bytes, 0);
    });
}
use runmat_value::IntegerStorage;

fn tf(num: Vec<f64>, den: Vec<f64>) -> crate::execution::RootedValue {
    block_on(crate::call_builtin_async(
        "tf",
        &[
            Value::Tensor(Tensor::new(num.clone(), vec![1, num.len()]).unwrap()),
            Value::Tensor(Tensor::new(den.clone(), vec![1, den.len()]).unwrap()),
        ],
    ))
    .expect("tf")
}

fn discrete_tf(num: Vec<f64>, den: Vec<f64>, sample_time: f64) -> crate::execution::RootedValue {
    block_on(crate::call_builtin_async(
        "tf",
        &[
            Value::Tensor(Tensor::new(num.clone(), vec![1, num.len()]).unwrap()),
            Value::Tensor(Tensor::new(den.clone(), vec![1, den.len()]).unwrap()),
            Value::Num(sample_time),
        ],
    ))
    .expect("tf")
}

fn ss(a: Value, b: Value, c: Value, d: Value) -> crate::execution::RootedValue {
    block_on(crate::call_builtin_async("ss", &[a, b, c, d])).expect("ss")
}

fn run_rlocus(sys: crate::execution::RootedValue, rest: Vec<Value>) -> BuiltinResult<Value> {
    sys.with_owned(|sys| {
        block_on(rlocus_builtin(
            sys,
            crate::builtins::common::test_support::builtin_arguments(rest),
        ))
    })
}

fn tensor(value: &Value) -> &Tensor {
    match value {
        Value::Tensor(tensor) => tensor,
        other => panic!("expected tensor, got {other:?}"),
    }
}

#[test]
fn descriptor_signatures_cover_output_forms() {
    let labels = RLOCUS_DESCRIPTOR
        .signatures
        .iter()
        .map(|sig| sig.label)
        .collect::<Vec<_>>();
    assert!(labels.contains(&"r = rlocus(sys)"));
    assert!(labels.contains(&"r = rlocus(sys, k)"));
    assert!(labels.contains(&"[r,k] = rlocus(sys)"));
    assert!(labels.contains(&"[r,k] = rlocus(sys, k)"));
}

#[test]
fn explicit_gain_returns_closed_loop_roots_and_gains() {
    let sys = tf(vec![1.0], vec![1.0, 1.0]);
    let gains = Value::Tensor(Tensor::new(vec![0.0, 1.0, 3.0], vec![1, 3]).unwrap());
    let _guard = crate::output_count::push_output_count(Some(2)).expect("output-count scope");
    let result = run_rlocus(sys, vec![gains]).expect("rlocus");
    let Value::OutputList(outputs) = result else {
        panic!("expected output list");
    };
    assert_eq!(outputs.len(), 2);

    let roots = tensor(&outputs[0]);
    assert_eq!(roots.shape(), &[1, 3]);
    assert_eq!(roots.materialize_f64(), vec![-1.0, -2.0, -4.0]);

    let gains = tensor(&outputs[1]);
    assert_eq!(gains.shape(), &[1, 3]);
    assert_eq!(gains.materialize_f64(), vec![0.0, 1.0, 3.0]);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn explicit_gain_preserves_rank_zero_and_rank_one_vector_admission() {
    let scalar_gain = Value::Tensor(Tensor::new(vec![1.0], Vec::new()).unwrap());
    let scalar_roots =
        run_rlocus(tf(vec![1.0], vec![1.0, 1.0]), vec![scalar_gain]).expect("rank-zero gain");
    let scalar_roots = tensor(&scalar_roots);
    assert_eq!(scalar_roots.shape(), &[1, 1]);
    assert_eq!(scalar_roots.materialize_f64(), vec![-2.0]);

    let vector_gain = Value::Tensor(Tensor::new(vec![0.0, 3.0], vec![2]).unwrap());
    let vector_roots =
        run_rlocus(tf(vec![1.0], vec![1.0, 1.0]), vec![vector_gain]).expect("rank-one gains");
    let vector_roots = tensor(&vector_roots);
    assert_eq!(vector_roots.shape(), &[1, 2]);
    assert_eq!(vector_roots.materialize_f64(), vec![-1.0, -4.0]);
}

#[test]
fn explicit_typed_integer_gain_returns_closed_loop_roots_and_gains() {
    let _compatibility = crate::compatibility::push_runmat_extensions_enabled(true);
    let sys = tf(vec![1.0], vec![1.0, 1.0]);
    let gains =
        Value::Tensor(Tensor::new_integer(IntegerStorage::U16(vec![0, 1, 3]), vec![1, 3]).unwrap());
    let _guard = crate::output_count::push_output_count(Some(2)).expect("output-count scope");
    let result = run_rlocus(sys, vec![gains]).expect("rlocus");
    let Value::OutputList(outputs) = result else {
        panic!("expected output list");
    };

    let roots = tensor(&outputs[0]);
    assert_eq!(roots.shape(), &[1, 3]);
    assert_eq!(roots.materialize_f64(), vec![-1.0, -2.0, -4.0]);

    let gains = tensor(&outputs[1]);
    assert_eq!(gains.shape(), &[1, 3]);
    assert_eq!(gains.materialize_f64(), vec![0.0, 1.0, 3.0]);
    assert!(gains.integer_storage().is_none());
}

#[test]
fn multi_branch_matrix_uses_branch_rows_and_gain_columns() {
    let sys = tf(vec![1.0, 0.0], vec![1.0, 3.0, 2.0]);
    let gains = Value::Tensor(Tensor::new(vec![0.0, 1.0, 2.0], vec![1, 3]).unwrap());
    let result = run_rlocus(sys, vec![gains]).expect("rlocus");
    let roots = tensor(&result);
    assert_eq!(roots.shape(), &[2, 3]);

    for (gain_idx, gain) in [0.0_f64, 1.0, 2.0].iter().enumerate() {
        let column = &roots.materialize_f64()[gain_idx * 2..gain_idx * 2 + 2];
        for root in column {
            let residual = root * root + (3.0 + gain) * root + 2.0;
            assert!(
                residual.abs() < 1.0e-8,
                "gain={gain} root={root} residual={residual}"
            );
        }
    }
}

#[test]
fn state_space_siso_matches_transfer_function_root_locus() {
    let sys = ss(
        Value::Num(-1.0),
        Value::Num(1.0),
        Value::Num(1.0),
        Value::Num(0.0),
    );
    let gains = Value::Tensor(Tensor::new(vec![0.0, 1.0, 3.0], vec![1, 3]).unwrap());
    let result = run_rlocus(sys, vec![gains]).expect("rlocus");
    let roots = tensor(&result);
    assert_eq!(roots.shape(), &[1, 3]);
    for (actual, expected) in roots.materialize_f64().iter().zip([-1.0, -2.0, -4.0]) {
        assert!((actual - expected).abs() < 1.0e-8);
    }
}

#[test]
fn state_space_mimo_is_rejected_with_rlocus_identifier() {
    let sys = ss(
        Value::Num(-1.0),
        Value::Tensor(Tensor::new(vec![1.0, 2.0], vec![1, 2]).unwrap()),
        Value::Tensor(Tensor::new(vec![3.0, 4.0], vec![2, 1]).unwrap()),
        Value::Tensor(Tensor::new(vec![0.0, 0.0, 0.0, 0.0], vec![2, 2]).unwrap()),
    );
    let err = run_rlocus(sys, Vec::new()).expect_err("MIMO ss should fail");
    assert!(err.message().contains("only SISO ss models"));
    assert_eq!(err.identifier(), RLOCUS_ERROR_UNSUPPORTED_MODEL.identifier);
}

#[test]
fn non_model_input_uses_rlocus_invalid_model_identifier() {
    let err = run_rlocus(
        crate::execution::RootedValue::new(Value::Num(1.0)).expect("scalar fixture"),
        Vec::new(),
    )
    .expect_err("should fail");
    assert!(err.message().contains("dynamic system model"));
    assert_eq!(err.identifier(), RLOCUS_ERROR_INVALID_MODEL.identifier);
}

#[test]
fn complex_root_matrix_is_returned_when_branches_are_complex() {
    let sys = tf(vec![1.0], vec![1.0, 2.0, 2.0]);
    let gains = Value::Tensor(Tensor::new(vec![0.0], vec![1, 1]).unwrap());
    let result = run_rlocus(sys, vec![gains]).expect("rlocus");
    let Value::ComplexTensor(roots) = result else {
        panic!("expected complex root matrix");
    };
    assert_eq!(roots.shape(), &[2, 1]);
    assert!(roots
        .materialize_f64()
        .iter()
        .any(|(re, im)| (*re + 1.0).abs() < 1.0e-8 && (*im - 1.0).abs() < 1.0e-8));
    assert!(roots
        .materialize_f64()
        .iter()
        .any(|(re, im)| (*re + 1.0).abs() < 1.0e-8 && (*im + 1.0).abs() < 1.0e-8));
}

#[test]
fn discrete_system_uses_closed_loop_polynomial_in_z() {
    let sys = discrete_tf(vec![1.0], vec![1.0, -0.5], 0.1);
    let gains = Value::Tensor(Tensor::new(vec![0.5], vec![1, 1]).unwrap());
    let roots = run_rlocus(sys, vec![gains]).expect("rlocus");
    let roots = tensor(&roots);
    assert_eq!(roots.shape(), &[1, 1]);
    assert!(roots.materialize_f64()[0].abs() < 1.0e-12);
}

#[cfg(feature = "plot-core")]
#[test]
fn statement_form_plots_without_error() {
    let sys = tf(vec![1.0, 2.0], vec![1.0, 3.0, 4.0]);
    let _guard = crate::output_count::push_output_count(Some(0)).expect("output-count scope");
    let result = run_rlocus(sys, Vec::new()).expect("rlocus");
    assert!(matches!(result, Value::OutputList(outputs) if outputs.is_empty()));
}

#[cfg(feature = "plot-core")]
#[test]
fn statement_form_turns_hold_off_when_later_system_fails() {
    let _plot_guard = crate::builtins::plotting::tests::lock_plot_registry();
    crate::builtins::plotting::tests::ensure_plot_test_env();
    crate::builtins::plotting::reset_hold_state_for_run();
    let _ = crate::builtins::plotting::clear_figure(None);

    let sys = tf(vec![1.0, 2.0], vec![1.0, 3.0, 4.0]);
    let malformed_tf = Value::Object(ObjectInstance::new("tf".to_string()));
    let _output_guard =
        crate::output_count::push_output_count(Some(0)).expect("output-count scope");
    let err = run_rlocus(sys, vec![malformed_tf]).expect_err("second system should fail");
    assert!(err.message().contains("missing"));
    assert!(!crate::builtins::plotting::state::current_hold_enabled());
}

#[cfg(feature = "plot-core")]
#[test]
fn statement_form_restores_existing_hold_on_when_later_system_fails() {
    let _plot_guard = crate::builtins::plotting::tests::lock_plot_registry();
    crate::builtins::plotting::tests::ensure_plot_test_env();
    crate::builtins::plotting::reset_hold_state_for_run();
    let _ = crate::builtins::plotting::clear_figure(None);
    crate::builtins::plotting::set_hold(crate::builtins::plotting::HoldMode::On);

    let sys = tf(vec![1.0, 2.0], vec![1.0, 3.0, 4.0]);
    let malformed_tf = Value::Object(ObjectInstance::new("tf".to_string()));
    let _output_guard =
        crate::output_count::push_output_count(Some(0)).expect("output-count scope");
    let err = run_rlocus(sys, vec![malformed_tf]).expect_err("second system should fail");
    assert!(err.message().contains("missing"));
    assert!(crate::builtins::plotting::state::current_hold_enabled());
    crate::builtins::plotting::reset_hold_state_for_run();
}

#[test]
fn rejects_negative_gain() {
    let sys = tf(vec![1.0], vec![1.0, 1.0]);
    let err = run_rlocus(sys, vec![Value::Num(-1.0)]).expect_err("should fail");
    assert!(err.message().contains("nonnegative"));
    assert_eq!(err.identifier(), RLOCUS_ERROR_INVALID_ARGUMENT.identifier);
}
