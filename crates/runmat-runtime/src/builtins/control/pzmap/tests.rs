use super::*;
use futures::executor::block_on;
use runmat_value::ObjectInstance;

#[cfg(feature = "plot-core")]
#[test]
fn invalid_style_rejects_before_model_download() {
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
        let error = block_on(plot_pole_zero_map_statement(
            Value::Object(model),
            crate::builtins::common::test_support::builtin_arguments(vec![Value::from(
                "not-a-style",
            )]),
        ))
        .expect_err("invalid style");
        assert_eq!(error.identifier(), Some("RunMat:pzmap:InvalidArgument"));
        assert_eq!(provider.telemetry_snapshot().download_bytes, 0);
    });
}

#[test]
fn unrelated_resident_property_is_not_downloaded_for_data_form() {
    let unrelated = Tensor::new(vec![5.0, 6.0], vec![1, 2]).unwrap();
    crate::builtins::common::test_support::with_test_provider(|provider| {
        let resident = crate::builtins::common::gpu_helpers::upload_tensor(provider, &unrelated)
            .expect("upload unrelated property");
        let mut model = ObjectInstance::new(TF_CLASS.to_string());
        model.replace_property_unbounded("Numerator".into(), Value::Num(2.0));
        model.replace_property_unbounded("Denominator".into(), Value::Num(1.0));
        model.replace_property_unbounded("Ts".into(), Value::Num(0.0));
        model.replace_property_unbounded("InputDelay".into(), Value::Num(0.0));
        model.replace_property_unbounded("OutputDelay".into(), Value::Num(0.0));
        model.replace_property_unbounded("Unrelated".into(), Value::GpuTensor(resident));
        let _outputs = crate::output_count::push_output_count(Some(2)).expect("output-count scope");
        provider.reset_telemetry();
        let Value::OutputList(values) = block_on(pzmap_builtin(
            Value::Object(model),
            crate::builtins::common::test_support::builtin_arguments(vec![]),
        ))
        .expect("static gain") else {
            panic!("expected two outputs");
        };
        assert_eq!(values.len(), 2);
        assert_eq!(provider.telemetry_snapshot().download_bytes, 0);
    });
}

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

fn ss(a: Value, b: Value, c: Value, d: Value) -> crate::execution::RootedValue {
    block_on(crate::call_builtin_async("ss", &[a, b, c, d])).expect("ss")
}

fn run_pzmap(sys: crate::execution::RootedValue, rest: Vec<Value>) -> BuiltinResult<Value> {
    sys.with_owned(|sys| {
        block_on(pzmap_builtin(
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
    let labels = PZMAP_DESCRIPTOR
        .signatures
        .iter()
        .map(|sig| sig.label)
        .collect::<Vec<_>>();
    assert!(labels.contains(&"pzmap(sys)"));
    assert!(labels.contains(&"p = pzmap(sys)"));
    assert!(labels.contains(&"[p,z] = pzmap(sys)"));
    assert_eq!(PZMAP_INTEGER_CAPABILITIES.len(), 1);
    assert_eq!(
        PZMAP_INTEGER_CAPABILITIES[0].inputs[0].availability,
        BuiltinIntegerInputAvailability::Rejected
    );
}

#[test]
fn two_output_call_returns_poles_and_zeros() {
    let sys = tf(vec![1.0, 3.0, 2.0], vec![1.0, 4.0]);
    let _guard = crate::output_count::push_output_count(Some(2)).expect("output-count scope");
    let result = run_pzmap(sys, Vec::new()).expect("pzmap");
    let Value::OutputList(outputs) = result else {
        panic!("expected output list");
    };
    assert_eq!(outputs.len(), 2);

    let poles = tensor(&outputs[0]);
    assert_eq!(poles.shape(), &[1, 1]);
    assert!((poles.materialize_f64()[0] + 4.0).abs() < 1.0e-8);

    let zeros = tensor(&outputs[1]);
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
fn complex_poles_are_returned_as_complex_column() {
    let sys = tf(vec![1.0], vec![1.0, 0.0, 1.0]);
    let _guard = crate::output_count::push_output_count(Some(2)).expect("output-count scope");
    let result = run_pzmap(sys, Vec::new()).expect("pzmap");
    let Value::OutputList(outputs) = result else {
        panic!("expected output list");
    };
    let Value::ComplexTensor(poles) = &outputs[0] else {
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
    assert_eq!(tensor(&outputs[1]).shape(), &[0, 1]);
}

#[cfg(feature = "plot-core")]
#[test]
fn statement_form_plots_without_error() {
    let _plot = crate::builtins::plotting::lock_plot_test_context();
    let sys = tf(vec![1.0, 2.0], vec![1.0, 3.0, 4.0]);
    let _guard = crate::output_count::push_output_count(Some(0)).expect("output-count scope");
    let result = run_pzmap(sys, Vec::new()).expect("pzmap");
    assert!(matches!(result, Value::OutputList(outputs) if outputs.is_empty()));
}

#[cfg(feature = "plot-core")]
#[test]
fn statement_form_accepts_multiple_systems() {
    let _plot = crate::builtins::plotting::lock_plot_test_context();
    let first = tf(vec![1.0], vec![1.0, 1.0]);
    let second = tf(vec![1.0, 2.0], vec![1.0, 3.0, 4.0]);
    let _guard = crate::output_count::push_output_count(Some(0)).expect("output-count scope");
    let result = run_pzmap(first, vec![second.value().clone()]).expect("pzmap");
    assert!(matches!(result, Value::OutputList(outputs) if outputs.is_empty()));
}

#[cfg(feature = "plot-core")]
#[test]
fn statement_form_accepts_styles_per_system() {
    let _plot = crate::builtins::plotting::lock_plot_test_context();
    let _ = crate::builtins::plotting::clear_figure(None);
    let first = tf(vec![1.0, 2.0], vec![1.0, 3.0]);
    let second = tf(vec![1.0, 4.0], vec![1.0, 5.0]);
    let _guard = crate::output_count::push_output_count(Some(0)).expect("output-count scope");
    let result = run_pzmap(
        first,
        vec![Value::from("r"), second.value().clone(), Value::from("b--")],
    )
    .expect("pzmap");
    assert!(matches!(result, Value::OutputList(outputs) if outputs.is_empty()));
}

#[cfg(feature = "plot-core")]
#[test]
fn marker_series_pair_poles_and_zeros_with_same_color() {
    let _plot = crate::builtins::plotting::lock_plot_test_context();
    let eval = PoleZeroMap {
        poles: vec![Complex64::new(-1.0, 0.0)],
        zeros: vec![Complex64::new(-2.0, 0.0)],
    };
    let mut args = Vec::new();
    push_pole_zero_map_series(&mut args, &eval, Some(&Value::from("r--")), 0).expect("series args");
    assert_eq!(args.len(), 10);
    assert_eq!(args[2], Value::from("x"));
    assert_eq!(args[3], Value::from("Color"));
    assert_eq!(args[7], Value::from("o"));
    assert_eq!(args[8], Value::from("Color"));
    match (&args[4], &args[9]) {
        (Value::Tensor(pole_color), Value::Tensor(zero_color)) => {
            assert_eq!(pole_color.materialize_f64(), zero_color.materialize_f64());
        }
        other => panic!("expected color tensors, got {other:?}"),
    }
}

#[cfg(feature = "plot-core")]
#[test]
fn statement_form_rejects_invalid_style_tokens() {
    let _plot = crate::builtins::plotting::lock_plot_test_context();
    let sys = tf(vec![1.0], vec![1.0, 1.0]);
    let _guard = crate::output_count::push_output_count(Some(0)).expect("output-count scope");
    let err = run_pzmap(sys, vec![Value::from("foo")]).expect_err("invalid style");
    assert!(err.message().contains("unrecognised style token"));
    assert_eq!(err.identifier(), PZMAP_ERROR_INVALID_ARGUMENT.identifier);
}

#[test]
fn state_space_model_returns_poles_and_zeros() {
    let sys = ss(
        Value::Num(-1.0),
        Value::Num(1.0),
        Value::Num(1.0),
        Value::Num(0.0),
    );
    let _guard = crate::output_count::push_output_count(Some(2)).expect("output-count scope");
    let result = run_pzmap(sys, Vec::new()).expect("pzmap");
    let Value::OutputList(outputs) = result else {
        panic!("expected output list");
    };
    assert_eq!(outputs.len(), 2);
    assert_eq!(tensor(&outputs[0]).materialize_f64(), vec![-1.0]);
    assert_eq!(tensor(&outputs[1]).shape(), &[0, 1]);
}

#[test]
fn non_model_input_uses_pzmap_invalid_model_identifier() {
    let err = run_pzmap(
        crate::execution::RootedValue::new(Value::Num(1.0)).expect("scalar fixture"),
        Vec::new(),
    )
    .expect_err("should fail");
    assert!(err.message().contains("expected a tf or ss object"));
    assert_eq!(err.identifier(), PZMAP_ERROR_INVALID_MODEL.identifier);
}

#[test]
fn output_form_rejects_extra_arguments() {
    let sys = tf(vec![1.0], vec![1.0, 1.0]);
    let _guard = crate::output_count::push_output_count(Some(2)).expect("output-count scope");
    let err = run_pzmap(sys, vec![Value::Num(1.0)]).expect_err("should fail");
    assert!(err.message().contains("exactly one system"));
    assert_eq!(err.identifier(), PZMAP_ERROR_INVALID_ARGUMENT.identifier);
}

#[test]
fn too_many_outputs_are_rejected() {
    let sys = tf(vec![1.0], vec![1.0, 1.0]);
    let _guard = crate::output_count::push_output_count(Some(3)).expect("output-count scope");
    let err = run_pzmap(sys, Vec::new()).expect_err("should fail");
    assert!(err.message().contains("too many output arguments"));
    assert_eq!(err.identifier(), PZMAP_ERROR_INVALID_ARGUMENT.identifier);
}
