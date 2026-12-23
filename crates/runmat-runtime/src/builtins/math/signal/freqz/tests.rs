use super::*;
use futures::executor::block_on;
use runmat_builtins::{builtin_function_by_name, REQUIRED_DEFAULT_BINDING};
use runmat_value::{IntValue, IntegerStorage};

fn call(b: Value, a: Value, rest: &[Value], outputs: Option<usize>) -> BuiltinResult<Value> {
    let _guard = outputs
        .map(|count| crate::output_count::push_output_count(Some(count)))
        .transpose()
        .expect("output-count scope");
    block_on(evaluate(b, a, rest))
}

fn assert_error_identifier(result: BuiltinResult<Value>, identifier: &str) {
    let err = result.expect_err("expected freqz error");
    assert_eq!(err.identifier(), Some(identifier));
}

#[test]
fn canonical_descriptor_and_default_binding_are_registered() {
    assert!(builtin_function_by_name(BUILTIN_NAME).is_none());
    let builtin = runmat_builtins::builtin_catalog_entry_by_name(BUILTIN_NAME)
        .expect("canonical freqz builtin");
    assert_eq!(builtin.bindings, &REQUIRED_DEFAULT_BINDING);
    let bindings = crate::builtin::runtime_builtin_bindings_by_name(BUILTIN_NAME);
    assert_eq!(bindings.len(), 1);
    assert_eq!(
        bindings[0].identity,
        builtin.binding_identity(&builtin.bindings[0])
    );
    let descriptor = builtin.descriptor;
    assert!(descriptor
        .signatures
        .iter()
        .any(|sig| sig.label == "[H, w] = freqz(b, a, n, fs)"));
    assert_eq!(builtin.integer_capabilities.len(), 3);
    assert!(builtin
        .extensions
        .iter()
        .any(|extension| extension.id == "freqz-resident-input"));
}

#[test]
fn simple_fir_response_matches_closed_form() {
    let h = call(
        Value::Tensor(Tensor::new(vec![1.0, 1.0], vec![1, 2]).unwrap()),
        Value::Num(1.0),
        &[Value::Num(4.0)],
        None,
    )
    .unwrap();
    let Value::ComplexTensor(h) = h else {
        panic!("expected complex response");
    };
    assert_eq!(h.shape(), [4, 1]);
    assert!((h.materialize_f64()[0].0 - 2.0).abs() < 1e-12);
    assert!((h.materialize_f64()[2].0 - 1.0).abs() < 1e-12);
    assert!((h.materialize_f64()[2].1 + 1.0).abs() < 1e-12);
}

#[test]
fn iir_response_and_frequency_outputs() {
    let out = call(
        Value::Num(0.2),
        Value::Tensor(Tensor::new(vec![1.0, -0.8], vec![1, 2]).unwrap()),
        &[Value::Num(8.0), Value::Num(1000.0)],
        Some(2),
    )
    .unwrap();
    let Value::OutputList(values) = out else {
        panic!("expected output list");
    };
    let Value::ComplexTensor(h) = &values[0] else {
        panic!("expected H");
    };
    let Value::Tensor(w) = &values[1] else {
        panic!("expected w");
    };
    assert!((h.materialize_f64()[0].0 - 1.0).abs() < 1e-12);
    assert_eq!(w.shape(), [8, 1]);
    assert!((w.materialize_f64()[1] - 62.5).abs() < 1e-12);
}

#[test]
fn default_response_uses_512_point_radian_grid() {
    let out = call(Value::Num(1.0), Value::Num(1.0), &[], Some(2)).unwrap();
    let Value::OutputList(values) = out else {
        panic!("expected output list");
    };
    let Value::ComplexTensor(h) = &values[0] else {
        panic!("expected H");
    };
    let Value::Tensor(w) = &values[1] else {
        panic!("expected w");
    };
    assert_eq!(h.shape(), [512, 1]);
    assert_eq!(w.shape(), [512, 1]);
    let frequencies = w.materialize_f64();
    assert_eq!(frequencies[0], 0.0);
    assert!((frequencies[511] - std::f64::consts::PI * 511.0 / 512.0).abs() < 1e-12);
}

#[test]
fn output_count_padding_is_respected() {
    let out = call(
        Value::Num(1.0),
        Value::Num(1.0),
        &[Value::Num(2.0)],
        Some(3),
    )
    .unwrap();
    let Value::OutputList(values) = out else {
        panic!("expected output list");
    };
    assert_eq!(values.len(), 3);
    assert!(matches!(values[0], Value::ComplexTensor(_)));
    assert!(matches!(values[1], Value::Tensor(_)));
    assert_eq!(values[2], Value::Num(0.0));
}

#[cfg(feature = "plot-core")]
#[test]
fn zero_output_publishes_magnitude_and_phase_only_after_valid_response() {
    use crate::builtins::plotting::state::{
        clone_figure, current_figure_handle, lock_plot_test_registry, reset_plot_state,
    };
    let _plot_guard = lock_plot_test_registry();
    reset_plot_state();
    let invalid = call(
        Value::Num(1.0),
        Value::Num(1.0),
        &[Value::Num(1.0)],
        Some(0),
    );
    assert_error_identifier(invalid, "RunMat:freqz:InvalidN");
    let figure = current_figure_handle();
    assert!(clone_figure(figure).is_none());
    let output = call(
        Value::Num(1.0),
        Value::Num(1.0),
        &[Value::Num(8.0)],
        Some(0),
    )
    .unwrap();
    assert_eq!(output, Value::output_list(Vec::new()));
    let plotted = clone_figure(figure).expect("figure");
    assert_eq!(plotted.len(), 2);
    assert_eq!(
        plotted
            .axes_metadata(0)
            .and_then(|axes| axes.y_label.as_deref()),
        Some("Magnitude (dB)")
    );
    assert_eq!(
        plotted
            .axes_metadata(1)
            .and_then(|axes| axes.y_label.as_deref()),
        Some("Phase (rad)")
    );
    reset_plot_state();
    assert!(clone_figure(current_figure_handle()).is_none());
}

#[cfg(feature = "plot-core")]
#[test]
fn cancelled_response_does_not_mutate_the_figure() {
    use crate::builtins::plotting::state::{
        capture_figure_persistence_snapshot, clone_figure, current_figure_handle,
        lock_plot_test_registry, reset_plot_state,
    };
    use crate::execution::{CpuCooperationBudget, CpuCooperationPolicy};
    use runmat_execution::cancellation::CancellationSource;
    use runmat_execution::CancellationReason;
    use std::num::NonZeroU64;
    use std::rc::Rc;

    let _plot_guard = lock_plot_test_registry();
    reset_plot_state();
    call(
        Value::Num(1.0),
        Value::Num(1.0),
        &[Value::Num(8.0)],
        Some(0),
    )
    .expect("seed frequency response");
    let figure = current_figure_handle();
    let before = capture_figure_persistence_snapshot(&[figure], 1, 1024 * 1024)
        .expect("bounded fixture snapshot");
    let source = Rc::new(CancellationSource::new());
    let cancel_on_turn = Rc::clone(&source);
    let budget = CpuCooperationBudget::with_test_turn(
        CpuCooperationPolicy::WorkQuantum(NonZeroU64::new(SIGNAL_WORK_CHUNK).unwrap()),
        source.token(),
        move || {
            cancel_on_turn.cancel(CancellationReason::User);
            Box::pin(async { Ok(()) })
        },
    );
    let mut cooperation = SignalCooperation::with_budget(budget, BUILTIN_NAME);
    let _outputs = crate::output_count::push_output_count(Some(0)).expect("output-count scope");
    let error = block_on(evaluate_with_cooperation(
        Value::Num(1.0),
        Value::Num(1.0),
        crate::call::FunctionArgumentView::from_slice(&[Value::Num(SIGNAL_WORK_CHUNK as f64)]),
        &mut cooperation,
    ))
    .expect_err("cancelled response must not publish graphics");
    assert_eq!(error.identifier(), Some("RunMat:Cancelled"));
    assert_eq!(current_figure_handle(), figure);
    let after = capture_figure_persistence_snapshot(&[figure], 1, 1024 * 1024)
        .expect("unchanged fixture snapshot");
    assert!(before.entries[0]
        .scene_lease
        .shares_lease(&after.entries[0].scene_lease));
    assert_eq!(clone_figure(figure).expect("retained figure").len(), 2);
    reset_plot_state();
    assert!(clone_figure(current_figure_handle()).is_none());
}

#[cfg(not(feature = "plot-core"))]
#[test]
fn zero_output_refuses_before_response_when_plotting_is_unavailable() {
    let error = call(
        Value::Num(1.0),
        Value::Num(1.0),
        &[Value::Num(8.0)],
        Some(0),
    )
    .expect_err("zero-output form requires graphics");
    assert_eq!(
        error.identifier(),
        crate::plotting_hooks::unavailable_presentation().identifier()
    );
}

#[test]
fn rejects_invalid_n_and_empty_coefficients() {
    assert_error_identifier(
        call(Value::Num(1.0), Value::Num(1.0), &[Value::Num(0.0)], None),
        "RunMat:freqz:InvalidN",
    );
    assert_error_identifier(
        call(Value::Num(1.0), Value::Num(1.0), &[Value::Num(1.0)], None),
        "RunMat:freqz:InvalidN",
    );
    let empty = Tensor::new(Vec::new(), vec![0, 0]).unwrap();
    assert_error_identifier(
        call(Value::Tensor(empty), Value::Num(1.0), &[], None),
        "RunMat:freqz:InvalidCoefficients",
    );
}

#[test]
fn rejects_invalid_fs_non_vector_coefficients_and_too_many_inputs() {
    assert_error_identifier(
        call(
            Value::Num(1.0),
            Value::Num(1.0),
            &[Value::Num(8.0), Value::Num(0.0)],
            None,
        ),
        "RunMat:freqz:InvalidFs",
    );
    assert_error_identifier(
        call(
            Value::Tensor(Tensor::new(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]).unwrap()),
            Value::Num(1.0),
            &[],
            None,
        ),
        "RunMat:freqz:InvalidCoefficients",
    );
    assert_error_identifier(
        call(
            Value::Num(1.0),
            Value::Num(1.0),
            &[Value::Num(8.0), Value::Num(1000.0), Value::Num(1.0)],
            None,
        ),
        "RunMat:freqz:ArgCount",
    );
}

#[test]
fn empty_point_count_uses_default_response_length() {
    let empty = Tensor::new(Vec::new(), vec![0, 0]).expect("empty point count");
    let output = call(
        Value::Num(1.0),
        Value::Num(1.0),
        &[Value::Tensor(empty)],
        None,
    )
    .expect("empty n defaults");
    let Value::ComplexTensor(output) = output else {
        panic!("expected response");
    };
    assert_eq!(output.shape(), [512, 1]);
}

#[test]
fn single_coefficients_produce_single_complex_response() {
    let numerator = Tensor::from_f32(vec![1.0, 1.0], vec![1, 2]).expect("single b");
    let output = call(
        Value::Tensor(numerator),
        Value::Num(1.0),
        &[Value::Num(4.0)],
        None,
    )
    .expect("single response");
    let Value::ComplexTensor(output) = output else {
        panic!("expected complex response");
    };
    assert!(matches!(output.complex_storage(), ComplexStorage::F32(_)));
}

#[test]
fn integer_coefficient_count_and_sample_rate_extensions_are_independently_gated() {
    let cases = [
        (
            Value::Int(IntValue::U8(1)),
            Value::Num(1.0),
            Vec::new(),
            "RunMat:compatibility:FreqzIntegerCoefficientExtension",
        ),
        (
            Value::Num(1.0),
            Value::Num(1.0),
            vec![Value::Int(IntValue::U16(4))],
            "RunMat:compatibility:FreqzIntegerPointCountExtension",
        ),
        (
            Value::Num(1.0),
            Value::Num(1.0),
            vec![Value::Num(4.0), Value::Int(IntValue::U32(1000))],
            "RunMat:compatibility:FreqzIntegerSampleRateExtension",
        ),
    ];
    let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
    for (b, a, options, identifier) in cases {
        let error = call(b, a, &options, None).expect_err("integer role must be gated");
        assert_eq!(error.identifier(), Some(identifier));
    }
}

#[test]
fn integer_coefficients_cross_one_checked_double_boundary() {
    let _runmat = crate::compatibility::push_runmat_extensions_enabled(true);
    let numerator = Tensor::new_integer(IntegerStorage::I16(vec![1, 1]), vec![1, 2])
        .expect("integer numerator");
    let output = call(
        Value::Tensor(numerator),
        Value::Int(IntValue::U8(1)),
        &[Value::Int(IntValue::U16(4))],
        None,
    )
    .expect("integer response");
    let Value::ComplexTensor(output) = output else {
        panic!("expected complex response");
    };
    assert!(matches!(output.complex_storage(), ComplexStorage::F64(_)));

    let wide = Tensor::new_integer(IntegerStorage::U64(vec![9_007_199_254_740_993]), vec![1, 1])
        .expect("wide numerator");
    let error = call(
        Value::Tensor(wide),
        Value::Num(1.0),
        &[Value::Num(4.0)],
        None,
    )
    .expect_err("lossy coefficient conversion must reject");
    assert!(error.message().contains("exactly representable as double"));
}

#[test]
fn logical_and_single_controls_have_distinct_compatibility_gates() {
    let single_n = Tensor::from_f32(vec![4.0], vec![1, 1]).expect("single n");
    let cases = [
        (
            vec![Value::Bool(true)],
            "RunMat:compatibility:FreqzLogicalPointCountExtension",
        ),
        (
            vec![Value::Tensor(single_n)],
            "RunMat:compatibility:FreqzSinglePointCountExtension",
        ),
        (
            vec![Value::Num(4.0), Value::Bool(true)],
            "RunMat:compatibility:FreqzLogicalSampleRateExtension",
        ),
    ];
    let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
    for (options, identifier) in cases {
        let error = call(Value::Num(1.0), Value::Num(1.0), &options, None)
            .expect_err("control role must be gated");
        assert_eq!(error.identifier(), Some(identifier));
    }
}

#[test]
fn resident_extension_rejects_before_provider_access() {
    let resident = Value::GpuTensor(
        runmat_accelerate_api::test_support::TestAllocationOwner::new()
            .allocate_zeroed(
                vec![1, 1],
                runmat_accelerate_api::NumericElementType::F64,
                runmat_accelerate_api::GpuTensorStorage::Real,
            )
            .expect("admit owned fixture")
            .handle,
    );
    let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
    let error = call(resident, Value::Num(1.0), &[], None)
        .expect_err("resident call must reject before gather");
    assert_eq!(
        error.identifier(),
        Some("RunMat:compatibility:FreqzResidentInputExtension")
    );
}
