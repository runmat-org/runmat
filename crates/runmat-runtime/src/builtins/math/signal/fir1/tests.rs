use super::*;
use futures::executor::block_on;
use runmat_builtins::{builtin_function_by_name, REQUIRED_DEFAULT_BINDING};
use runmat_value::{IntValue, IntegerStorage, Tensor};

fn call(n: Value, wn: Value, rest: &[Value]) -> BuiltinResult<Value> {
    block_on(evaluate(n, wn, rest))
}

fn tensor(value: Value) -> Tensor {
    match value {
        Value::Tensor(t) => t,
        other => panic!("expected tensor, got {other:?}"),
    }
}

#[test]
fn canonical_descriptor_and_default_binding_are_registered() {
    assert!(builtin_function_by_name(BUILTIN_NAME).is_none());
    let builtin = runmat_builtins::builtin_catalog_entry_by_name(BUILTIN_NAME)
        .expect("canonical fir1 builtin");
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
        .any(|sig| sig.label == "b = fir1(n, Wn)"));
    assert_eq!(builtin.integer_capabilities.len(), 3);
    assert!(builtin
        .extensions
        .iter()
        .any(|extension| extension.id == "fir1-integer-window"));
}

#[test]
fn zero_order_scalarizes_and_surplus_output_is_rejected() {
    assert!(matches!(
        call(Value::Num(0.0), Value::Num(0.25), &[]),
        Ok(Value::Num(_))
    ));
    let _outputs = crate::output_count::push_output_count(Some(2)).expect("output-count scope");
    let error = call(Value::Num(4.0), Value::Num(0.25), &[]).expect_err("fir1 has one output");
    assert_eq!(error.identifier(), FIR1_ERROR_TOO_MANY_OUTPUTS.identifier);
}

#[test]
fn long_design_observes_invocation_cancellation() {
    use crate::execution::{CpuCooperationBudget, CpuCooperationPolicy};
    use runmat_execution::cancellation::CancellationSource;
    use runmat_execution::CancellationReason;
    use std::num::NonZeroU64;
    use std::rc::Rc;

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
    let error = block_on(evaluate_with_cooperation(
        Value::Num(SIGNAL_WORK_CHUNK as f64),
        Value::Num(0.25),
        crate::call::FunctionArgumentView::from_slice(&[]),
        &mut cooperation,
    ))
    .expect_err("cancelled design must not produce coefficients");
    assert_eq!(error.identifier(), Some("RunMat:Cancelled"));
    assert_eq!(error.gpu_gather_retry(), crate::GpuGatherRetry::Never);
}

#[test]
fn lowpass_has_expected_shape_symmetry_and_dc_gain() {
    let out = tensor(call(Value::Num(10.0), Value::Num(0.25), &[]).unwrap());
    assert_eq!(out.shape(), [1, 11]);
    for idx in 0..out.materialize_f64().len() {
        let mirror = out.materialize_f64().len() - 1 - idx;
        assert!((out.materialize_f64()[idx] - out.materialize_f64()[mirror]).abs() < 1e-12);
    }
    let sum: f64 = out.materialize_f64().iter().sum();
    assert!((sum - 1.0).abs() < 1e-10);
}

#[test]
fn highpass_scales_at_nyquist() {
    let out = tensor(call(Value::Num(10.0), Value::Num(0.35), &[Value::from("high")]).unwrap());
    let response = frequency_response(&out.materialize_f64(), std::f64::consts::PI).norm();
    assert!((response - 1.0).abs() < 1e-10);
}

#[test]
fn odd_order_highpass_is_adjusted_to_even_order() {
    let out = tensor(call(Value::Num(5.0), Value::Num(0.35), &[Value::from("high")]).unwrap());
    assert_eq!(out.shape(), [1, 7]);
    let response = frequency_response(&out.materialize_f64(), std::f64::consts::PI).norm();
    assert!((response - 1.0).abs() < 1e-10);
}

#[test]
fn bandpass_and_stop_accept_two_element_cutoff() {
    let wn = Tensor::new(vec![0.2, 0.4], vec![1, 2]).unwrap();
    let bandpass = tensor(call(Value::Num(20.0), Value::Tensor(wn.clone()), &[]).unwrap());
    assert_eq!(bandpass.shape(), [1, 21]);

    let stop = tensor(call(Value::Num(20.0), Value::Tensor(wn), &[Value::from("stop")]).unwrap());
    let dc: f64 = stop.materialize_f64().iter().sum();
    assert!((dc - 1.0).abs() < 1e-10);
}

#[test]
fn custom_window_and_noscale_are_supported() {
    let window = Tensor::new(vec![1.0; 5], vec![1, 5]).unwrap();
    let out = tensor(
        call(
            Value::Num(4.0),
            Value::Num(0.4),
            &[Value::Tensor(window), Value::from("noscale")],
        )
        .unwrap(),
    );
    assert_eq!(out.shape(), [1, 5]);
    assert!((out.materialize_f64().iter().sum::<f64>() - 1.0).abs() > 1e-3);
}

#[test]
fn rejects_invalid_cutoff_and_window() {
    assert!(call(Value::Num(4.0), Value::Num(1.2), &[]).is_err());
    let window = Tensor::new(vec![1.0; 4], vec![1, 4]).unwrap();
    assert!(call(Value::Num(4.0), Value::Num(0.4), &[Value::Tensor(window)]).is_err());
}

#[test]
fn integer_order_cutoff_and_window_extensions_are_independently_gated() {
    let integer_window = || {
        Value::Tensor(
            Tensor::new_integer(IntegerStorage::U8(vec![1; 5]), vec![1, 5])
                .expect("integer window"),
        )
    };
    let cases = [
        (
            Value::Int(IntValue::U8(4)),
            Value::Num(0.4),
            Vec::new(),
            "RunMat:compatibility:Fir1IntegerOrderExtension",
        ),
        (
            Value::Num(4.0),
            Value::Int(IntValue::U8(0)),
            Vec::new(),
            "RunMat:compatibility:Fir1IntegerCutoffExtension",
        ),
        (
            Value::Num(4.0),
            Value::Num(0.4),
            vec![integer_window()],
            "RunMat:compatibility:Fir1IntegerWindowExtension",
        ),
    ];
    let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
    for (order, cutoff, options, identifier) in cases {
        let error = call(order, cutoff, &options).expect_err("integer role must be gated");
        assert_eq!(error.identifier(), Some(identifier));
    }
}

#[test]
fn integer_order_stays_structural_and_integer_window_has_checked_double_boundary() {
    let _runmat = crate::compatibility::push_runmat_extensions_enabled(true);
    for order in [
        IntValue::I8(4),
        IntValue::I16(4),
        IntValue::I32(4),
        IntValue::I64(4),
        IntValue::U8(4),
        IntValue::U16(4),
        IntValue::U32(4),
        IntValue::U64(4),
    ] {
        let output = tensor(
            call(Value::Int(order), Value::Num(0.4), &[]).expect("all integer order classes"),
        );
        assert_eq!(output.shape(), [1, 5]);
    }
    let window =
        Tensor::new_integer(IntegerStorage::I16(vec![1; 5]), vec![1, 5]).expect("integer window");
    let output = tensor(
        call(
            Value::Int(IntValue::U32(4)),
            Value::Num(0.4),
            &[Value::Tensor(window), Value::from("noscale")],
        )
        .expect("integer roles"),
    );
    assert_eq!(output.shape(), [1, 5]);
    assert_eq!(output.numeric_dtype(), NumericDType::F64);

    let wide = Tensor::new_integer(IntegerStorage::U64(vec![9_007_199_254_740_993]), vec![1, 1])
        .expect("wide integer window");
    let error = call(
        Value::Num(0.0),
        Value::Num(0.4),
        &[Value::Tensor(wide), Value::from("noscale")],
    )
    .expect_err("lossy window conversion must reject");
    assert!(error.message().contains("exactly representable as double"));
}

#[test]
fn logical_and_single_roles_have_distinct_compatibility_gates() {
    let single = Tensor::from_f32(vec![4.0], vec![1, 1]).expect("single order");
    let cases = [
        (
            Value::Bool(true),
            "RunMat:compatibility:Fir1LogicalOrderExtension",
        ),
        (
            Value::Tensor(single),
            "RunMat:compatibility:Fir1SingleOrderExtension",
        ),
    ];
    let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
    for (order, identifier) in cases {
        let error = call(order, Value::Num(0.4), &[]).expect_err("role must be gated");
        assert_eq!(error.identifier(), Some(identifier));
    }
}
