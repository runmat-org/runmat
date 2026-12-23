use super::*;
use crate::builtins::common::test_support;
use futures::executor::block_on;
use runmat_accelerate_api::HostTensorView;
use runmat_value::{IntegerStorage, Tensor};
use std::sync::Arc;

fn selected_integrand(
    function: usize,
    name: &str,
) -> (
    crate::context::RuntimeContext,
    Value,
    crate::user_functions::BoundFunctionInvokerGuard,
) {
    let runtime = crate::user_functions::test_support::exact_fixture_runtime();
    let binding = crate::user_functions::test_support::exact_local_binding(&runtime, function);
    let entry = runtime.enter();
    let forwarder = crate::user_functions::test_support::install_bound_forwarder(binding.clone());
    drop(entry);
    (
        runtime,
        crate::user_functions::test_support::exact_local_value(name, binding),
        forwarder,
    )
}

#[test]
fn quad_integrates_sine_with_default_tolerance() {
    let result = block_on(quad_builtin(
        Value::FunctionHandle("sin".into()),
        Value::Num(0.0),
        Value::Num(std::f64::consts::PI),
        crate::builtins::common::test_support::builtin_arguments(Vec::new()),
    ))
    .expect("quad");
    match result {
        Value::Num(value) => assert!((value - 2.0).abs() < 1.0e-6),
        other => panic!("unexpected value {other:?}"),
    }
}

#[test]
fn quad_respects_tighter_tolerance_on_polynomial() {
    let (runtime, integrand, _bound) = selected_integrand(7, "square");
    let _entry = runtime.enter();
    let _invoker = crate::user_functions::install_semantic_function_invoker(Some(Arc::new(
        |function, args, requested_outputs| {
            assert_eq!(function, 7);
            assert_eq!(requested_outputs, 1);
            let x = match &args[0] {
                Value::Num(value) => *value,
                other => panic!("expected x, got {other:?}"),
            };
            Box::pin(async move {
                crate::user_functions::test_support::rooted_single_value_sequence(Value::Num(x * x))
            })
        },
    )))
    .expect("call-port scope");

    let result = block_on(runtime.scope(quad_builtin(
        integrand,
        Value::Num(0.0),
        Value::Num(1.0),
        crate::builtins::common::test_support::builtin_arguments(vec![Value::Num(1.0e-10)]),
    )))
    .expect("quad");
    match result {
        Value::Num(value) => assert!((value - (1.0 / 3.0)).abs() < 1.0e-10),
        other => panic!("unexpected value {other:?}"),
    }
}

#[test]
fn quad_two_outputs_include_function_count() {
    let _guard = crate::output_count::push_output_count(Some(2)).expect("output-count scope");
    let result = block_on(quad_builtin(
        Value::FunctionHandle("sin".into()),
        Value::Num(0.0),
        Value::Num(std::f64::consts::PI),
        crate::builtins::common::test_support::builtin_arguments(Vec::new()),
    ))
    .expect("quad");
    match result {
        Value::OutputList(outputs) => {
            assert_eq!(outputs.len(), 2);
            assert!(matches!(&outputs[0], Value::Num(value) if (value - 2.0).abs() < 1.0e-6));
            assert!(matches!(&outputs[1], Value::Num(fcnt) if *fcnt >= 5.0));
        }
        other => panic!("unexpected value {other:?}"),
    }
}

#[test]
fn quad_trace_records_rows() {
    crate::console::reset_thread_buffer();
    let result = block_on(quad_builtin(
        Value::FunctionHandle("sin".into()),
        Value::Num(0.0),
        Value::Num(std::f64::consts::PI),
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Num(1.0e-6),
            Value::Num(1.0),
        ]),
    ))
    .expect("quad");
    assert!(matches!(result, Value::Num(_)));

    let joined =
        crate::console::take_thread_buffer()
            .into_iter()
            .fold(String::new(), |mut text, entry| {
                text.push_str(entry.text.as_str());
                text
            });
    let first_row: Vec<&str> = joined
        .lines()
        .next()
        .expect("expected at least one trace row")
        .split_whitespace()
        .collect();
    assert_eq!(first_row.len(), 4, "{joined}");
    assert_eq!(first_row[0], "5", "{joined}");
    assert!((first_row[1].parse::<f64>().unwrap() - 0.0).abs() < 1.0e-12);
    assert!(
        (first_row[2].parse::<f64>().unwrap() - std::f64::consts::PI).abs() < 1.0e-6,
        "{joined}"
    );
}

#[test]
fn quad_tol_and_trace_read_typed_integer_storage_exactly() {
    let _extensions = crate::compatibility::push_runmat_extensions_enabled(true);
    crate::console::reset_thread_buffer();
    let tol = Tensor::new_integer(IntegerStorage::U16(vec![1]), vec![1, 1]).expect("tol");
    let trace = Tensor::new_integer(IntegerStorage::U16(vec![1]), vec![1, 1]).expect("trace");

    let result = block_on(quad_builtin(
        Value::FunctionHandle("sin".into()),
        Value::Num(0.0),
        Value::Num(1.0),
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Tensor(tol),
            Value::Tensor(trace),
        ]),
    ))
    .expect("quad");
    assert!(matches!(result, Value::Num(_)));
    assert!(
        !crate::console::take_thread_buffer().is_empty(),
        "typed trace value should enable trace output"
    );
}

#[test]
fn quad_strict_mode_rejects_integer_tolerance() {
    let _strict = crate::compatibility::push_runmat_extensions_enabled(false);
    let tolerance = Tensor::new_integer(IntegerStorage::U16(vec![1]), vec![1, 1]).unwrap();

    let error = block_on(quad_builtin(
        Value::FunctionHandle("sin".into()),
        Value::Num(0.0),
        Value::Num(1.0),
        crate::builtins::common::test_support::builtin_arguments(vec![Value::Tensor(tolerance)]),
    ))
    .expect_err("integer tolerance is a RunMat-only extension");

    assert_eq!(
        error.identifier(),
        INTEGER_TOLERANCE_EXTENSION.error_identifier
    );
}

#[test]
fn quad_rejects_wide_integer_bound_before_float_conversion() {
    let _extensions = crate::compatibility::push_runmat_extensions_enabled(true);
    let bound =
        Tensor::new_integer(IntegerStorage::U64(vec![(1_u64 << 53) + 1]), vec![1, 1]).unwrap();

    let error = block_on(quad_builtin(
        Value::FunctionHandle("sin".into()),
        Value::Num(0.0),
        Value::Tensor(bound),
        crate::builtins::common::test_support::builtin_arguments(Vec::new()),
    ))
    .expect_err("wide integer bound cannot cross exactly");

    assert!(error.message().contains("exactly representable"));
}

#[test]
fn quad_integer_trace_uses_exact_zero_test_in_strict_mode() {
    let _strict = crate::compatibility::push_runmat_extensions_enabled(false);
    crate::console::reset_thread_buffer();
    let trace = Tensor::new_integer(IntegerStorage::U64(vec![u64::MAX]), vec![1, 1]).unwrap();

    let result = block_on(quad_builtin(
        Value::FunctionHandle("sin".into()),
        Value::Num(0.0),
        Value::Num(1.0),
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Tensor(Tensor::zeros(vec![0, 0])),
            Value::Tensor(trace),
        ]),
    ))
    .expect("documented integer trace selector");

    assert!(matches!(result, Value::Num(_)));
    assert!(!crate::console::take_thread_buffer().is_empty());
}

#[test]
fn quad_passes_wide_integer_extra_parameter_exactly() {
    let (runtime, integrand, _bound) = selected_integrand(902, "parameterized");
    let _entry = runtime.enter();
    let _strict = crate::compatibility::push_runmat_extensions_enabled(false);
    let expected = u64::MAX;
    let _invoker = crate::user_functions::install_semantic_function_invoker(Some(Arc::new(
        move |function, args, _requested_outputs| {
            assert_eq!(function, 902);
            let Value::Tensor(parameter) = &args[1] else {
                panic!("expected integer parameter")
            };
            assert!(matches!(
                parameter.numeric_value_at(0),
                Some(runmat_value::NumericScalar::U64(value)) if value == expected
            ));
            let Value::Num(x) = args[0] else {
                panic!("expected scalar quadrature point")
            };
            Box::pin(async move {
                crate::user_functions::test_support::rooted_single_value_sequence(Value::Num(x))
            })
        },
    )))
    .expect("call-port scope");
    let parameter = Tensor::new_integer(IntegerStorage::U64(vec![expected]), vec![1, 1]).unwrap();

    let result = block_on(runtime.scope(quad_builtin(
        integrand,
        Value::Num(0.0),
        Value::Num(1.0),
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Tensor(Tensor::zeros(vec![0, 0])),
            Value::Num(0.0),
            Value::Tensor(parameter),
        ]),
    )))
    .expect("exact callback parameter");

    assert!(matches!(result, Value::Num(value) if (value - 0.5).abs() < 1.0e-6));
}

#[test]
fn quad_automatic_resident_bound_gathers_but_explicit_bound_is_gated() {
    test_support::with_test_provider(|provider| {
        let values = [1.0];
        let shape = [1, 1];
        let automatic = provider
            .upload(&HostTensorView {
                data: &values,
                shape: &shape,
            })
            .expect("automatic upload");
        let automatic = automatic
            .with_provenance(runmat_accelerate_api::GpuHandleProvenance::Automatic)
            .expect("admit provenance view");
        let result = block_on(quad_builtin(
            Value::FunctionHandle("sin".into()),
            Value::Num(0.0),
            Value::GpuTensor(automatic),
            crate::builtins::common::test_support::builtin_arguments(Vec::new()),
        ))
        .expect("automatic resident bound gathers");
        assert!(matches!(result, Value::Num(_)));

        let explicit = provider
            .upload(&HostTensorView {
                data: &values,
                shape: &shape,
            })
            .expect("explicit upload");
        let explicit = explicit
            .with_provenance(runmat_accelerate_api::GpuHandleProvenance::Explicit)
            .expect("admit provenance view");
        let _strict = crate::compatibility::push_runmat_extensions_enabled(false);
        let error = block_on(quad_builtin(
            Value::FunctionHandle("sin".into()),
            Value::Num(0.0),
            Value::GpuTensor(explicit),
            crate::builtins::common::test_support::builtin_arguments(Vec::new()),
        ))
        .expect_err("explicit resident bound is gated before fallback");
        assert_eq!(
            error.identifier(),
            RESIDENT_INPUT_EXTENSION.error_identifier
        );
    });
}

#[test]
fn quad_forwards_extra_arguments_after_tol_and_trace() {
    let (runtime, integrand, _bound) = selected_integrand(42, "scaled_line");
    let _entry = runtime.enter();
    let _invoker = crate::user_functions::install_semantic_function_invoker(Some(Arc::new(
        |function, args, requested_outputs| {
            assert_eq!(function, 42);
            assert_eq!(requested_outputs, 1);
            assert_eq!(args.len(), 2);
            let x = match &args[0] {
                Value::Num(value) => *value,
                other => panic!("expected x, got {other:?}"),
            };
            let scale = match &args[1] {
                Value::Num(value) => *value,
                other => panic!("expected scale, got {other:?}"),
            };
            Box::pin(async move {
                crate::user_functions::test_support::rooted_single_value_sequence(Value::Num(
                    scale * x,
                ))
            })
        },
    )))
    .expect("call-port scope");

    let result = block_on(runtime.scope(quad_builtin(
        integrand,
        Value::Num(0.0),
        Value::Num(2.0),
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Tensor(Tensor::zeros(vec![0, 0])),
            Value::Tensor(Tensor::zeros(vec![0, 0])),
            Value::Num(3.0),
        ]),
    )))
    .expect("quad");
    match result {
        Value::Num(value) => assert!((value - 6.0).abs() < 1.0e-8),
        other => panic!("unexpected value {other:?}"),
    }
}

#[test]
fn quad_handles_oscillatory_integrand() {
    let result = block_on(quad_builtin(
        Value::FunctionHandle("sin".into()),
        Value::Num(0.0),
        Value::Num(2.0 * std::f64::consts::PI),
        crate::builtins::common::test_support::builtin_arguments(vec![Value::Num(1.0e-8)]),
    ))
    .expect("quad");
    match result {
        Value::Num(value) => assert!(value.abs() < 1.0e-8),
        other => panic!("unexpected value {other:?}"),
    }
}

#[test]
fn quad_handles_integrable_endpoint_shape() {
    let (runtime, integrand, _bound) = selected_integrand(9, "sqrt_fn");
    let _entry = runtime.enter();
    let _invoker = crate::user_functions::install_semantic_function_invoker(Some(Arc::new(
        |function, args, _requested_outputs| {
            assert_eq!(function, 9);
            let x = match &args[0] {
                Value::Num(value) => *value,
                other => panic!("expected x, got {other:?}"),
            };
            Box::pin(async move {
                crate::user_functions::test_support::rooted_single_value_sequence(Value::Num(
                    x.sqrt(),
                ))
            })
        },
    )))
    .expect("call-port scope");

    let result = block_on(runtime.scope(quad_builtin(
        integrand,
        Value::Num(0.0),
        Value::Num(1.0),
        crate::builtins::common::test_support::builtin_arguments(vec![Value::Num(1.0e-7)]),
    )))
    .expect("quad");
    match result {
        Value::Num(value) => assert!((value - (2.0 / 3.0)).abs() < 1.0e-6),
        other => panic!("unexpected value {other:?}"),
    }
}

#[test]
fn quad_reversed_bounds_negate_result() {
    let result = block_on(quad_builtin(
        Value::FunctionHandle("sin".into()),
        Value::Num(std::f64::consts::PI),
        Value::Num(0.0),
        crate::builtins::common::test_support::builtin_arguments(Vec::new()),
    ))
    .expect("quad");
    match result {
        Value::Num(value) => assert!((value + 2.0).abs() < 1.0e-6),
        other => panic!("unexpected value {other:?}"),
    }
}

#[test]
fn quad_rejects_more_than_two_outputs() {
    let _guard = crate::output_count::push_output_count(Some(3)).expect("output-count scope");
    let err = block_on(quad_builtin(
        Value::FunctionHandle("sin".into()),
        Value::Num(0.0),
        Value::Num(1.0),
        crate::builtins::common::test_support::builtin_arguments(Vec::new()),
    ))
    .expect_err("too many outputs should fail");
    assert_eq!(err.identifier(), Some("RunMat:quad:TooManyOutputs"));
}

#[test]
fn quad_descriptor_signatures_cover_legacy_forms() {
    let labels: Vec<&str> = QUAD_DESCRIPTOR
        .signatures
        .iter()
        .map(|signature| signature.label)
        .collect();
    assert_eq!(
        labels,
        vec![
            "q = quad(fun, a, b)",
            "q = quad(fun, a, b, tol, trace, p1, p2, ...)",
            "[q, fcnt] = quad(fun, a, b)",
            "[q, fcnt] = quad(fun, a, b, tol, trace, p1, p2, ...)",
        ]
    );

    let codes: Vec<&str> = QUAD_DESCRIPTOR
        .errors
        .iter()
        .map(|error| error.code)
        .collect();
    assert_eq!(
        codes,
        vec![
            "RM.QUAD.INVALID_ARGUMENT",
            "RM.QUAD.INVALID_INPUT",
            "RM.QUAD.TOO_MANY_OUTPUTS",
        ]
    );
}

#[test]
fn invalid_host_tolerance_is_rejected_before_callback() {
    let error = block_on(quad_builtin(
        Value::FunctionHandle("sin".into()),
        Value::Num(0.0),
        Value::Num(1.0),
        crate::builtins::common::test_support::builtin_arguments(vec![Value::Num(-1.0)]),
    ))
    .expect_err("negative tolerance");
    assert_eq!(error.identifier(), QUAD_ERROR_INVALID_ARGUMENT.identifier);
}

#[test]
fn invalid_callback_is_rejected_during_admission() {
    let error = block_on(quad_builtin(
        Value::Num(7.0),
        Value::Num(0.0),
        Value::Num(1.0),
        crate::builtins::common::test_support::builtin_arguments(Vec::new()),
    ))
    .expect_err("invalid callback");
    assert_eq!(
        error.identifier(),
        runmat_builtins::FEVAL_ERROR_FUNCTION_VALUE_UNSUPPORTED.identifier,
    );
}

#[test]
fn registered_quad_observes_preexisting_cancellation_before_callback() {
    use runmat_execution::cancellation::CancellationSource;
    use runmat_execution::CancellationReason;
    use std::rc::Rc;

    let source = CancellationSource::new();
    source.cancel(CancellationReason::User);
    let runtime = crate::context::RuntimeContext::with_cancellation(
        Rc::new(crate::execution::RuntimeExecutionService::new()),
        source.token(),
    );
    let error = block_on(quad_builtin_registered(
        Some(runtime),
        Value::FunctionHandle("sin".into()),
        Value::Num(0.0),
        Value::Num(1.0),
        crate::builtins::common::test_support::builtin_arguments(Vec::new()),
    ))
    .expect_err("cancelled invocation");
    assert_eq!(error.identifier(), Some("RunMat:Cancelled"));
    assert_eq!(error.gpu_gather_retry(), crate::GpuGatherRetry::Never);
    assert!(error.source.is_some());
}
