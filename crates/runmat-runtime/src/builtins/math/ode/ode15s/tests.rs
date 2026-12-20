use super::*;
use futures::executor::block_on;
use runmat_value::Tensor;
use std::sync::Arc;

#[test]
fn ode15s_handles_linear_stiff_decay() {
    let runtime = crate::user_functions::test_support::exact_fixture_runtime();
    let _fixtures = crate::user_functions::test_support::install_exact_named_forwarders(
        &runtime,
        &[("stiff_decay", 571)],
    )
    .unwrap();
    let entry = runtime.enter();
    let _invoker = crate::user_functions::install_semantic_function_invoker(Some(Arc::new(
        move |function, args, _requested_outputs| {
            assert_eq!(function, 571);
            let y = match &args[1] {
                Value::Num(n) => *n,
                other => panic!("expected scalar state, got {other:?}"),
            };
            Box::pin(async move {
                crate::user_functions::test_support::rooted_single_value_sequence(Value::Num(
                    -15.0 * y,
                ))
            })
        },
    )))
    .expect("call-port scope");
    drop(entry);

    let out = block_on(runtime.scope(ode15s_builtin(
        Value::FunctionHandle("stiff_decay".into()),
        Value::Tensor(Tensor::new(vec![0.0, 1.0], vec![1, 2]).unwrap()),
        Value::Num(1.0),
        crate::builtins::common::test_support::builtin_arguments(Vec::new()),
    )))
    .unwrap();

    match out {
        Value::Tensor(t) => {
            assert_eq!(t.cols(), 1);
            let last = t.materialize_f64()[t.rows() - 1];
            assert!(last.is_finite());
            assert!(last > 0.0);
            assert!(last < 0.1);
        }
        other => panic!("unexpected output {other:?}"),
    }
}

#[test]
fn ode15s_accepts_picard_unstable_stiff_step_with_newton() {
    let runtime = crate::user_functions::test_support::exact_fixture_runtime();
    let _fixtures = crate::user_functions::test_support::install_exact_named_forwarders(
        &runtime,
        &[("very_stiff_decay", 572)],
    )
    .unwrap();
    let entry = runtime.enter();
    let _invoker = crate::user_functions::install_semantic_function_invoker(Some(Arc::new(
        move |function, args, _requested_outputs| {
            assert_eq!(function, 572);
            let y = match &args[1] {
                Value::Num(n) => *n,
                other => panic!("expected scalar state, got {other:?}"),
            };
            Box::pin(async move {
                crate::user_functions::test_support::rooted_single_value_sequence(Value::Num(
                    -1000.0 * y,
                ))
            })
        },
    )))
    .expect("call-port scope");
    drop(entry);
    let mut options = runmat_value::UnboundedStructValueBuilder::new();
    options.insert("RelTol", Value::Num(1.0e6));
    options.insert("AbsTol", Value::Num(1.0e6));
    options.insert("InitialStep", Value::Num(0.1));
    options.insert("MaxStep", Value::Num(0.1));
    options.insert("MaxSteps", Value::Num(2.0));

    let out = block_on(runtime.scope(ode15s_builtin(
        Value::FunctionHandle("very_stiff_decay".into()),
        Value::Tensor(Tensor::new(vec![0.0, 0.1], vec![1, 2]).unwrap()),
        Value::Num(1.0),
        crate::builtins::common::test_support::builtin_arguments(vec![Value::Struct(
            options.finish(),
        )]),
    )))
    .unwrap();

    match out {
        Value::Tensor(t) => {
            assert_eq!(t.cols(), 1);
            let last = t.materialize_f64()[t.rows() - 1];
            assert!(last.is_finite());
            assert!(last > 0.0);
            assert!(last < 0.02);
        }
        other => panic!("unexpected output {other:?}"),
    }
}

#[test]
fn ode15s_accepts_semantic_function_handle_rhs() {
    let runtime = crate::user_functions::test_support::exact_fixture_runtime();
    let _entry = runtime.enter();
    let binding = crate::user_functions::test_support::exact_local_binding(&runtime, 57);
    let _bound = crate::user_functions::test_support::install_bound_forwarder(binding.clone());
    let _invoker = crate::user_functions::install_semantic_function_invoker(Some(Arc::new(
        move |function, args, _requested_outputs| {
            assert_eq!(function, 57);
            let y = match &args[1] {
                Value::Num(n) => *n,
                other => panic!("expected scalar state, got {other:?}"),
            };
            Box::pin(async move {
                crate::user_functions::test_support::rooted_single_value_sequence(Value::Num(
                    -15.0 * y,
                ))
            })
        },
    )))
    .expect("call-port scope");

    let out = block_on(ode15s_builtin(
        crate::user_functions::test_support::exact_local_value("ode_stiff_decay", binding),
        Value::Tensor(Tensor::new(vec![0.0, 1.0], vec![1, 2]).unwrap()),
        Value::Num(1.0),
        crate::builtins::common::test_support::builtin_arguments(Vec::new()),
    ))
    .unwrap();

    match out {
        Value::Tensor(t) => {
            assert_eq!(t.cols(), 1);
            let last = t.materialize_f64()[t.rows() - 1];
            assert!(last.is_finite());
            assert!(last > 0.0);
            assert!(last < 0.1);
        }
        other => panic!("unexpected output {other:?}"),
    }
}

#[test]
fn ode15s_too_many_inputs_uses_stable_identifier() {
    let err = block_on(ode15s_builtin(
        Value::FunctionHandle("stiff_decay".into()),
        Value::Tensor(Tensor::new(vec![0.0, 1.0], vec![1, 2]).unwrap()),
        Value::Num(1.0),
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Num(1.0),
            Value::Num(2.0),
        ]),
    ))
    .expect_err("expected too many inputs error");
    assert_eq!(err.identifier(), ODE15S_ERROR_INVALID_ARGUMENT.identifier);
}

#[test]
fn ode15s_descriptor_signatures_cover_surface() {
    let labels: Vec<&str> = ODE15S_DESCRIPTOR
        .signatures
        .iter()
        .map(|signature| signature.label)
        .collect();
    assert_eq!(
        labels,
        vec![
            "y = ode15s(odefun, tspan, y0)",
            "y = ode15s(odefun, tspan, y0, options)",
            "[t, y] = ode15s(odefun, tspan, y0)",
            "[t, y] = ode15s(odefun, tspan, y0, options)",
        ]
    );
}

#[test]
fn ode15s_descriptor_errors_have_stable_codes() {
    let codes: Vec<&str> = ODE15S_DESCRIPTOR
        .errors
        .iter()
        .map(|error| error.code)
        .collect();
    assert_eq!(
        codes,
        vec![
            "RM.ODE15S.INVALID_ARGUMENT",
            "RM.ODE15S.INVALID_INPUT",
            "RM.ODE15S.INTERNAL",
        ]
    );
}
