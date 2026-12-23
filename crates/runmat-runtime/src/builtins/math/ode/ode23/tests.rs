use super::*;
use futures::executor::block_on;
use runmat_value::Tensor;
use std::sync::Arc;

#[test]
fn ode23_supports_two_output_form() {
    let runtime = crate::user_functions::test_support::exact_fixture_runtime();
    let _fixtures = crate::user_functions::test_support::install_exact_named_forwarders(
        &runtime,
        &[("decay", 551)],
    )
    .unwrap();
    let entry = runtime.enter();
    let _invoker = crate::user_functions::install_semantic_function_invoker(Some(Arc::new(
        move |function, args, _requested_outputs| {
            assert_eq!(function, 551);
            let y = match &args[1] {
                Value::Num(n) => *n,
                other => panic!("expected scalar state, got {other:?}"),
            };
            Box::pin(async move {
                crate::user_functions::test_support::rooted_single_value_sequence(Value::Num(-y))
            })
        },
    )))
    .expect("call-port scope");
    let _out_guard = crate::output_count::push_output_count(Some(2)).expect("output-count scope");
    drop(entry);

    let out = block_on(runtime.scope(ode23_builtin(
        Value::FunctionHandle("decay".into()),
        Value::Tensor(Tensor::new(vec![0.0, 0.5, 1.0], vec![1, 3]).unwrap()),
        Value::Num(1.0),
        crate::builtins::common::test_support::builtin_arguments(Vec::new()),
    )))
    .unwrap();

    match out {
        Value::OutputList(values) => {
            assert_eq!(values.len(), 2);
        }
        other => panic!("unexpected output {other:?}"),
    }
}

#[test]
fn ode23_accepts_semantic_function_handle_rhs() {
    let runtime = crate::user_functions::test_support::exact_fixture_runtime();
    let _entry = runtime.enter();
    let binding = crate::user_functions::test_support::exact_local_binding(&runtime, 55);
    let _bound = crate::user_functions::test_support::install_bound_forwarder(binding.clone());
    let _invoker = crate::user_functions::install_semantic_function_invoker(Some(Arc::new(
        move |function, args, _requested_outputs| {
            assert_eq!(function, 55);
            let y = match &args[1] {
                Value::Num(n) => *n,
                other => panic!("expected scalar state, got {other:?}"),
            };
            Box::pin(async move {
                crate::user_functions::test_support::rooted_single_value_sequence(Value::Num(-y))
            })
        },
    )))
    .expect("call-port scope");

    let out = block_on(ode23_builtin(
        crate::user_functions::test_support::exact_local_value("ode_decay", binding),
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
            assert!(last < 1.0);
        }
        other => panic!("unexpected output {other:?}"),
    }
}

#[test]
fn ode23_too_many_inputs_uses_stable_identifier() {
    let err = block_on(ode23_builtin(
        Value::FunctionHandle("decay".into()),
        Value::Tensor(Tensor::new(vec![0.0, 1.0], vec![1, 2]).unwrap()),
        Value::Num(1.0),
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Num(1.0),
            Value::Num(2.0),
        ]),
    ))
    .expect_err("expected too many inputs error");
    assert_eq!(err.identifier(), ODE23_ERROR_INVALID_ARGUMENT.identifier);
}

#[test]
fn ode23_descriptor_signatures_cover_surface() {
    let labels: Vec<&str> = ODE23_DESCRIPTOR
        .signatures
        .iter()
        .map(|signature| signature.label)
        .collect();
    assert_eq!(
        labels,
        vec![
            "y = ode23(odefun, tspan, y0)",
            "y = ode23(odefun, tspan, y0, options)",
            "[t, y] = ode23(odefun, tspan, y0)",
            "[t, y] = ode23(odefun, tspan, y0, options)",
        ]
    );
}

#[test]
fn ode23_descriptor_errors_have_stable_codes() {
    let codes: Vec<&str> = ODE23_DESCRIPTOR
        .errors
        .iter()
        .map(|error| error.code)
        .collect();
    assert_eq!(
        codes,
        vec![
            "RM.ODE23.INVALID_ARGUMENT",
            "RM.ODE23.INVALID_INPUT",
            "RM.ODE23.INTERNAL",
        ]
    );
}
