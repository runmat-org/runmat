use super::*;
use futures::executor::block_on;
use std::sync::Arc;

#[test]
fn step_scaling_uses_embedded_error_order_for_ode45() {
    let h = 0.1;
    let err = 1.0e-2;

    let next = scaled_next_step(h, err, OdeMethod::Ode45.embedded_error_order(), 1.0, None);
    let expected = h * 0.9 * err.powf(-1.0 / 5.0);
    assert!((next - expected).abs() < 1.0e-12);
}

#[test]
fn step_scaling_uses_embedded_error_order_for_ode23() {
    let h = 0.1;
    let err = 1.0e-2;

    let next = scaled_next_step(h, err, OdeMethod::Ode23.embedded_error_order(), 1.0, None);
    let expected = h * 0.9 * err.powf(-1.0 / 3.0);
    assert!((next - expected).abs() < 1.0e-12);
}

#[test]
fn scaled_error_norm_treats_nan_as_infinite_error() {
    let norm = scaled_error_norm(&[1.0], &[f64::NAN], &[f64::NAN], 1.0e-3, 1.0e-6);
    assert!(norm.is_infinite());
}

#[test]
fn ode15s_newton_step_handles_picard_unstable_stiff_decay() {
    let runtime = crate::user_functions::test_support::exact_fixture_runtime();
    let _fixtures = crate::user_functions::test_support::install_exact_named_forwarders(
        &runtime,
        &[("stiff_decay", 573)],
    )
    .unwrap();
    let entry = runtime.enter();
    let _invoker = crate::user_functions::install_semantic_function_invoker(Some(Arc::new(
        move |function, args, _requested_outputs| {
            assert_eq!(function, 573);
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
    let input = OdeInput {
        tspan: vec![0.0, 0.1],
        y0: vec![1.0],
        y_shape: vec![1, 1],
        scalar_state: true,
        extensions: super::super::ode15s::ODE_COMPATIBILITY_EXTENSIONS,
        runtime: None,
    };

    let (next, err) = block_on(runtime.scope(step_ode15s(
        "ode15s",
        &Value::FunctionHandle("stiff_decay".into()),
        0.0,
        &[1.0],
        0.1,
        &input,
    )))
    .unwrap();

    assert_eq!(next.len(), 1);
    assert!(next[0].is_finite());
    assert!(next[0] > 0.0);
    assert!(next[0] < 0.02);
    assert!(err[0].is_finite());
}
