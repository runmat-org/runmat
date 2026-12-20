use super::*;
async fn plotyy_builtin(args: Vec<Value>) -> crate::BuiltinResult<Value> {
    super::plotyy_builtin(
        crate::context::legacy::active(),
        crate::builtins::common::test_support::builtin_arguments(args),
    )
    .await
}

use crate::builtins::plotting::get::get_builtin;
use crate::builtins::plotting::tests::{ensure_plot_test_env, lock_plot_registry};
use crate::builtins::plotting::{clear_figure, current_axes_state, reset_hold_state_for_run};
use futures::executor::block_on;

fn setup() -> crate::builtins::plotting::PlotTestLockGuard {
    let guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    guard
}

fn tensor(data: &[f64]) -> Value {
    Value::Tensor(Tensor::new(data.to_vec(), vec![1, data.len()]).expect("plotyy row vector"))
}

#[test]
fn plotyy_returns_axes_by_default_and_sets_axis_locations() {
    let _guard = setup();
    let out = block_on(plotyy_builtin(vec![
        tensor(&[1.0, 2.0, 3.0]),
        tensor(&[10.0, 20.0, 30.0]),
        tensor(&[1.0, 2.0, 3.0]),
        tensor(&[100.0, 400.0, 900.0]),
    ]))
    .unwrap();
    let Value::Tensor(ax) = out else {
        panic!("expected axes handle vector");
    };
    assert_eq!(ax.materialize_f64().len(), 2);
    let left_location = get_builtin(vec![
        Value::Num(ax.materialize_f64()[0]),
        Value::String("YAxisLocation".into()),
    ])
    .unwrap();
    let right_location = get_builtin(vec![
        Value::Num(ax.materialize_f64()[1]),
        Value::String("YAxisLocation".into()),
    ])
    .unwrap();
    assert_eq!(left_location, Value::String("left".into()));
    assert_eq!(right_location, Value::String("right".into()));
    assert_eq!(current_axes_state().active_index, 0);
}

#[test]
fn plotyy_returns_three_outputs_when_requested() {
    let _guard = setup();
    let _outputs = crate::output_count::push_output_count(Some(3)).expect("output-count scope");
    let out = block_on(plotyy_builtin(vec![
        tensor(&[1.0, 2.0]),
        tensor(&[3.0, 4.0]),
        tensor(&[1.0, 2.0]),
        tensor(&[30.0, 40.0]),
    ]))
    .unwrap();
    let Value::OutputList(values) = out else {
        panic!("expected output list");
    };
    assert_eq!(values.len(), 3);
    assert!(matches!(&values[0], Value::Tensor(ax) if ax.materialize_f64().len() == 2));
    assert!(matches!(&values[1], Value::Num(_) | Value::Tensor(_)));
    assert!(matches!(&values[2], Value::Num(_) | Value::Tensor(_)));
}

#[test]
fn plotyy_function_selectors_set_log_modes_per_axes() {
    let _guard = setup();
    let out = block_on(plotyy_builtin(vec![
        tensor(&[1.0, 10.0]),
        tensor(&[3.0, 4.0]),
        tensor(&[1.0, 10.0]),
        tensor(&[30.0, 40.0]),
        Value::String("semilogx".into()),
        Value::String("semilogy".into()),
    ]))
    .unwrap();
    let Value::Tensor(ax) = out else {
        panic!("expected axes handle vector");
    };
    assert_eq!(
        get_builtin(vec![
            Value::Num(ax.materialize_f64()[0]),
            Value::String("XScale".into())
        ])
        .unwrap(),
        Value::String("log".into())
    );
    assert_eq!(
        get_builtin(vec![
            Value::Num(ax.materialize_f64()[0]),
            Value::String("YScale".into())
        ])
        .unwrap(),
        Value::String("linear".into())
    );
    assert_eq!(
        get_builtin(vec![
            Value::Num(ax.materialize_f64()[1]),
            Value::String("XScale".into())
        ])
        .unwrap(),
        Value::String("linear".into())
    );
    assert_eq!(
        get_builtin(vec![
            Value::Num(ax.materialize_f64()[1]),
            Value::String("YScale".into())
        ])
        .unwrap(),
        Value::String("log".into())
    );
}
