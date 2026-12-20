use runmat_builtins::SEMILOGY_DESCRIPTOR;
async fn semilogy_builtin(args: Vec<Value>) -> crate::BuiltinResult<f64> {
    super::semilogy_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(args),
    )
    .await
    .map(|handles| super::super::plot::first_line_handle(&handles))
}
use crate::builtins::plotting::state::current_axes_handle_for_figure;
use crate::builtins::plotting::tests::{ensure_plot_test_env, lock_plot_registry};
use crate::builtins::plotting::{clear_figure, clone_figure, reset_hold_state_for_run};
use crate::builtins::plotting::{configure_subplot, current_figure_handle};
use runmat_value::{Tensor, Value};

fn tensor_from(data: &[f64]) -> Tensor {
    Tensor::new(data.to_vec(), vec![data.len()]).expect("semilogy test vector")
}

#[test]
fn semilogy_sets_y_log_on_active_axes() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);

    let _ = futures::executor::block_on(semilogy_builtin(vec![Value::Tensor(tensor_from(&[
        1.0, 10.0, 100.0,
    ]))]));
    let fig = clone_figure(crate::builtins::plotting::current_figure_handle()).unwrap();
    let meta = fig.axes_metadata(0).unwrap();
    assert!(!meta.x_log);
    assert!(meta.y_log);
}

#[test]
fn semilogy_accepts_leading_axes_handle() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    configure_subplot(1, 2, 1).unwrap();
    let fig_handle = current_figure_handle();
    let ax = current_axes_handle_for_figure(fig_handle).unwrap();

    let _ = futures::executor::block_on(semilogy_builtin(vec![
        Value::Num(ax),
        Value::Tensor(tensor_from(&[1.0, 10.0])),
    ]));
    let fig = clone_figure(fig_handle).unwrap();
    assert!(fig.axes_metadata(1).unwrap().y_log);
    assert_eq!(fig.plot_axes_indices(), &[1]);
}

#[test]
fn semilogy_descriptor_signatures_cover_core_forms() {
    let labels: Vec<&str> = SEMILOGY_DESCRIPTOR
        .signatures
        .iter()
        .map(|sig| sig.label)
        .collect();
    assert!(labels.contains(&"h = semilogy(Y)"));
    assert!(labels.contains(&"h = semilogy(X, Y)"));
    assert!(labels.contains(&"h = semilogy(args...)"));
}
