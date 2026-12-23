use super::*;
use runmat_builtins::PLOT3_DESCRIPTOR;
async fn plot3_builtin(args: Vec<Value>) -> crate::BuiltinResult<f64> {
    super::plot3_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(args),
    )
    .await
    .map(|handles| super::super::plot::first_line_handle(&handles))
}
use crate::builtins::plotting::state::current_axes_handle_for_figure;
use crate::builtins::plotting::tests::{ensure_plot_test_env, lock_plot_registry};
use crate::builtins::plotting::{
    clear_figure, clone_figure, configure_subplot, current_figure_handle, reset_hold_state_for_run,
};
use runmat_plot::plots::PlotElement;
use runmat_value::Tensor;

fn vec_tensor(data: &[f64]) -> Tensor {
    Tensor::new(data.to_vec(), vec![data.len()]).expect("plot3 test vector")
}

#[test]
fn plot3_builds_line3_plot() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    let _ = futures::executor::block_on(plot3_builtin(vec![
        Value::Tensor(vec_tensor(&[0.0, 1.0])),
        Value::Tensor(vec_tensor(&[1.0, 2.0])),
        Value::Tensor(vec_tensor(&[2.0, 3.0])),
    ]));
    let fig = clone_figure(current_figure_handle()).unwrap();
    assert!(matches!(fig.plots().next().unwrap(), PlotElement::Line3(_)));
}

#[test]
fn plot3_supports_multiple_series_and_style_tokens() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    let _ = futures::executor::block_on(plot3_builtin(vec![
        Value::Tensor(vec_tensor(&[0.0, 1.0])),
        Value::Tensor(vec_tensor(&[1.0, 2.0])),
        Value::Tensor(vec_tensor(&[2.0, 3.0])),
        Value::String("r--".into()),
        Value::Tensor(vec_tensor(&[0.0, 1.0])),
        Value::Tensor(vec_tensor(&[2.0, 3.0])),
        Value::Tensor(vec_tensor(&[4.0, 5.0])),
        Value::String("DisplayName".into()),
        Value::String("Series B".into()),
    ]));
    let fig = clone_figure(current_figure_handle()).unwrap();
    assert_eq!(fig.plots().count(), 2);
}

#[test]
fn plot3_rejects_mismatched_lengths() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    let err = futures::executor::block_on(plot3_builtin(vec![
        Value::Tensor(vec_tensor(&[0.0, 1.0])),
        Value::Tensor(vec_tensor(&[1.0])),
        Value::Tensor(vec_tensor(&[2.0, 3.0])),
    ]))
    .unwrap_err();
    assert!(
        err.to_string().contains("same number of elements")
            || err.to_string().contains("Data length mismatch")
    );
}

#[test]
fn plot3_accepts_leading_axes_handle() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    configure_subplot(1, 2, 1).unwrap();
    let fig_handle = current_figure_handle();
    let ax = current_axes_handle_for_figure(fig_handle).unwrap();
    let _ = futures::executor::block_on(plot3_builtin(vec![
        Value::Num(ax),
        Value::Tensor(vec_tensor(&[0.0, 1.0])),
        Value::Tensor(vec_tensor(&[1.0, 2.0])),
        Value::Tensor(vec_tensor(&[2.0, 3.0])),
    ]));
    let fig = clone_figure(fig_handle).unwrap();
    assert_eq!(fig.plot_axes_indices(), &[1]);
}

#[test]
fn plot3_accepts_scalar_point() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    let _ = futures::executor::block_on(plot3_builtin(vec![
        Value::Num(1.0),
        Value::Num(2.0),
        Value::Num(3.0),
    ]));
    let fig = clone_figure(current_figure_handle()).unwrap();
    let PlotElement::Line3(line) = fig.plots().next().unwrap() else {
        panic!("expected line3")
    };
    let (x, y, z) = line.host_xyz_f64().unwrap().unwrap();
    assert_eq!(x, vec![1.0]);
    assert_eq!(y, vec![2.0]);
    assert_eq!(z, vec![3.0]);
    assert_eq!(line.line_style, LineStyle::Solid);
}

#[test]
fn plot3_rejects_marker_linespec_until_line3_markers_exist() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    let err = futures::executor::block_on(plot3_builtin(vec![
        Value::Tensor(vec_tensor(&[0.0, 1.0])),
        Value::Tensor(vec_tensor(&[1.0, 2.0])),
        Value::Tensor(vec_tensor(&[2.0, 3.0])),
        Value::String("o".into()),
    ]))
    .expect_err("plot3 marker specs should fail until rendered");
    assert!(err.message.contains("marker LineSpec"));
}

#[test]
fn plot3_applies_line_style_order_to_implicit_series_styles() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    let _ = futures::executor::block_on(plot3_builtin(vec![
        Value::Tensor(vec_tensor(&[0.0, 1.0])),
        Value::Tensor(vec_tensor(&[1.0, 2.0])),
        Value::Tensor(vec_tensor(&[2.0, 3.0])),
        Value::String("LineStyleOrder".into()),
        Value::StringArray(
            runmat_value::StringArray::new(vec!["--".into(), ":".into()], vec![1, 2]).unwrap(),
        ),
        Value::Tensor(vec_tensor(&[0.0, 1.0])),
        Value::Tensor(vec_tensor(&[2.0, 3.0])),
        Value::Tensor(vec_tensor(&[4.0, 5.0])),
    ]))
    .expect("plot3 with LineStyleOrder");
    let fig = clone_figure(current_figure_handle()).unwrap();
    let mut plots = fig.plots();
    let PlotElement::Line3(first) = plots.next().unwrap() else {
        panic!("expected first line3")
    };
    let PlotElement::Line3(second) = plots.next().unwrap() else {
        panic!("expected second line3")
    };
    assert_eq!(first.line_style, LineStyle::Dashed);
    assert_eq!(second.line_style, LineStyle::Dotted);
}

#[test]
fn plot3_descriptor_signatures_cover_supported_forms() {
    let labels: Vec<&str> = PLOT3_DESCRIPTOR
        .signatures
        .iter()
        .map(|sig| sig.label)
        .collect();
    assert!(labels.contains(&"h = plot3(X, Y, Z)"));
    assert!(labels.contains(&"h = plot3(X, Y, Z, Name, Value, ...)"));
    assert!(labels.contains(&"h = plot3(ax, X, Y, Z)"));
    assert!(labels.contains(&"h = plot3(X1, Y1, Z1, ..., Xn, Yn, Zn)"));
}

#[test]
fn plot3_missing_post_axes_input_uses_stable_identifier() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    configure_subplot(1, 2, 1).unwrap();
    let fig_handle = current_figure_handle();
    let ax = current_axes_handle_for_figure(fig_handle).unwrap();
    let err = futures::executor::block_on(plot3_builtin(vec![Value::Num(ax)]))
        .expect_err("missing post-axes data should fail");
    assert_eq!(err.identifier(), PLOT3_ERROR_INVALID_ARGUMENT.identifier);
}
