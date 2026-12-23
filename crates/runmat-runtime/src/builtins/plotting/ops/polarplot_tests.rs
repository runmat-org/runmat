use super::*;
fn parse_polar_series_specs(
    args: Vec<Value>,
) -> BuiltinResult<(Vec<PolarSeriesPlan>, Option<Vec<LineStyle>>)> {
    super::parse_polar_series_specs(crate::builtins::common::test_support::builtin_arguments(
        args,
    ))
}

async fn polarplot_builtin(args: Vec<Value>) -> crate::BuiltinResult<f64> {
    super::polarplot_builtin(
        crate::context::legacy::active(),
        crate::builtins::common::test_support::builtin_arguments(args),
    )
    .await
}

use crate::builtins::plotting::tests::{ensure_plot_test_env, lock_plot_registry};
use crate::builtins::plotting::{
    clone_figure, current_figure_handle, reset_hold_state_for_run, reset_plot_state,
};
use runmat_value::Tensor;

fn tensor(data: &[f64]) -> Value {
    Value::Tensor(Tensor::new(data.to_vec(), vec![data.len()]).expect("polar plot vector"))
}

#[test]
fn polar_to_cartesian_converts_theta_rho_pairs() {
    let (x, y) = polar_to_cartesian(
        &[0.0, std::f64::consts::FRAC_PI_2, std::f64::consts::PI],
        &[1.0, 2.0, 3.0],
        BUILTIN_NAME,
    )
    .unwrap();
    assert!((x[0] - 1.0).abs() < 1e-12);
    assert!(x[1].abs() < 1e-12);
    assert!((y[1] - 2.0).abs() < 1e-12);
    assert!((x[2] + 3.0).abs() < 1e-12);
}

#[test]
fn implicit_theta_spans_zero_to_two_pi() {
    let theta = implicit_theta(5);
    assert_eq!(theta[0], 0.0);
    assert!((theta[4] - std::f64::consts::TAU).abs() < 1e-12);
}

#[test]
fn parses_multiple_series_with_styles_and_name_values() {
    let (plans, _) = parse_polar_series_specs(vec![
        tensor(&[0.0, 1.0]),
        tensor(&[1.0, 2.0]),
        Value::String("r--".to_string().into()),
        tensor(&[2.0, 3.0]),
        Value::String("LineWidth".to_string().into()),
        Value::Num(2.0),
    ])
    .unwrap();
    assert_eq!(plans.len(), 2);
    assert!(plans[0].line_style_explicit);
    assert!(plans[1].appearance.line_width > 1.0);
}

#[test]
fn trailing_group_visibility_overrides_false_and_unset_does_not() {
    let (plans, _) = parse_polar_series_specs(vec![
        tensor(&[0.0, 1.0]),
        tensor(&[1.0, 2.0]),
        Value::from("Visible"),
        Value::from("off"),
        tensor(&[2.0, 3.0]),
        Value::from("Visible"),
        Value::from("on"),
    ])
    .unwrap();
    assert_eq!(plans.len(), 2);
    assert!(plans
        .iter()
        .all(|plan| plan.appearance.visible == Some(true)));
    let (plans, _) = parse_polar_series_specs(vec![
        tensor(&[0.0, 1.0]),
        tensor(&[1.0, 2.0]),
        Value::from("Visible"),
        Value::from("off"),
        tensor(&[2.0, 3.0]),
        Value::from("LineWidth"),
        Value::Num(2.0),
    ])
    .unwrap();
    assert_eq!(plans[0].appearance.visible, Some(false));
    assert_eq!(plans[1].appearance.visible, None);
}

#[test]
fn complex_input_maps_to_angle_and_radius() {
    let data = futures::executor::block_on(evaluate_polar_data(PolarSeriesInput::Complex(
        ComplexInput::Scalar(0.0, 2.0),
    )))
    .unwrap();
    assert_eq!(data.len(), 1);
    assert!((data[0].theta[0] - std::f64::consts::FRAC_PI_2).abs() < 1e-12);
    assert_eq!(data[0].rho[0], 2.0);
}

#[test]
fn matrix_rho_expands_to_column_series() {
    let rho = Tensor::new(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]).expect("polar plot matrix");
    let data = futures::executor::block_on(evaluate_polar_data(PolarSeriesInput::Rho(
        Value::Tensor(rho),
    )))
    .unwrap();
    assert_eq!(data.len(), 2);
    assert_eq!(data[0].rho, vec![1.0, 2.0]);
    assert_eq!(data[1].rho, vec![3.0, 4.0]);
    assert_eq!(data[0].theta.len(), 2);
    assert_eq!(data[1].theta.len(), 2);
}

#[test]
fn polarplot_sets_axes_metadata_and_adds_line() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_plot_state();
    reset_hold_state_for_run();

    let handle = futures::executor::block_on(polarplot_builtin(vec![
        tensor(&[0.0, std::f64::consts::FRAC_PI_2]),
        tensor(&[1.0, 2.0]),
    ]))
    .unwrap();

    let figure = clone_figure(current_figure_handle()).unwrap();
    assert!(handle.is_finite());
    assert_eq!(figure.len(), 1);
    let meta = figure.axes_metadata(0).unwrap();
    assert_eq!(meta.axes_kind, AxesKind::Polar);
    assert!(meta.axis_equal);
    assert_eq!(meta.x_limits, Some((-2.0, 2.0)));
    assert_eq!(meta.y_limits, Some((-2.0, 2.0)));
}

#[test]
fn polarplot_empty_input_creates_empty_line() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_plot_state();
    reset_hold_state_for_run();

    let empty = Value::Tensor(Tensor::new(Vec::new(), vec![0, 0]).expect("empty polar plot"));
    futures::executor::block_on(polarplot_builtin(vec![empty])).unwrap();

    let mut figure = clone_figure(current_figure_handle()).unwrap();
    assert_eq!(figure.len(), 1);
    let plot = figure.plots().next().unwrap();
    let runmat_plot::plots::PlotElement::Line(line) = plot else {
        panic!("expected line plot")
    };
    assert!(line.is_empty());
    let bounds = figure.bounds();
    assert_eq!(bounds.min.x, 0.0);
    assert_eq!(bounds.max.x, 0.0);
}

#[test]
fn polarplot_matrix_columns_and_trailing_properties_apply_to_all_lines() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_plot_state();
    reset_hold_state_for_run();

    let theta = tensor(&[0.0, std::f64::consts::FRAC_PI_2]);
    let rho = Value::Tensor(
        Tensor::new(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]).expect("polar plot matrix"),
    );
    futures::executor::block_on(polarplot_builtin(vec![
        theta,
        rho,
        Value::String("LineWidth".to_string().into()),
        Value::Num(2.0),
    ]))
    .unwrap();

    let figure = clone_figure(current_figure_handle()).unwrap();
    assert_eq!(figure.len(), 2);
    for plot in figure.plots() {
        let runmat_plot::plots::PlotElement::Line(line) = plot else {
            panic!("expected line plot")
        };
        assert_eq!(line.len(), 2);
        assert_eq!(line.line_width, 2.0);
    }
}

#[test]
fn cartesian_plot_after_polarplot_resets_axes_kind_and_limits() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_plot_state();
    reset_hold_state_for_run();

    futures::executor::block_on(polarplot_builtin(vec![
        tensor(&[0.0, std::f64::consts::FRAC_PI_2]),
        tensor(&[1.0, 2.0]),
    ]))
    .unwrap();
    futures::executor::block_on(crate::builtins::plotting::plot::plot_builtin(vec![tensor(
        &[1.0, 2.0, 3.0],
    )]))
    .unwrap();

    let figure = clone_figure(current_figure_handle()).unwrap();
    let meta = figure.axes_metadata(0).unwrap();
    assert_eq!(meta.axes_kind, AxesKind::Cartesian);
    assert_eq!(meta.x_limits, None);
    assert_eq!(meta.y_limits, None);
}
