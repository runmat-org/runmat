use super::*;
async fn polarhistogram_builtin(args: Vec<Value>) -> crate::BuiltinResult<f64> {
    super::polarhistogram_builtin(
        crate::context::legacy::active(),
        crate::builtins::common::test_support::builtin_arguments(args),
    )
    .await
}

use crate::builtins::plotting::get::get_builtin;
use crate::builtins::plotting::set::set_builtin;
use crate::builtins::plotting::tests::{ensure_plot_test_env, lock_plot_registry};
use crate::builtins::plotting::{
    clear_figure, clone_figure, current_figure_handle, reset_hold_state_for_run,
};
use runmat_plot::plots::PlotElement;

fn tensor(data: &[f64]) -> Value {
    Value::Tensor(Tensor::new(data.to_vec(), vec![data.len()]).expect("polar histogram vector"))
}

#[test]
fn polarhistogram_numeric_vector_reads_typed_integer_storage_exactly() {
    let edges = Tensor::new_integer(
        runmat_value::IntegerStorage::I16(vec![-3, 0, 3]),
        vec![1, 3],
    )
    .expect("typed edge vector");

    assert_eq!(
        numeric_vector(&Value::Tensor(edges), "BinEdges").expect("numeric vector"),
        vec![-3.0, 0.0, 3.0]
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn theta_normalization_preserves_low_rank_host_geometry() {
    for (shape, samples) in [(Vec::new(), vec![0.0]), (vec![2], vec![0.0, 1.0])] {
        let input = Tensor::new(samples.clone(), shape.clone()).expect("theta tensor");
        let output = normalize_theta_tensor(input, &[]).expect("theta normalization");
        assert_eq!(output.shape(), shape);
        assert_eq!(output.materialize_f64(), samples);
    }
}

#[test]
fn polarhistogram_sets_polar_axes_and_histogram_properties() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);

    let handle = futures::executor::block_on(polarhistogram_builtin(vec![
        tensor(&[0.0, 0.2, 1.0, 2.0]),
        Value::Tensor(
            Tensor::new(vec![0.0, 1.0, 2.0, 3.0], vec![1, 4]).expect("polar histogram edges"),
        ),
    ]))
    .expect("polarhistogram");

    let figure = clone_figure(current_figure_handle()).expect("figure");
    assert_eq!(figure.axes_metadata(0).unwrap().axes_kind, AxesKind::Polar);
    let PlotElement::Bar(chart) = figure.plots().next().unwrap() else {
        panic!("expected polar histogram bar chart");
    };
    assert!(chart.is_polar_histogram());
    assert_eq!(chart.histogram_bin_edges().unwrap(), &[0.0, 1.0, 2.0, 3.0]);

    let counts = Tensor::try_from(
        &get_builtin(vec![Value::Num(handle), Value::String("BinCounts".into())]).unwrap(),
    )
    .unwrap();
    assert_eq!(
        counts.as_f64_slice().expect("double histogram counts"),
        &[2.0, 1.0, 1.0]
    );
}

#[test]
fn polarhistogram_supports_axes_target_style_and_normalization() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    let ax = crate::builtins::plotting::subplot::subplot_builtin(
        Value::Num(1.0),
        Value::Num(2.0),
        Value::Num(2.0),
    )
    .unwrap();

    let handle = futures::executor::block_on(polarhistogram_builtin(vec![
        Value::Num(ax),
        tensor(&[0.0, 0.1, 0.2, 1.0]),
        Value::String("NumBins".into()),
        Value::Num(2.0),
        Value::String("Normalization".into()),
        Value::String("probability".into()),
        Value::String("FaceColor".into()),
        Value::String("red".into()),
        Value::String("DisplayName".into()),
        Value::String("angles".into()),
    ]))
    .expect("polarhistogram");

    let figure = clone_figure(current_figure_handle()).expect("figure");
    assert_eq!(figure.plot_axes_indices()[0], 1);
    assert_eq!(figure.axes_metadata(1).unwrap().axes_kind, AxesKind::Polar);
    let display_name = get_builtin(vec![
        Value::Num(handle),
        Value::String("DisplayName".into()),
    ])
    .unwrap();
    assert_eq!(display_name, Value::String("angles".into()));
    let counts = Tensor::try_from(
        &get_builtin(vec![Value::Num(handle), Value::String("BinCounts".into())]).unwrap(),
    )
    .unwrap();
    assert!(
        (counts
            .as_f64_slice()
            .expect("double histogram counts")
            .iter()
            .sum::<f64>()
            - 1.0)
            .abs()
            < 1e-12
    );
}

#[test]
fn polarhistogram_wraps_angles_and_drops_nonfinite_values() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);

    let handle = futures::executor::block_on(polarhistogram_builtin(vec![
        tensor(&[
            0.0,
            std::f64::consts::TAU,
            -std::f64::consts::TAU,
            f64::NAN,
            f64::INFINITY,
            1.5 * std::f64::consts::PI,
        ]),
        Value::String("BinEdges".into()),
        tensor(&[0.0, std::f64::consts::PI, std::f64::consts::TAU]),
    ]))
    .expect("polarhistogram");

    let counts = Tensor::try_from(
        &get_builtin(vec![Value::Num(handle), Value::String("BinCounts".into())]).unwrap(),
    )
    .unwrap();
    assert_eq!(
        counts.as_f64_slice().expect("double histogram counts"),
        &[3.0, 1.0]
    );

    let data = Tensor::try_from(
        &get_builtin(vec![Value::Num(handle), Value::String("Data".into())]).unwrap(),
    )
    .unwrap();
    let data = data.as_f64_slice().expect("double histogram data");
    assert_eq!(data[0], 0.0);
    assert_eq!(data[1], 0.0);
    assert_eq!(data[2], 0.0);
    assert!(data[3].is_nan());
    assert!(data[4].is_nan());
}

#[test]
fn polarhistogram_supports_manual_bin_counts() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);

    let handle = futures::executor::block_on(polarhistogram_builtin(vec![
        Value::String("BinEdges".into()),
        tensor(&[0.0, std::f64::consts::PI, std::f64::consts::TAU]),
        Value::String("BinCounts".into()),
        tensor(&[4.0, 2.0]),
        Value::String("DisplayStyle".into()),
        Value::String("stairs".into()),
    ]))
    .expect("polarhistogram");

    let counts = Tensor::try_from(
        &get_builtin(vec![Value::Num(handle), Value::String("BinCounts".into())]).unwrap(),
    )
    .unwrap();
    assert_eq!(
        counts.as_f64_slice().expect("double histogram counts"),
        &[4.0, 2.0]
    );
    assert_eq!(
        get_builtin(vec![
            Value::Num(handle),
            Value::String("DisplayStyle".into())
        ])
        .unwrap(),
        Value::String("stairs".into())
    );
    let data = Tensor::try_from(
        &get_builtin(vec![Value::Num(handle), Value::String("Data".into())]).unwrap(),
    )
    .unwrap();
    assert!(data.is_empty());
}

#[test]
fn polarhistogram_exposes_and_updates_histogram_properties() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);

    let handle = futures::executor::block_on(polarhistogram_builtin(vec![
        tensor(&[0.0, 0.1, 2.0]),
        Value::String("BinEdges".into()),
        tensor(&[0.0, 1.0, 3.0]),
        Value::String("FaceAlpha".into()),
        Value::Num(0.25),
    ]))
    .expect("polarhistogram");

    assert_eq!(
        get_builtin(vec![
            Value::Num(handle),
            Value::String("DisplayStyle".into())
        ])
        .unwrap(),
        Value::String("bar".into())
    );
    assert_eq!(
        get_builtin(vec![Value::Num(handle), Value::String("FaceAlpha".into())]).unwrap(),
        Value::Num(0.25)
    );

    set_builtin(vec![
        Value::Num(handle),
        Value::String("DisplayStyle".into()),
        Value::String("stairs".into()),
        Value::String("FaceAlpha".into()),
        Value::Num(0.5),
        Value::String("FaceColor".into()),
        Value::String("red".into()),
        Value::String("EdgeColor".into()),
        Value::String("none".into()),
    ])
    .unwrap();
    assert_eq!(
        get_builtin(vec![
            Value::Num(handle),
            Value::String("DisplayStyle".into())
        ])
        .unwrap(),
        Value::String("stairs".into())
    );
    assert_eq!(
        get_builtin(vec![Value::Num(handle), Value::String("FaceColor".into())]).unwrap(),
        Value::String("red".into())
    );
    assert_eq!(
        get_builtin(vec![Value::Num(handle), Value::String("EdgeColor".into())]).unwrap(),
        Value::String("none".into())
    );
    assert_eq!(
        get_builtin(vec![Value::Num(handle), Value::String("FaceAlpha".into())]).unwrap(),
        Value::Num(0.5)
    );

    let values = Tensor::try_from(
        &get_builtin(vec![Value::Num(handle), Value::String("Values".into())]).unwrap(),
    )
    .unwrap();
    assert_eq!(
        values.as_f64_slice().expect("double histogram values"),
        &[2.0, 1.0]
    );
    let bin_width =
        get_builtin(vec![Value::Num(handle), Value::String("BinWidth".into())]).unwrap();
    assert_eq!(bin_width, Value::Num(1.0));
    let limits = Tensor::try_from(
        &get_builtin(vec![Value::Num(handle), Value::String("BinLimits".into())]).unwrap(),
    )
    .unwrap();
    assert_eq!(
        limits.as_f64_slice().expect("double histogram limits"),
        &[0.0, 3.0]
    );

    let figure = clone_figure(current_figure_handle()).expect("figure");
    let PlotElement::Bar(chart) = figure.plots().next().unwrap() else {
        panic!("expected polar histogram bar chart");
    };
    assert_eq!(
        chart.polar_histogram_display_style(),
        PolarHistogramDisplayStyle::Stairs
    );
}

#[test]
fn polarhistogram_rejects_empty_arguments() {
    let err = futures::executor::block_on(polarhistogram_builtin(Vec::new()))
        .expect_err("missing input should fail");
    assert_eq!(
        err.identifier(),
        Some("RunMat:polarhistogram:InvalidArgument")
    );
}
