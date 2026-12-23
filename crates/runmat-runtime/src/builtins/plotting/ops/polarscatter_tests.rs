use super::*;
async fn polarscatter_builtin(args: Vec<Value>) -> crate::BuiltinResult<Value> {
    super::polarscatter_builtin(
        crate::context::legacy::active(),
        crate::builtins::common::test_support::builtin_arguments(args),
    )
    .await
}

use crate::builtins::plotting::get::get_builtin;
use crate::builtins::plotting::point::marker_area_points2_to_diameter_px;
use crate::builtins::plotting::set::set_builtin;
use crate::builtins::plotting::tests::{ensure_plot_test_env, lock_plot_registry};
use crate::builtins::plotting::{
    clone_figure, current_figure_handle, reset_hold_state_for_run, reset_plot_state,
};
use runmat_value::{IntegerStorage, NumericDType, Tensor};

fn tensor(data: &[f64], rows: usize, cols: usize) -> Value {
    Value::Tensor(Tensor::new(data.to_vec(), vec![rows, cols]).expect("polar scatter tensor"))
}

fn cleared_int_tensor(storage: IntegerStorage, rows: usize, cols: usize) -> Value {
    let tensor = Tensor::new_integer(storage, vec![rows, cols]).expect("integer tensor");
    Value::Tensor(tensor)
}

#[test]
fn series_style_value_reads_typed_integer_matrix_length_without_mirror() {
    let value = cleared_int_tensor(IntegerStorage::U8(vec![10, 20, 30, 40]), 2, 2);
    let series = series_style_value(&value, 1, 2, 2, false).unwrap();

    let Value::Tensor(tensor) = series else {
        panic!("expected tensor");
    };
    assert_eq!(tensor.materialize_f64(), vec![30.0, 40.0]);
    assert_eq!(tensor.numeric_dtype(), NumericDType::U8);
    assert_eq!(
        tensor.integer_storage(),
        Some(&IntegerStorage::U8(vec![30, 40]))
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn polarscatter_preserves_rank_zero_and_rank_one_style_boundaries() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();

    for (size, expected_sizes) in [
        (
            Value::Tensor(Tensor::new(vec![25.0], Vec::new()).unwrap()),
            Some(vec![
                marker_area_points2_to_diameter_px(25.0),
                marker_area_points2_to_diameter_px(25.0),
            ]),
        ),
        (
            Value::Tensor(Tensor::new(vec![10.0, 20.0], vec![2]).unwrap()),
            Some(vec![
                marker_area_points2_to_diameter_px(10.0),
                marker_area_points2_to_diameter_px(20.0),
            ]),
        ),
    ] {
        reset_plot_state();
        reset_hold_state_for_run();
        futures::executor::block_on(polarscatter_builtin(vec![
            tensor(&[0.0, 1.0], 1, 2),
            tensor(&[1.0, 2.0, 3.0, 4.0], 2, 2),
            size,
        ]))
        .expect("polarscatter style rank boundary");

        let figure = clone_figure(current_figure_handle()).expect("figure");
        assert_eq!(figure.plots().count(), 2);
        for plot in figure.plots() {
            let runmat_plot::plots::PlotElement::Scatter(scatter) = plot else {
                panic!("expected scatter plot");
            };
            let rendered_sizes: Vec<_> = (0..scatter.len())
                .map(|index| {
                    scatter
                        .per_point_sizes
                        .as_ref()
                        .map_or(scatter.marker_size, |sizes| sizes[index])
                })
                .collect();
            assert_eq!(Some(rendered_sizes), expected_sizes);
        }
    }
}

#[test]
fn polarscatter_sets_polar_axes_and_preserves_source_data() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_plot_state();
    reset_hold_state_for_run();

    let handle = futures::executor::block_on(polarscatter_builtin(vec![
        tensor(&[0.0, std::f64::consts::FRAC_PI_2], 1, 2),
        tensor(&[1.0, 2.0], 2, 1),
        Value::Num(64.0),
        Value::String("filled".into()),
    ]))
    .expect("polarscatter");
    let Value::Num(handle) = handle else {
        panic!("expected scalar handle");
    };
    let figure = clone_figure(current_figure_handle()).expect("figure");
    let meta = figure.axes_metadata(0).expect("axes metadata");
    assert_eq!(meta.axes_kind, AxesKind::Polar);
    let theta = get_builtin(vec![Value::Num(handle), Value::String("ThetaData".into())])
        .expect("theta data");
    let Value::Tensor(theta) = theta else {
        panic!("expected theta tensor");
    };
    assert_eq!(
        theta.materialize_f64(),
        vec![0.0, std::f64::consts::FRAC_PI_2]
    );
    let r = get_builtin(vec![Value::Num(handle), Value::String("RData".into())]).expect("r data");
    let Value::Tensor(r) = r else {
        panic!("expected r tensor");
    };
    assert_eq!(r.materialize_f64(), vec![1.0, 2.0]);
}

#[test]
fn matrix_inputs_return_one_handle_per_column_and_slice_sizes() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_plot_state();
    reset_hold_state_for_run();

    let out = futures::executor::block_on(polarscatter_builtin(vec![
        tensor(&[0.0, 1.0], 1, 2),
        tensor(&[1.0, 2.0, 3.0, 4.0], 2, 2),
        tensor(&[10.0, 20.0, 30.0, 40.0], 2, 2),
    ]))
    .expect("polarscatter matrix");
    let Value::Tensor(handles) = out else {
        panic!("expected handle vector");
    };
    assert_eq!(handles.materialize_f64().len(), 2);
    let figure = clone_figure(current_figure_handle()).expect("figure");
    assert_eq!(figure.plots().count(), 2);
    let size_vectors: Vec<Vec<f32>> = figure
        .plots()
        .map(|plot| {
            let runmat_plot::plots::PlotElement::Scatter(scatter) = plot else {
                panic!("expected scatter plot");
            };
            scatter.per_point_sizes.clone().expect("per-point sizes")
        })
        .collect();
    assert_eq!(
        size_vectors[0],
        vec![
            marker_area_points2_to_diameter_px(10.0),
            marker_area_points2_to_diameter_px(20.0)
        ]
    );
    assert_eq!(
        size_vectors[1],
        vec![
            marker_area_points2_to_diameter_px(30.0),
            marker_area_points2_to_diameter_px(40.0)
        ]
    );
}

#[test]
fn matrix_color_argument_slices_per_series_before_rgb_interpretation() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_plot_state();
    reset_hold_state_for_run();

    futures::executor::block_on(polarscatter_builtin(vec![
        tensor(&[0.0, 1.0], 1, 2),
        tensor(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2, 3),
        Value::Num(36.0),
        tensor(&[10.0, 20.0, 30.0, 40.0, 50.0, 60.0], 2, 3),
    ]))
    .expect("polarscatter matrix colors");

    let figure = clone_figure(current_figure_handle()).expect("figure");
    let color_values: Vec<Vec<f64>> = figure
        .plots()
        .map(|plot| {
            let runmat_plot::plots::PlotElement::Scatter(scatter) = plot else {
                panic!("expected scatter plot");
            };
            scatter
                .color_values
                .clone()
                .expect("per-point color values")
        })
        .collect();
    assert_eq!(
        color_values,
        vec![vec![10.0, 20.0], vec![30.0, 40.0], vec![50.0, 60.0]]
    );
}

#[test]
fn setting_theta_or_r_data_updates_cartesian_data() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_plot_state();
    reset_hold_state_for_run();

    let handle = futures::executor::block_on(polarscatter_builtin(vec![
        tensor(&[0.0], 1, 1),
        tensor(&[1.0], 1, 1),
    ]))
    .expect("polarscatter");
    let Value::Num(handle) = handle else {
        panic!("expected handle");
    };
    set_builtin(vec![
        Value::Num(handle),
        Value::String("ThetaData".into()),
        Value::Num(std::f64::consts::FRAC_PI_2),
    ])
    .expect("set theta");
    set_builtin(vec![
        Value::Num(handle),
        Value::String("RData".into()),
        Value::Num(2.0),
    ])
    .expect("set r");
    let x = get_builtin(vec![Value::Num(handle), Value::String("XData".into())]).expect("x data");
    let y = get_builtin(vec![Value::Num(handle), Value::String("YData".into())]).expect("y data");
    let Value::Tensor(x) = x else {
        panic!("expected x tensor");
    };
    let Value::Tensor(y) = y else {
        panic!("expected y tensor");
    };
    assert!(x.materialize_f64()[0].abs() < 1e-12);
    assert!((y.materialize_f64()[0] - 2.0).abs() < 1e-12);
}

#[test]
fn expanding_polar_data_clears_stale_per_point_style_vectors() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_plot_state();
    reset_hold_state_for_run();

    let handle = futures::executor::block_on(polarscatter_builtin(vec![
        tensor(&[0.0], 1, 1),
        tensor(&[1.0], 1, 1),
        Value::Num(25.0),
        tensor(&[7.0], 1, 1),
    ]))
    .expect("polarscatter");
    let Value::Num(handle) = handle else {
        panic!("expected handle");
    };
    set_builtin(vec![
        Value::Num(handle),
        Value::String("ThetaData".into()),
        tensor(&[0.0, std::f64::consts::FRAC_PI_2], 1, 2),
        Value::String("RData".into()),
        tensor(&[1.0, 2.0], 1, 2),
    ])
    .expect("set expanded polar data");

    let figure = clone_figure(current_figure_handle()).expect("figure");
    let Some(runmat_plot::plots::PlotElement::Scatter(scatter)) = figure.plots().next() else {
        panic!("expected scatter plot");
    };
    assert_eq!(scatter.host_xy_f64().unwrap().unwrap().0.len(), 2);
    assert!(scatter.per_point_colors.is_none());
    assert!(scatter.color_values.is_none());
}

#[test]
fn descriptor_covers_matlab_compatible_forms() {
    let labels: Vec<&str> = runmat_builtins::POLARSCATTER_DESCRIPTOR
        .signatures
        .iter()
        .map(|sig| sig.label)
        .collect();
    assert!(labels.contains(&"ps = polarscatter(theta, rho)"));
    assert!(labels.contains(&"ps = polarscatter(theta, rho, sz, c)"));
    assert!(labels.contains(&"ps = polarscatter(___, 'filled', Name, Value)"));
    assert!(labels.contains(&"ps = polarscatter(pax, ___)"));
}
