use super::*;
fn parse_options(args: Vec<Value>) -> BuiltinResult<Histogram2Options> {
    super::parse_options(crate::builtins::common::test_support::builtin_arguments(
        args,
    ))
}

async fn histogram2_builtin(args: Vec<Value>) -> crate::BuiltinResult<f64> {
    super::histogram2_builtin(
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
use runmat_plot::plots::figure::PlotElement;

fn vec_tensor(values: &[f64]) -> Value {
    Value::Tensor(Tensor::new(values.to_vec(), vec![values.len(), 1]).unwrap())
}

fn int_matrix(values: Vec<i16>, rows: usize, cols: usize) -> Tensor {
    Tensor::new_integer(runmat_value::IntegerStorage::I16(values), vec![rows, cols])
        .expect("integer matrix")
}

fn double_values(tensor: &Tensor) -> &[f64] {
    tensor.as_f64_slice().expect("expected double tensor")
}

#[test]
fn histogram2_option_scalar_reads_typed_integer_storage_exactly() {
    let tensor =
        Tensor::new_integer(runmat_value::IntegerStorage::U8(vec![1]), vec![1, 1]).unwrap();

    assert_eq!(
        option_scalar(&Value::Tensor(tensor), "FaceAlpha").unwrap(),
        1.0
    );

    for bins in [Value::Num(4.0), Value::Int(runmat_value::IntValue::U8(4))] {
        let parsed = parse_options(vec![
            bins.clone(),
            Value::String("ShowEmptyBins".into()),
            Value::Bool(true),
        ])
        .expect("numeric bin count remains positional");
        assert_eq!(parsed.histcounts_args, vec![bins]);
        assert!(parsed.show_empty_bins);
    }
}

#[test]
fn histogram2_boolean_option_reads_all_integer_storage_classes_exactly() {
    let storages = [
        runmat_value::IntegerStorage::I8(vec![1]),
        runmat_value::IntegerStorage::I16(vec![1]),
        runmat_value::IntegerStorage::I32(vec![1]),
        runmat_value::IntegerStorage::I64(vec![1]),
        runmat_value::IntegerStorage::U8(vec![1]),
        runmat_value::IntegerStorage::U16(vec![1]),
        runmat_value::IntegerStorage::U32(vec![1]),
        runmat_value::IntegerStorage::U64(vec![1]),
    ];

    for storage in storages {
        let tensor = Tensor::new_integer(storage, vec![1, 1]).expect("logical");
        assert!(option_bool(&Value::Tensor(tensor), "ShowEmptyBins").expect("logical"));
    }
}

#[test]
fn histogram2_surface_values_read_typed_integer_storage_exactly() {
    let surface = build_surface_from_values(
        &int_matrix(vec![1, 2, 3, 4], 2, 2),
        &[0.0, 1.0, 2.0],
        &[0.0, 1.0, 2.0],
        Histogram2DisplayStyle::Bar3,
        true,
        1.0,
        None,
        None,
    )
    .expect("surface");

    assert_eq!(
        surface.z_data.as_ref().unwrap(),
        &vec![vec![1.0, 3.0], vec![2.0, 4.0]]
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn histogram2_retained_low_rank_data_has_two_columns() {
    for (shape, x_values, y_values) in [
        (Vec::new(), vec![0.25], vec![0.75]),
        (vec![2], vec![0.25, 1.25], vec![0.75, 1.75]),
    ] {
        let x = Value::Tensor(Tensor::new(x_values.clone(), shape.clone()).unwrap());
        let y = Value::Tensor(Tensor::new(y_values.clone(), shape).unwrap());
        let data = futures::executor::block_on(histogram2_data_value(&x, &y))
            .expect("retained histogram data");

        assert_eq!(data.shape(), &[x_values.len(), 2]);
        assert_eq!(data.rows(), x_values.len());
        assert_eq!(data.materialize_f64(), [x_values, y_values].concat());
    }
}

#[test]
fn histogram2_counts_edges_and_registers_chart_state() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);

    let handle = futures::executor::block_on(histogram2_builtin(vec![
        vec_tensor(&[0.0, 0.2, 0.8, 1.0]),
        vec_tensor(&[0.0, 0.1, 0.9, 1.0]),
        Value::Tensor(Tensor::new(vec![2.0, 2.0], vec![1, 2]).unwrap()),
    ]))
    .unwrap();
    let values = Tensor::try_from(
        &get_builtin(vec![Value::Num(handle), Value::String("Values".into())]).unwrap(),
    )
    .unwrap();
    assert_eq!(values.shape(), &[2, 2]);
    assert_eq!(double_values(&values), &[2.0, 0.0, 0.0, 2.0]);

    let figure = clone_figure(current_figure_handle()).unwrap();
    let plot = figure.plots().next().unwrap();
    let PlotElement::Surface(surface) = plot else {
        panic!("expected surface plot");
    };
    assert!(!surface.image_mode);
    assert!(!surface.flatten_z);
    assert_eq!(surface.x_data, vec![0.25, 0.75]);
    assert_eq!(surface.y_data, vec![0.25, 0.75]);
    assert_eq!(
        get_builtin(vec![
            Value::Num(handle),
            Value::String("ShowEmptyBins".into())
        ])
        .unwrap(),
        Value::Bool(false)
    );
    let data = Tensor::try_from(
        &get_builtin(vec![Value::Num(handle), Value::String("Data".into())]).unwrap(),
    )
    .unwrap();
    assert_eq!(data.shape(), &[4, 2]);
    assert_eq!(
        double_values(&data),
        &[0.0, 0.2, 0.8, 1.0, 0.0, 0.1, 0.9, 1.0]
    );
}

#[test]
fn histogram2_supports_tile_style_and_normalization() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);

    let handle = futures::executor::block_on(histogram2_builtin(vec![
        vec_tensor(&[0.0, 0.2, 0.8, 1.0]),
        vec_tensor(&[0.0, 0.1, 0.9, 1.0]),
        Value::String("NumBins".into()),
        Value::Tensor(Tensor::new(vec![2.0, 2.0], vec![1, 2]).unwrap()),
        Value::String("Normalization".into()),
        Value::String("probability".into()),
        Value::String("DisplayStyle".into()),
        Value::String("tile".into()),
        Value::String("ShowEmptyBins".into()),
        Value::String("off".into()),
        Value::String("FaceAlpha".into()),
        Value::Num(0.5),
        Value::String("DisplayName".into()),
        Value::String("density".into()),
    ]))
    .unwrap();
    let values = Tensor::try_from(
        &get_builtin(vec![Value::Num(handle), Value::String("Values".into())]).unwrap(),
    )
    .unwrap();
    assert_eq!(double_values(&values), &[0.5, 0.0, 0.0, 0.5]);
    assert!(matches!(
        get_builtin(vec![Value::Num(handle), Value::String("DisplayStyle".into())]).unwrap(),
        Value::String(style) if style == "tile"
    ));
    let figure = clone_figure(current_figure_handle()).unwrap();
    let PlotElement::Surface(surface) = figure.plots().next().unwrap() else {
        panic!("expected surface plot");
    };
    assert!(surface.image_mode);
    assert!(surface.flatten_z);
    assert_eq!(surface.alpha, 0.5);
    assert_eq!(surface.label.as_deref(), Some("density"));
}

#[test]
fn histogram2_set_updates_display_and_normalization_properties() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);

    let handle = futures::executor::block_on(histogram2_builtin(vec![
        vec_tensor(&[0.0, 0.2, 0.8, 1.0]),
        vec_tensor(&[0.0, 0.1, 0.9, 1.0]),
        Value::Tensor(Tensor::new(vec![2.0, 2.0], vec![1, 2]).unwrap()),
    ]))
    .unwrap();
    set_builtin(vec![
        Value::Num(handle),
        Value::String("Normalization".into()),
        Value::String("cdf".into()),
        Value::String("DisplayStyle".into()),
        Value::String("tile".into()),
        Value::String("ShowEmptyBins".into()),
        Value::String("off".into()),
    ])
    .unwrap();
    let values = Tensor::try_from(
        &get_builtin(vec![Value::Num(handle), Value::String("Values".into())]).unwrap(),
    )
    .unwrap();
    assert_eq!(double_values(&values), &[0.5, 0.5, 0.5, 1.0]);
    let figure = clone_figure(current_figure_handle()).unwrap();
    let PlotElement::Surface(surface) = figure.plots().next().unwrap() else {
        panic!("expected surface plot");
    };
    assert!(surface.image_mode);
}

#[test]
fn histogram2_normalization_uses_full_cardinality_and_preserves_raw_counts() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    let handle = futures::executor::block_on(histogram2_builtin(vec![
        vec_tensor(&[0.25, 1.25, 99.0, f64::NAN]),
        vec_tensor(&[0.25, 1.25, 99.0, 0.25]),
        Value::String("XBinEdges".into()),
        Value::Tensor(Tensor::new(vec![0.0, 1.0, 2.0], vec![1, 3]).unwrap()),
        Value::String("YBinEdges".into()),
        Value::Tensor(Tensor::new(vec![0.0, 1.0, 2.0], vec![1, 3]).unwrap()),
        Value::String("Normalization".into()),
        Value::String("percentage".into()),
    ]))
    .unwrap();
    let raw = Tensor::try_from(
        &get_builtin(vec![Value::Num(handle), Value::String("BinCounts".into())]).unwrap(),
    )
    .unwrap();
    let values = Tensor::try_from(
        &get_builtin(vec![Value::Num(handle), Value::String("Values".into())]).unwrap(),
    )
    .unwrap();
    assert_eq!(double_values(&raw), &[1.0, 0.0, 0.0, 1.0]);
    assert_eq!(double_values(&values), &[25.0, 0.0, 0.0, 25.0]);
}

#[test]
fn histogram2_rejects_nonscalar_face_alpha_updates() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);

    let handle = futures::executor::block_on(histogram2_builtin(vec![
        vec_tensor(&[0.0, 0.2, 0.8, 1.0]),
        vec_tensor(&[0.0, 0.1, 0.9, 1.0]),
        Value::Tensor(Tensor::new(vec![2.0, 2.0], vec![1, 2]).unwrap()),
    ]))
    .unwrap();
    let err = set_builtin(vec![
        Value::Num(handle),
        Value::String("FaceAlpha".into()),
        Value::Tensor(Tensor::new(vec![0.25, 0.5], vec![1, 2]).unwrap()),
    ])
    .expect_err("non-scalar FaceAlpha should be rejected");
    assert!(err.message.contains("FaceAlpha must be a scalar"));
}
