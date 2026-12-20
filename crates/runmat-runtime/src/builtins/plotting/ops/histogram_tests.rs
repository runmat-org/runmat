use super::*;
async fn histogram_builtin(args: Vec<Value>) -> crate::BuiltinResult<f64> {
    super::histogram_builtin(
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
use runmat_value::IntegerStorage;

fn tensor_from(data: &[f64]) -> Tensor {
    Tensor::new(data.to_vec(), vec![data.len()]).expect("histogram test vector")
}

#[test]
fn histogram_accepts_edges_vector_semantics() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    let out = futures::executor::block_on(histogram_builtin(vec![
        Value::Tensor(tensor_from(&[0.1, 0.2, 0.9, 1.1])),
        Value::Tensor(Tensor::new(vec![0.0, 1.0, 2.0], vec![1, 3]).expect("histogram edges")),
    ]));
    let out = out.unwrap();
    let counts = Tensor::try_from(
        &get_builtin(vec![Value::Num(out), Value::String("Values".into())]).unwrap(),
    )
    .unwrap();
    assert_eq!(counts.as_f64_slice(), Some(&[3.0, 1.0][..]));
    let fig = clone_figure(current_figure_handle()).unwrap();
    assert!(matches!(fig.plots().next().unwrap(), PlotElement::Bar(_)));
}

#[test]
fn histogram_accepts_typed_integer_samples_at_the_histcounts_boundary() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    let samples = Tensor::new_integer(IntegerStorage::U16(vec![0, 1, 1, 2]), vec![4, 1]).unwrap();
    let out = futures::executor::block_on(histogram_builtin(vec![
        Value::Tensor(samples),
        Value::Tensor(Tensor::new(vec![0.0, 1.0, 2.0, 3.0], vec![1, 4]).unwrap()),
    ]))
    .unwrap();
    let counts = Tensor::try_from(
        &get_builtin(vec![Value::Num(out), Value::String("Values".into())]).unwrap(),
    )
    .unwrap();
    assert_eq!(counts.as_f64_slice(), Some(&[1.0, 2.0, 1.0][..]));
}

#[test]
fn histogram_retains_typed_data_and_normalizes_raw_counts_once() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    let samples = Tensor::new_integer(IntegerStorage::U16(vec![0, 1, 1, 2]), vec![4, 1]).unwrap();
    let handle = futures::executor::block_on(histogram_builtin(vec![
        Value::Tensor(samples),
        Value::Tensor(Tensor::new(vec![0.0, 1.0, 2.0, 3.0], vec![1, 4]).unwrap()),
        Value::String("Normalization".into()),
        Value::String("probability".into()),
    ]))
    .unwrap();
    let data = Tensor::try_from(
        &get_builtin(vec![Value::Num(handle), Value::String("Data".into())]).unwrap(),
    )
    .unwrap();
    assert_eq!(data.numeric_dtype(), runmat_value::NumericDType::U16);
    assert_eq!(
        data.integer_storage(),
        Some(&IntegerStorage::U16(vec![0, 1, 1, 2]))
    );
    let values = Tensor::try_from(
        &get_builtin(vec![Value::Num(handle), Value::String("Values".into())]).unwrap(),
    )
    .unwrap();
    assert_eq!(values.as_f64_slice(), Some(&[0.25, 0.5, 0.25][..]));
}

#[test]
fn histogram_supports_extended_normalizations() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    let out = futures::executor::block_on(histogram_builtin(vec![
        Value::Tensor(tensor_from(&[1.0, 2.0, 3.0])),
        Value::String("NumBins".into()),
        Value::Num(3.0),
        Value::String("Normalization".into()),
        Value::String("cdf".into()),
    ]));
    let out = out.unwrap();
    let counts = Tensor::try_from(
        &get_builtin(vec![Value::Num(out), Value::String("BinCounts".into())]).unwrap(),
    )
    .unwrap();
    assert_eq!(
        counts
            .as_f64_slice()
            .and_then(|values| values.last())
            .copied()
            .unwrap_or_default(),
        1.0
    );
}

#[test]
fn histogram_probability_uses_all_input_elements_and_keeps_raw_bin_counts() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    let handle = futures::executor::block_on(histogram_builtin(vec![
        Value::Tensor(tensor_from(&[0.25, 1.25, 99.0, f64::NAN])),
        Value::Tensor(Tensor::new(vec![0.0, 1.0, 2.0], vec![1, 3]).unwrap()),
        Value::String("Normalization".into()),
        Value::String("probability".into()),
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
    assert_eq!(raw.as_f64_slice(), Some(&[1.0, 1.0][..]));
    assert_eq!(values.as_f64_slice(), Some(&[0.25, 0.25][..]));
    let figure = clone_figure(current_figure_handle()).unwrap();
    let PlotElement::Bar(chart) = figure.plots().next().unwrap() else {
        panic!("expected bar chart");
    };
    assert_eq!(
        futures::executor::block_on(chart.export_scene_values()).unwrap(),
        vec![0.25, 0.25]
    );
}

#[test]
fn histogram_rejects_unknown_normalization_at_construction() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    let error = futures::executor::block_on(histogram_builtin(vec![
        Value::Tensor(tensor_from(&[1.0, 2.0, 3.0])),
        Value::String("Normalization".into()),
        Value::String("bogus".into()),
    ]))
    .expect_err("unknown histogram normalization");
    assert_eq!(error.identifier(), Some("RunMat:histogram:InvalidArgument"));
}

#[test]
fn histogram_supports_axes_target_and_histcounts_semantics() {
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
    let out = futures::executor::block_on(histogram_builtin(vec![
        Value::Num(ax),
        Value::Tensor(tensor_from(&[
            0.0,
            1.0,
            2.0,
            100.0,
            f64::NAN,
            f64::INFINITY,
        ])),
        Value::Tensor(Tensor::new(vec![0.0, 1.0, 2.0, 3.0], vec![1, 4]).expect("histogram edges")),
    ]))
    .unwrap();
    let counts = Tensor::try_from(
        &get_builtin(vec![Value::Num(out), Value::String("BinCounts".into())]).unwrap(),
    )
    .unwrap();
    assert_eq!(counts.as_f64_slice(), Some(&[1.0, 1.0, 1.0][..]));
    let fig = clone_figure(current_figure_handle()).unwrap();
    assert_eq!(fig.plot_axes_indices()[0], 1);
}

#[test]
fn histogram_keeps_style_args_after_positional_edges() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    let handle = futures::executor::block_on(histogram_builtin(vec![
        Value::Tensor(tensor_from(&[0.0, 0.2, 1.0, 2.0])),
        Value::Tensor(Tensor::new(vec![0.0, 1.0, 2.0, 3.0], vec![1, 4]).expect("histogram edges")),
        Value::String("DisplayName".into()),
        Value::String("angles".into()),
    ]))
    .unwrap();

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
    assert_eq!(counts.as_f64_slice(), Some(&[2.0, 1.0, 1.0][..]));
}

#[test]
fn histogram_supports_binmethod_auto_and_countdensity() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    let out = futures::executor::block_on(histogram_builtin(vec![
        Value::Tensor(tensor_from(&[1.0, 1.1, 2.0, 2.1, 2.2, 5.0])),
        Value::String("BinMethod".into()),
        Value::String("auto".into()),
        Value::String("Normalization".into()),
        Value::String("countdensity".into()),
    ]))
    .unwrap();
    let counts = Tensor::try_from(
        &get_builtin(vec![Value::Num(out), Value::String("BinCounts".into())]).unwrap(),
    )
    .unwrap();
    let counts = counts.as_f64_slice().expect("double counts");
    assert!(!counts.is_empty());
    assert!(counts.iter().all(|v| v.is_finite()));
}

#[test]
fn histogram_returns_object_handle_with_get_set_semantics() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    let handle =
        futures::executor::block_on(histogram_builtin(vec![Value::Tensor(tensor_from(&[
            1.0, 2.0, 3.0,
        ]))]))
        .unwrap();
    let ty = get_builtin(vec![Value::Num(handle), Value::String("Type".into())]).unwrap();
    assert_eq!(ty, Value::String("histogram".into()));
    set_builtin(vec![
        Value::Num(handle),
        Value::String("Normalization".into()),
        Value::String("cdf".into()),
    ])
    .unwrap();
    let norm = get_builtin(vec![
        Value::Num(handle),
        Value::String("Normalization".into()),
    ])
    .unwrap();
    assert_eq!(norm, Value::String("cdf".into()));
}

#[test]
fn histogram_supports_displayname_property() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    let handle =
        futures::executor::block_on(histogram_builtin(vec![Value::Tensor(tensor_from(&[
            1.0, 2.0, 3.0,
        ]))]))
        .unwrap();
    set_builtin(vec![
        Value::Num(handle),
        Value::String("DisplayName".into()),
        Value::String("Process A".into()),
    ])
    .unwrap();
    let display_name = get_builtin(vec![
        Value::Num(handle),
        Value::String("DisplayName".into()),
    ])
    .unwrap();
    assert_eq!(display_name, Value::String("Process A".into()));

    let props = get_builtin(vec![Value::Num(handle)]).unwrap();
    let Value::Struct(props) = props else {
        panic!("expected struct from get(handle)");
    };
    assert_eq!(
        props.fields.get("DisplayName"),
        Some(&Value::String("Process A".into()))
    );
}

#[test]
fn histogram_descriptor_includes_axes_signature() {
    let labels: Vec<&str> = runmat_builtins::HISTOGRAM_DESCRIPTOR
        .signatures
        .iter()
        .map(|sig| sig.label)
        .collect();
    assert!(labels.contains(&"h = histogram(X)"));
    assert!(labels.contains(&"h = histogram(X, bins)"));
    assert!(labels.contains(&"h = histogram(ax, X, Name, Value, ...)"));
}

#[test]
fn histogram_missing_data_uses_stable_identifier() {
    let err = futures::executor::block_on(histogram_builtin(Vec::new()))
        .expect_err("expected histogram argument validation error");
    assert_eq!(
        err.identifier(),
        HISTOGRAM_ERROR_INVALID_ARGUMENT.identifier
    );
}
