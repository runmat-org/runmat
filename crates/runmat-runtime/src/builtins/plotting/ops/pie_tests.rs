use super::*;
async fn pie_builtin(args: Vec<Value>) -> crate::BuiltinResult<f64> {
    super::pie_builtin(
        crate::context::legacy::active(),
        crate::builtins::common::test_support::builtin_arguments(args),
    )
    .await
}

use crate::builtins::plotting::tests::{ensure_plot_test_env, lock_plot_registry};
use crate::builtins::plotting::{
    clear_figure, clone_figure, configure_subplot, current_figure_handle, reset_hold_state_for_run,
};
use runmat_plot::plots::PlotElement;

fn vec_tensor(data: &[f64]) -> Tensor {
    Tensor::new(data.to_vec(), vec![data.len()]).expect("pie test vector")
}

fn int_vec_tensor(data: Vec<i16>) -> Tensor {
    Tensor::new_integer(
        runmat_value::IntegerStorage::I16(data.clone()),
        vec![data.len()],
    )
    .expect("integer tensor")
}

#[test]
fn pie_builds_chart_with_labels_and_explode() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);

    let _ = futures::executor::block_on(pie_builtin(vec![
        Value::Tensor(vec_tensor(&[1.0, 2.0, 3.0])),
        Value::Tensor(vec_tensor(&[0.0, 1.0, 0.0])),
        Value::StringArray(
            runmat_value::StringArray::new(vec!["A".into(), "B".into(), "C".into()], vec![1, 3])
                .unwrap(),
        ),
    ]));
    let fig = clone_figure(current_figure_handle()).unwrap();
    let PlotElement::Pie(pie) = fig.plots().next().unwrap() else {
        panic!("expected pie");
    };
    assert_eq!(pie.values, vec![1.0, 2.0, 3.0]);
    assert_eq!(pie.slice_labels, vec!["A", "B", "C"]);
    assert_eq!(pie.explode, vec![false, true, false]);
}

#[test]
fn pie_values_and_explode_read_typed_integer_storage_exactly() {
    let _extensions = crate::compatibility::push_runmat_extensions_enabled(true);
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);

    futures::executor::block_on(pie_builtin(vec![
        Value::Tensor(int_vec_tensor(vec![1, 2, 3])),
        Value::Tensor(int_vec_tensor(vec![0, 1, 0])),
    ]))
    .unwrap();

    let fig = clone_figure(current_figure_handle()).unwrap();
    let PlotElement::Pie(pie) = fig.plots().next().unwrap() else {
        panic!("expected pie");
    };
    assert_eq!(pie.values, vec![1.0, 2.0, 3.0]);
    assert_eq!(pie.explode, vec![false, true, false]);
}

#[test]
fn pie_supports_axes_target_and_validates_lengths() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    configure_subplot(1, 2, 1).unwrap();
    let ax = Value::Num(crate::builtins::plotting::state::encode_axes_handle(
        current_figure_handle(),
        1,
    ));

    let _ = futures::executor::block_on(pie_builtin(vec![
        ax,
        Value::Tensor(vec_tensor(&[1.0, 2.0])),
        Value::StringArray(
            runmat_value::StringArray::new(vec!["Left".into(), "Right".into()], vec![1, 2])
                .unwrap(),
        ),
    ]));
    let fig = clone_figure(current_figure_handle()).unwrap();
    assert!(matches!(fig.plots().next().unwrap(), PlotElement::Pie(_)));
    assert_eq!(fig.plot_axes_indices()[0], 1);

    let err = futures::executor::block_on(pie_builtin(vec![
        Value::Tensor(vec_tensor(&[1.0, 2.0])),
        Value::StringArray(
            runmat_value::StringArray::new(vec!["Only".into()], vec![1, 1]).unwrap(),
        ),
    ]))
    .unwrap_err();
    assert!(err.to_string().contains("labels must match values length"));
}

#[test]
fn pie_rejects_negative_values() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    let err =
        futures::executor::block_on(pie_builtin(vec![Value::Tensor(vec_tensor(&[1.0, -1.0]))]))
            .unwrap_err();
    assert!(err.to_string().contains("nonnegative"));
}

#[test]
fn pie_supports_format_string_labels_and_nonbinary_explode() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);

    let _ = futures::executor::block_on(pie_builtin(vec![
        Value::Tensor(vec_tensor(&[1.0, 2.0])),
        Value::Tensor(vec_tensor(&[0.0, 3.0])),
        Value::String("%.1f%%".into()),
    ]));
    let fig = clone_figure(current_figure_handle()).unwrap();
    let PlotElement::Pie(pie) = fig.plots().next().unwrap() else {
        panic!("expected pie");
    };
    assert_eq!(pie.explode, vec![false, true]);
    assert_eq!(pie.label_format.as_deref(), Some("%.1f%%"));
    let labels = pie
        .slice_meta()
        .into_iter()
        .map(|s| s.label)
        .collect::<Vec<_>>();
    assert_eq!(labels, vec!["33.3%", "66.7%"]);
}

#[test]
fn pie_descriptor_includes_core_signatures() {
    let labels: Vec<&str> = runmat_builtins::PIE_DESCRIPTOR
        .signatures
        .iter()
        .map(|sig| sig.label)
        .collect();
    assert!(labels.contains(&"h = pie(X)"));
    assert!(labels.contains(&"h = pie(X, explode)"));
    assert!(labels.contains(&"h = pie(X, explode, labels)"));
}

#[test]
fn pie_missing_values_uses_stable_identifier() {
    let err = futures::executor::block_on(pie_builtin(Vec::new()))
        .expect_err("expected pie argument validation error");
    assert_eq!(err.identifier(), PIE_ERROR_INVALID_ARGUMENT.identifier);
}
