use super::*;
use runmat_builtins::LINE_DESCRIPTOR;
async fn line_builtin(args: Vec<Value>) -> crate::BuiltinResult<Value> {
    super::line_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(args),
    )
    .await
}
use crate::builtins::plotting::get::get_builtin;
use crate::builtins::plotting::plot::plot_builtin;
use crate::builtins::plotting::set::set_builtin;
use crate::builtins::plotting::state::PlotTestLockGuard;
use crate::builtins::plotting::tests::{ensure_plot_test_env, lock_plot_registry};
use crate::builtins::plotting::{clone_figure, configure_subplot, current_figure_handle};
use futures::executor::block_on;
use runmat_plot::plots::PlotElement;
use runmat_value::IntegerStorage;
use runmat_value::NumericStorage;

fn setup() -> PlotTestLockGuard {
    let guard = lock_plot_registry();
    ensure_plot_test_env();
    crate::builtins::plotting::reset_plot_state();
    guard
}

fn tensor(data: &[f64], rows: usize, cols: usize) -> Value {
    Value::Tensor(Tensor::new(data.to_vec(), vec![rows, cols]).expect("line test tensor"))
}

fn cleared_int_tensor(storage: IntegerStorage, rows: usize, cols: usize) -> Tensor {
    Tensor::new_integer(storage, vec![rows, cols]).expect("integer tensor")
}

#[test]
fn descriptor_lists_common_forms() {
    let labels = LINE_DESCRIPTOR
        .signatures
        .iter()
        .map(|sig| sig.label)
        .collect::<Vec<_>>();
    assert!(labels.contains(&"h = line(X, Y)"));
    assert!(labels.contains(&"h = line(X, Y, Z)"));
    assert!(labels.contains(&"h = line(Name, Value, ...)"));
}

#[test]
fn expand_xy_series_reads_typed_integer_storage_without_mirror() {
    let x = cleared_int_tensor(IntegerStorage::I16(vec![1, 2]), 1, 2);
    let y = cleared_int_tensor(IntegerStorage::I16(vec![10, 20, 30, 40]), 2, 2);

    let series = expand_xy_series(&x, &y).expect("series");

    assert_eq!(series.len(), 2);
    assert_eq!(series[0].0.storage(), &NumericStorage::I16(vec![1, 2]));
    assert_eq!(series[0].1.storage(), &NumericStorage::I16(vec![10, 20]));
    assert_eq!(series[1].1.storage(), &NumericStorage::I16(vec![30, 40]));
}

#[test]
fn line_appends_without_requiring_hold_on() {
    let _guard = setup();
    let _ = block_on(plot_builtin(vec![tensor(&[1.0, 2.0], 1, 2)])).unwrap();
    let h = block_on(line_builtin(vec![
        tensor(&[1.0, 2.0], 1, 2),
        tensor(&[3.0, 4.0], 1, 2),
        Value::String("Color".into()),
        Value::String("r".into()),
    ]))
    .unwrap();
    assert!(matches!(h, Value::Num(_)));
    let fig = clone_figure(current_figure_handle()).unwrap();
    assert_eq!(fig.plots().count(), 2);
}

#[test]
fn line_property_constructor_creates_styled_handle() {
    let _guard = setup();
    let h = block_on(line_builtin(vec![
        Value::String("XData".into()),
        tensor(&[1.0, 2.0, 3.0], 1, 3),
        Value::String("YData".into()),
        tensor(&[4.0, 5.0, 6.0], 1, 3),
        Value::String("LineWidth".into()),
        Value::Num(3.0),
        Value::String("DisplayName".into()),
        Value::String("trace".into()),
    ]))
    .unwrap();
    let Value::Num(handle) = h else {
        panic!("expected scalar handle");
    };
    assert_eq!(
        get_builtin(vec![
            Value::Num(handle),
            Value::String("DisplayName".into())
        ])
        .unwrap(),
        Value::String("trace".into())
    );
    assert_eq!(
        get_builtin(vec![Value::Num(handle), Value::String("LineWidth".into())]).unwrap(),
        Value::Num(3.0)
    );
}

#[test]
fn line_default_display_name_is_empty() {
    let _guard = setup();
    let h = block_on(line_builtin(vec![
        tensor(&[1.0, 2.0], 1, 2),
        tensor(&[3.0, 4.0], 1, 2),
    ]))
    .unwrap();
    let Value::Num(handle) = h else {
        panic!("expected scalar handle");
    };
    assert_eq!(
        get_builtin(vec![
            Value::Num(handle),
            Value::String("DisplayName".into())
        ])
        .unwrap(),
        Value::String(String::new().into())
    );
}

#[test]
fn line_constructor_accepts_parent_and_visible_properties() {
    let _guard = setup();
    configure_subplot(1, 2, 1).unwrap();
    let first_axes =
        crate::builtins::plotting::state::current_axes_handle_for_figure(current_figure_handle())
            .unwrap();
    configure_subplot(1, 2, 0).unwrap();
    let h = block_on(line_builtin(vec![
        tensor(&[1.0, 2.0], 1, 2),
        tensor(&[3.0, 4.0], 1, 2),
        Value::String("Parent".into()),
        Value::Num(first_axes),
        Value::String("Visible".into()),
        Value::String("off".into()),
    ]))
    .unwrap();
    let Value::Num(handle) = h else {
        panic!("expected scalar handle");
    };
    assert_eq!(
        get_builtin(vec![Value::Num(handle), Value::String("Visible".into())]).unwrap(),
        Value::String("off".into())
    );
    let parent = get_builtin(vec![Value::Num(handle), Value::String("Parent".into())]).unwrap();
    assert_eq!(parent, Value::Num(first_axes));
}

#[test]
fn line_set_xdata_ydata_resizes_atomically() {
    let _guard = setup();
    let h = block_on(line_builtin(vec![
        tensor(&[1.0, 2.0, 3.0], 1, 3),
        tensor(&[4.0, 5.0, 6.0], 1, 3),
    ]))
    .unwrap();
    let Value::Num(handle) = h else {
        panic!("expected scalar handle");
    };
    set_builtin(vec![
        Value::Num(handle),
        Value::String("XData".into()),
        tensor(&[7.0, 8.0, 9.0, 10.0], 1, 4),
        Value::String("YData".into()),
        tensor(&[1.0, 2.0, 3.0, 4.0], 1, 4),
    ])
    .unwrap();
    let x = get_builtin(vec![Value::Num(handle), Value::String("XData".into())]).unwrap();
    let Value::Tensor(x) = x else {
        panic!("expected XData tensor");
    };
    assert_eq!(x.materialize_f64(), vec![7.0, 8.0, 9.0, 10.0]);
}

#[test]
fn line_constructor_get_and_set_preserve_wide_uint64_data() {
    let _guard = setup();
    let wide = 9_007_199_254_740_993_u64;
    let x = Value::Tensor(
        Tensor::new_integer(IntegerStorage::U64(vec![wide, wide + 1]), vec![1, 2]).unwrap(),
    );
    let y = Value::Tensor(
        Tensor::new_integer(IntegerStorage::U64(vec![wide + 2, wide + 3]), vec![1, 2]).unwrap(),
    );
    let Value::Num(handle) = block_on(line_builtin(vec![x, y])).unwrap() else {
        panic!("expected scalar handle")
    };

    let Value::Tensor(x_data) =
        get_builtin(vec![Value::Num(handle), Value::from("XData")]).unwrap()
    else {
        panic!("expected XData tensor")
    };
    assert_eq!(
        x_data.integer_storage(),
        Some(&IntegerStorage::U64(vec![wide, wide + 1]))
    );

    let replacement = Value::Tensor(
        Tensor::new_integer(IntegerStorage::U64(vec![wide + 4, wide + 5]), vec![1, 2]).unwrap(),
    );
    set_builtin(vec![Value::Num(handle), Value::from("XData"), replacement]).unwrap();
    let Value::Tensor(x_data) =
        get_builtin(vec![Value::Num(handle), Value::from("XData")]).unwrap()
    else {
        panic!("expected XData tensor")
    };
    assert_eq!(
        x_data.integer_storage(),
        Some(&IntegerStorage::U64(vec![wide + 4, wide + 5]))
    );
}

#[test]
fn line_set_single_data_property_rejects_length_mismatch() {
    let _guard = setup();
    let h = block_on(line_builtin(vec![
        tensor(&[1.0, 2.0, 3.0], 1, 3),
        tensor(&[4.0, 5.0, 6.0], 1, 3),
    ]))
    .unwrap();
    let Value::Num(handle) = h else {
        panic!("expected scalar handle");
    };
    let err = set_builtin(vec![
        Value::Num(handle),
        Value::String("XData".into()),
        tensor(&[7.0, 8.0, 9.0, 10.0], 1, 4),
    ])
    .expect_err("single mismatched XData update should fail");
    assert!(err.to_string().contains("same number of elements"));
}

#[test]
fn line_matrix_inputs_create_one_handle_per_column() {
    let _guard = setup();
    let handles = block_on(line_builtin(vec![
        tensor(&[1.0, 2.0, 1.0, 2.0], 2, 2),
        tensor(&[3.0, 4.0, 5.0, 6.0], 2, 2),
    ]))
    .unwrap();
    let Value::Tensor(handles) = handles else {
        panic!("expected handle row vector");
    };
    assert_eq!(handles.materialize_f64().len(), 2);
    let fig = clone_figure(current_figure_handle()).unwrap();
    assert_eq!(fig.plots().count(), 2);
}

#[test]
fn line_xyz_creates_line3_object() {
    let _guard = setup();
    let _ = block_on(line_builtin(vec![
        tensor(&[1.0, 2.0], 1, 2),
        tensor(&[3.0, 4.0], 1, 2),
        tensor(&[5.0, 6.0], 1, 2),
    ]))
    .unwrap();
    let fig = clone_figure(current_figure_handle()).unwrap();
    assert!(matches!(fig.plots().next().unwrap(), PlotElement::Line3(_)));
}

#[test]
fn line3_set_xyzdata_resizes_atomically() {
    let _guard = setup();
    let h = block_on(line_builtin(vec![
        tensor(&[1.0, 2.0], 1, 2),
        tensor(&[3.0, 4.0], 1, 2),
        tensor(&[5.0, 6.0], 1, 2),
    ]))
    .unwrap();
    let Value::Num(handle) = h else {
        panic!("expected scalar handle");
    };
    set_builtin(vec![
        Value::Num(handle),
        Value::String("XData".into()),
        tensor(&[1.0, 2.0, 3.0], 1, 3),
        Value::String("YData".into()),
        tensor(&[4.0, 5.0, 6.0], 1, 3),
        Value::String("ZData".into()),
        tensor(&[7.0, 8.0, 9.0], 1, 3),
    ])
    .unwrap();
    let z = get_builtin(vec![Value::Num(handle), Value::String("ZData".into())]).unwrap();
    let Value::Tensor(z) = z else {
        panic!("expected ZData tensor");
    };
    assert_eq!(z.materialize_f64(), vec![7.0, 8.0, 9.0]);
}
