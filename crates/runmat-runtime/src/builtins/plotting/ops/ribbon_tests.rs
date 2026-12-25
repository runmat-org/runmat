use super::*;
fn ribbon_builtin(args: Vec<Value>) -> crate::BuiltinResult<Value> {
    super::ribbon_builtin(
        crate::context::legacy::active(),
        crate::builtins::common::test_support::builtin_arguments(args),
    )
}

use crate::builtins::plotting::get::get_builtin;
use crate::builtins::plotting::set::set_builtin;
use crate::builtins::plotting::tests::{ensure_plot_test_env, lock_plot_registry};
use crate::builtins::plotting::{
    clear_figure, clone_figure, current_figure_handle, reset_hold_state_for_run,
};
use runmat_plot::plots::PlotElement;
use runmat_value::IntegerStorage;

fn tensor(data: Vec<f64>, rows: usize, cols: usize) -> Value {
    Value::Tensor(Tensor::new(data, vec![rows, cols]).expect("ribbon test tensor"))
}

fn poisoned_int_tensor(storage: IntegerStorage, rows: usize, cols: usize) -> Value {
    let tensor = Tensor::new_integer(storage, vec![rows, cols]).expect("integer tensor");
    Value::Tensor(tensor)
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn ribbon_data_preserves_dense_rank_boundaries() {
    let scalar = Value::Tensor(Tensor::new(vec![7.0], Vec::new()).unwrap());
    let parsed = ribbon_data_from_value(&scalar).unwrap();
    assert_eq!((parsed.rows, parsed.cols), (0, 0));
    assert_eq!(parsed.storage.materialize_f64(), vec![7.0]);
    assert_eq!(
        numeric_vector(&scalar, "X").unwrap().materialize_f64(),
        vec![7.0]
    );

    let vector = Value::Tensor(Tensor::new(vec![1.0, 2.0, 3.0], vec![3]).unwrap());
    let parsed = ribbon_data_from_value(&vector).unwrap();
    assert_eq!((parsed.rows, parsed.cols), (3, 1));
    assert_eq!(parsed.storage.materialize_f64(), vec![1.0, 2.0, 3.0]);
}

fn setup() -> crate::builtins::plotting::state::PlotTestLockGuard {
    let guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    guard
}

#[test]
fn ribbon_builds_one_surface_per_matrix_column() {
    let _guard = setup();
    let handles =
        ribbon_builtin(vec![tensor(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 3, 2)]).expect("ribbon");
    let Value::Tensor(handles) = handles else {
        panic!("expected handle vector");
    };
    assert_eq!(handles.materialize_f64().len(), 2);

    let figure = clone_figure(current_figure_handle()).expect("figure");
    assert_eq!(figure.plots().count(), 2);
    let PlotElement::Surface(first) = figure.plots().next().unwrap() else {
        panic!("expected surface");
    };
    assert_eq!(first.x_grid.as_ref().unwrap()[0], vec![1.0, 2.0, 3.0]);
    assert_eq!(first.y_grid.as_ref().unwrap()[0], vec![0.625, 0.625, 0.625]);
    assert_eq!(first.y_grid.as_ref().unwrap()[1], vec![1.375, 1.375, 1.375]);
    assert_eq!(first.z_data.as_ref().unwrap()[0], vec![1.0, 2.0, 3.0]);

    let ty = get_builtin(vec![
        Value::Num(handles.materialize_f64()[0]),
        Value::String("Type".into()),
    ])
    .expect("get type");
    assert_eq!(ty, Value::String("surface".into()));
}

#[test]
fn ribbon_supports_x_width_axes_target_and_surface_style() {
    let _guard = setup();
    let ax = crate::builtins::plotting::subplot::subplot_builtin(
        Value::Num(1.0),
        Value::Num(2.0),
        Value::Num(2.0),
    )
    .unwrap();
    let handle = ribbon_builtin(vec![
        Value::Num(ax),
        Value::Tensor(Tensor::new_2d(vec![10.0, 20.0, 30.0], 1, 3).unwrap()),
        tensor(vec![2.0, 3.0, 4.0], 3, 1),
        Value::Num(0.5),
        Value::String("FaceAlpha".into()),
        Value::Num(0.25),
        Value::String("DisplayName".into()),
        Value::String("band".into()),
    ])
    .expect("ribbon");
    let Value::Num(handle) = handle else {
        panic!("expected scalar handle");
    };
    let figure = clone_figure(current_figure_handle()).expect("figure");
    assert_eq!(figure.plot_axes_indices(), vec![1]);
    let PlotElement::Surface(surface) = figure.plots().next().unwrap() else {
        panic!("expected surface");
    };
    assert_eq!(surface.x_grid.as_ref().unwrap()[0], vec![10.0, 20.0, 30.0]);
    assert_eq!(surface.y_grid.as_ref().unwrap()[0], vec![0.75, 0.75, 0.75]);
    assert_eq!(surface.y_grid.as_ref().unwrap()[1], vec![1.25, 1.25, 1.25]);
    assert_eq!(surface.alpha, 0.25);
    assert_eq!(surface.label.as_deref(), Some("band"));
    assert_eq!(
        get_builtin(vec![Value::Num(handle), Value::String("XData".into())]).unwrap(),
        tensor(vec![10.0, 20.0, 30.0, 10.0, 20.0, 30.0], 3, 2)
    );
    assert_eq!(
        get_builtin(vec![Value::Num(handle), Value::String("YData".into())]).unwrap(),
        tensor(vec![0.75, 0.75, 0.75, 1.25, 1.25, 1.25], 3, 2)
    );
    assert_eq!(
        get_builtin(vec![Value::Num(handle), Value::String("ZData".into())]).unwrap(),
        tensor(vec![2.0, 3.0, 4.0, 2.0, 3.0, 4.0], 3, 2)
    );
    assert_eq!(
        get_builtin(vec![
            Value::Num(handle),
            Value::String("DisplayName".into())
        ])
        .unwrap(),
        Value::String("band".into())
    );
}

#[test]
fn ribbon_reads_typed_integer_x_y_and_width_storage_exactly() {
    let _guard = setup();
    let handle = ribbon_builtin(vec![
        poisoned_int_tensor(IntegerStorage::U16(vec![10, 20, 30]), 1, 3),
        poisoned_int_tensor(IntegerStorage::I16(vec![2, 3, 4]), 3, 1),
        poisoned_int_tensor(IntegerStorage::U8(vec![2]), 1, 1),
    ])
    .expect("ribbon");
    let Value::Num(handle) = handle else {
        panic!("expected scalar handle");
    };

    let figure = clone_figure(current_figure_handle()).expect("figure");
    let PlotElement::Surface(surface) = figure.plots().next().unwrap() else {
        panic!("expected surface");
    };
    assert_eq!(surface.x_grid.as_ref().unwrap()[0], vec![10.0, 20.0, 30.0]);
    assert_eq!(surface.y_grid.as_ref().unwrap()[0], vec![0.0, 0.0, 0.0]);
    assert_eq!(surface.y_grid.as_ref().unwrap()[1], vec![2.0, 2.0, 2.0]);
    assert_eq!(surface.z_data.as_ref().unwrap()[0], vec![2.0, 3.0, 4.0]);
    assert_eq!(
        get_builtin(vec![Value::Num(handle), Value::String("XData".into())]).unwrap(),
        poisoned_int_tensor(IntegerStorage::U16(vec![10, 20, 30, 10, 20, 30]), 3, 2)
    );
    assert_eq!(
        get_builtin(vec![Value::Num(handle), Value::String("ZData".into())]).unwrap(),
        poisoned_int_tensor(IntegerStorage::I16(vec![2, 3, 4, 2, 3, 4]), 3, 2)
    );
}

#[test]
fn ribbon_handles_row_vectors_nan_and_empty_default_display_name() {
    let _guard = setup();
    let handle = ribbon_builtin(vec![Value::Tensor(
        Tensor::new_2d(vec![1.0, f64::NAN, 3.0], 1, 3).unwrap(),
    )])
    .expect("ribbon row vector");
    let Value::Num(handle) = handle else {
        panic!("expected scalar handle");
    };

    let figure = clone_figure(current_figure_handle()).expect("figure");
    let PlotElement::Surface(surface) = figure.plots().next().unwrap() else {
        panic!("expected surface");
    };
    assert!(surface.z_data.as_ref().unwrap()[0][1].is_nan());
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
fn ribbon_surface_handle_supports_settable_surface_properties() {
    let _guard = setup();
    let handle = ribbon_builtin(vec![tensor(vec![1.0, 2.0, 3.0], 3, 1)]).expect("ribbon");
    let Value::Num(handle) = handle else {
        panic!("expected scalar handle");
    };

    set_builtin(vec![
        Value::Num(handle),
        Value::String("FaceAlpha".into()),
        Value::Num(0.4),
        Value::String("DisplayName".into()),
        Value::String("after".into()),
        Value::String("Visible".into()),
        Value::String("off".into()),
        Value::String("FaceColor".into()),
        Value::String("red".into()),
        Value::String("EdgeColor".into()),
        Value::String("flat".into()),
    ])
    .expect("set surface props");

    let alpha = get_builtin(vec![Value::Num(handle), Value::String("FaceAlpha".into())]).unwrap();
    let Value::Num(alpha) = alpha else {
        panic!("expected numeric alpha");
    };
    assert!((alpha - 0.4).abs() < 1e-6);
    assert_eq!(
        get_builtin(vec![
            Value::Num(handle),
            Value::String("DisplayName".into())
        ])
        .unwrap(),
        Value::String("after".into())
    );
    assert_eq!(
        get_builtin(vec![Value::Num(handle), Value::String("Visible".into())]).unwrap(),
        Value::Bool(false)
    );
    assert_eq!(
        get_builtin(vec![Value::Num(handle), Value::String("FaceColor".into())]).unwrap(),
        Value::Tensor(Tensor::new(vec![1.0, 0.0, 0.0], vec![1, 3]).unwrap())
    );
    assert_eq!(
        get_builtin(vec![Value::Num(handle), Value::String("EdgeColor".into())]).unwrap(),
        Value::String("flat".into())
    );

    let err = set_builtin(vec![
        Value::Num(handle),
        Value::String("LineWidth".into()),
        Value::Num(2.0),
    ])
    .expect_err("unsupported surface set should fail");
    assert!(err.message.contains("unsupported surface property"));
}

#[test]
fn ribbon_rejects_invalid_width_and_x_length() {
    let err = ribbon_builtin(vec![tensor(vec![1.0, 2.0], 2, 1), Value::Num(0.0)])
        .expect_err("zero width should fail");
    assert_eq!(err.identifier(), Some("RunMat:ribbon:InvalidArgument"));

    let err = ribbon_builtin(vec![
        Value::Tensor(Tensor::new_2d(vec![1.0, 2.0], 1, 2).unwrap()),
        tensor(vec![1.0, 2.0, 3.0], 3, 1),
    ])
    .expect_err("x length mismatch should fail");
    assert_eq!(err.identifier(), Some("RunMat:ribbon:InvalidArgument"));
}
