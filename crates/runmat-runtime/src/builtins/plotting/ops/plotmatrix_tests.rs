use super::*;
async fn plotmatrix_builtin(args: Vec<Value>) -> BuiltinResult<Value> {
    super::plotmatrix_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(args),
    )
    .await
}
use crate::builtins::plotting::get::get_builtin;
use crate::builtins::plotting::tests::{ensure_plot_test_env, lock_plot_registry};
use crate::builtins::plotting::{clear_figure, clone_figure, reset_hold_state_for_run};
use futures::executor::block_on;
use runmat_value::IntegerStorage;

fn setup() -> crate::builtins::plotting::state::PlotTestLockGuard {
    let guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    guard
}

fn cleared_int_value(storage: IntegerStorage, rows: usize, cols: usize) -> Value {
    let tensor = Tensor::new_integer(storage, vec![rows, cols]).expect("integer tensor");
    Value::Tensor(tensor)
}

#[test]
fn matrix_columns_reads_typed_integer_storage_without_mirror() {
    let columns = block_on(matrix_columns(cleared_int_value(
        IntegerStorage::I16(vec![1, 2, 10, 20]),
        2,
        2,
    )))
    .expect("columns");

    assert_eq!(columns.observations, 2);
    assert_eq!(columns.columns.len(), 2);
    assert_eq!(
        columns.columns[0].integer_storage(),
        Some(&IntegerStorage::I16(vec![1, 2]))
    );
    assert_eq!(
        columns.columns[1].integer_storage(),
        Some(&IntegerStorage::I16(vec![10, 20]))
    );
}

#[test]
fn matrix_columns_preserve_every_integer_storage_class() {
    let cases = [
        (
            IntegerStorage::I8(vec![1, 2, 3, 4]),
            IntegerStorage::I8(vec![1, 2]),
        ),
        (
            IntegerStorage::I16(vec![1, 2, 3, 4]),
            IntegerStorage::I16(vec![1, 2]),
        ),
        (
            IntegerStorage::I32(vec![1, 2, 3, 4]),
            IntegerStorage::I32(vec![1, 2]),
        ),
        (
            IntegerStorage::I64(vec![1, 2, 3, 4]),
            IntegerStorage::I64(vec![1, 2]),
        ),
        (
            IntegerStorage::U8(vec![1, 2, 3, 4]),
            IntegerStorage::U8(vec![1, 2]),
        ),
        (
            IntegerStorage::U16(vec![1, 2, 3, 4]),
            IntegerStorage::U16(vec![1, 2]),
        ),
        (
            IntegerStorage::U32(vec![1, 2, 3, 4]),
            IntegerStorage::U32(vec![1, 2]),
        ),
        (
            IntegerStorage::U64(vec![1, 2, 3, 4]),
            IntegerStorage::U64(vec![1, 2]),
        ),
    ];
    for (input, expected) in cases {
        let columns = block_on(matrix_columns(cleared_int_value(input, 2, 2))).unwrap();
        assert_eq!(columns.columns[0].integer_storage(), Some(&expected));
    }
}

#[test]
fn plotmatrix_scatter_properties_preserve_wide_uint64_columns() {
    let _guard = setup();
    let wide = 9_007_199_254_740_993_u64;
    let output = block_on(plotmatrix_builtin(vec![cleared_int_value(
        IntegerStorage::U64(vec![wide, wide + 1, wide + 2, wide + 3]),
        2,
        2,
    )]))
    .unwrap();
    let Value::Tensor(handles) = output else {
        panic!("expected handle matrix")
    };
    let handle = handles.materialize_f64()[1];
    let Value::Tensor(x_data) =
        get_builtin(vec![Value::Num(handle), Value::from("XData")]).unwrap()
    else {
        panic!("expected XData tensor")
    };
    assert!(matches!(
        x_data.integer_storage(),
        Some(IntegerStorage::U64(values))
            if values == &vec![wide, wide + 1] || values == &vec![wide + 2, wide + 3]
    ));
}

#[test]
fn plotmatrix_one_input_builds_square_grid_with_diagonal_histograms() {
    let _guard = setup();
    let _out_guard = crate::output_count::push_output_count(Some(5)).expect("output-count scope");
    let output = block_on(plotmatrix_builtin(vec![matrix(
        vec![1.0, 2.0, 3.0, 10.0, 20.0, 30.0],
        3,
        2,
    )]))
    .unwrap();
    assert_eq!(crate::output_count::current_output_count(), Some(5));
    let Value::OutputList(outputs) = output else {
        panic!("expected output list");
    };
    assert_tensor_shape(&outputs[0], 2, 2);
    assert_tensor_shape(&outputs[1], 2, 2);
    assert_tensor_shape(&outputs[3], 1, 2);
    assert_tensor_shape(&outputs[4], 1, 2);

    let scatter = tensor_data(&outputs[0]);
    assert!(scatter[0].is_nan());
    assert!(scatter[1].is_finite());
    assert!(scatter[2].is_finite());
    assert!(scatter[3].is_nan());
    assert_eq!(
        get_builtin(vec![Value::Num(scatter[1]), Value::String("Type".into())]).unwrap(),
        Value::String("scatter".into())
    );

    let hist = tensor_data(&outputs[3]);
    assert_eq!(
        get_builtin(vec![Value::Num(hist[0]), Value::String("Type".into())]).unwrap(),
        Value::String("histogram".into())
    );
    assert_eq!(current_big_axes_handle(), numeric_scalar(&outputs[2]));

    let figure = clone_figure(crate::builtins::plotting::current_figure_handle()).unwrap();
    assert_eq!(figure.axes_count(), 5);
}

#[test]
fn plotmatrix_two_input_returns_requested_handle_and_axes_matrices() {
    let _guard = setup();
    let _out_guard = crate::output_count::push_output_count(Some(5)).expect("output-count scope");
    let output = block_on(plotmatrix_builtin(vec![
        matrix(vec![1.0, 2.0, 3.0, 10.0, 20.0, 30.0], 3, 2),
        matrix(vec![4.0, 5.0, 6.0], 3, 1),
        Value::String("r+".into()),
    ]))
    .unwrap();
    let Value::OutputList(outputs) = output else {
        panic!("expected output list");
    };
    assert_eq!(outputs.len(), 5);
    assert_tensor_shape(&outputs[0], 2, 1);
    assert_tensor_shape(&outputs[1], 2, 1);
    assert_eq!(current_big_axes_handle(), numeric_scalar(&outputs[2]));
    assert_tensor_shape(&outputs[3], 1, 0);
    assert_tensor_shape(&outputs[4], 1, 0);

    let h = first_tensor_value(&outputs[0]);
    assert_eq!(
        get_builtin(vec![Value::Num(h), Value::String("Type".into())]).unwrap(),
        Value::String("scatter".into())
    );
    let marker = get_builtin(vec![Value::Num(h), Value::String("Marker".into())]).unwrap();
    assert_eq!(marker, Value::String("+".into()));
}

#[test]
fn plotmatrix_accepts_line_spec_without_y_argument() {
    let _guard = setup();
    let output = block_on(plotmatrix_builtin(vec![
        matrix(vec![1.0, 2.0, 3.0, 10.0, 20.0, 30.0], 3, 2),
        Value::String("g+".into()),
    ]))
    .unwrap();
    let Value::Tensor(handles) = output else {
        panic!("expected scatter matrix");
    };
    assert!(handles.materialize_f64()[1].is_finite());
    assert_eq!(
        get_builtin(vec![
            Value::Num(handles.materialize_f64()[1]),
            Value::String("Marker".into())
        ])
        .unwrap(),
        Value::String("+".into())
    );
}

#[test]
fn plotmatrix_accepts_leading_axes_target_as_big_axes() {
    let _guard = setup();
    let (_figure, axes_index) = create_axes_for_figure(None).unwrap();
    let target = encode_axes_handle(
        crate::builtins::plotting::current_figure_handle(),
        axes_index,
    );
    let _out_guard = crate::output_count::push_output_count(Some(3)).expect("output-count scope");
    let output = block_on(plotmatrix_builtin(vec![
        Value::Num(target),
        matrix(vec![1.0, 2.0, 3.0], 3, 1),
    ]))
    .unwrap();
    let Value::OutputList(outputs) = output else {
        panic!("expected output list");
    };
    assert_eq!(numeric_scalar(&outputs[2]), target);
    assert_eq!(current_big_axes_handle(), target);
}

#[test]
fn plotmatrix_rejects_mismatched_observation_counts() {
    let _guard = setup();
    let err = block_on(plotmatrix_builtin(vec![
        matrix(vec![1.0, 2.0, 3.0], 3, 1),
        matrix(vec![1.0, 2.0], 2, 1),
    ]))
    .unwrap_err();
    assert!(err.message.contains("same number of observations"));
}

fn matrix(data: Vec<f64>, rows: usize, cols: usize) -> Value {
    Value::Tensor(Tensor::new(data, vec![rows, cols]).expect("plotmatrix test matrix"))
}

fn assert_tensor_shape(value: &Value, rows: usize, cols: usize) {
    let Value::Tensor(tensor) = value else {
        panic!("expected tensor");
    };
    assert_eq!(tensor.rows(), rows);
    assert_eq!(tensor.cols(), cols);
}

fn first_tensor_value(value: &Value) -> f64 {
    let Value::Tensor(tensor) = value else {
        panic!("expected tensor");
    };
    tensor.materialize_f64()[0]
}

fn tensor_data(value: &Value) -> Vec<f64> {
    let Value::Tensor(tensor) = value else {
        panic!("expected tensor");
    };
    tensor.materialize_f64()
}

fn numeric_scalar(value: &Value) -> f64 {
    let Value::Num(number) = value else {
        panic!("expected numeric scalar");
    };
    *number
}

fn current_big_axes_handle() -> f64 {
    let axes = current_axes_state();
    encode_axes_handle(axes.handle, axes.active_index)
}
