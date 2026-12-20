use super::*;
async fn triplot_builtin(args: Vec<Value>) -> crate::BuiltinResult<f64> {
    super::triplot_builtin(
        crate::context::legacy::active(),
        crate::builtins::common::test_support::builtin_arguments(args),
    )
    .await
}

use crate::builtins::plotting::get::get_builtin;
use crate::builtins::plotting::set::set_builtin;
use crate::builtins::plotting::subplot::subplot_builtin;
use crate::builtins::plotting::tests::{ensure_plot_test_env, lock_plot_registry};
use crate::builtins::plotting::{clone_figure, current_figure_handle, reset_plot_state};
use futures::executor::block_on;
use runmat_plot::plots::PlotElement;

fn tensor(data: &[f64], rows: usize, cols: usize) -> Value {
    Value::Tensor(Tensor::new(data.to_vec(), vec![rows, cols]).expect("triplot test tensor"))
}

fn int_tensor(data: Vec<i16>, rows: usize, cols: usize) -> Tensor {
    Tensor::new_integer(runmat_value::IntegerStorage::I16(data), vec![rows, cols])
        .expect("integer tensor")
}

fn setup() -> crate::builtins::plotting::state::PlotTestLockGuard {
    let guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_plot_state();
    guard
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn triplot_rank_one_connectivity_is_one_triangle_and_rank_zero_is_not_a_vector() {
    let tri = Tensor::new(vec![1.0, 2.0, 3.0], vec![3]).unwrap();
    let x = Tensor::new(vec![0.0, 1.0, 0.0], vec![3]).unwrap();
    let y = Tensor::new(vec![0.0, 0.0, 1.0], vec![3]).unwrap();
    let (x_edges, y_edges) = build_triangle_edges(&tri, &x, &y).unwrap();
    assert_eq!(&x_edges[..4], &[0.0, 1.0, 0.0, 0.0]);
    assert_eq!(&y_edges[..4], &[0.0, 0.0, 1.0, 0.0]);

    let scalar = Tensor::new(vec![1.0], Vec::new()).unwrap();
    assert!(!is_vector_tensor(&scalar));
    assert!(build_triangle_edges(&scalar, &x, &y)
        .expect_err("rank-zero TRI has no connectivity columns")
        .message()
        .contains("M-by-3"));
    assert!(build_triangle_edges(&tri, &scalar, &y)
        .expect_err("rank-zero X is not a coordinate vector")
        .message()
        .contains("coordinate vectors"));
}

#[test]
fn triplot_edges_read_typed_integer_storage_exactly() {
    let (x_edges, y_edges) = build_triangle_edges(
        &int_tensor(vec![1, 2, 3], 1, 3),
        &int_tensor(vec![10, 20, 30], 3, 1),
        &int_tensor(vec![1, 2, 3], 3, 1),
    )
    .expect("edges");

    assert_eq!(x_edges[..4], [10.0, 20.0, 30.0, 10.0]);
    assert!(x_edges[4].is_nan());
    assert_eq!(y_edges[..4], [1.0, 2.0, 3.0, 1.0]);
    assert!(y_edges[4].is_nan());
}

#[test]
#[cfg(target_pointer_width = "64")]
fn triplot_connectivity_parser_preserves_wide_integer_indices_exactly() {
    let one_based = 9_007_199_254_740_993_u64;
    let tensor = Tensor::new_integer(
        runmat_value::IntegerStorage::U64(vec![one_based]),
        vec![1, 1],
    )
    .expect("wide connectivity");
    assert_eq!(
        vertex_index_at(&tensor, 0, one_based as usize).expect("exact index"),
        one_based as usize - 1
    );
}

#[test]
fn triplot_integer_connectivity_and_coordinates_are_independently_gated() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
    let connectivity_error = block_on(triplot_builtin(vec![
        Value::Tensor(int_tensor(vec![1, 2, 3], 1, 3)),
        tensor(&[0.0, 1.0, 0.0], 1, 3),
        tensor(&[0.0, 0.0, 1.0], 1, 3),
    ]))
    .expect_err("typed connectivity is an extension");
    assert_eq!(
        connectivity_error.identifier(),
        TRIPLOT_INTEGER_CONNECTIVITY_EXTENSION.error_identifier
    );

    let coordinate_error = block_on(triplot_builtin(vec![
        tensor(&[1.0, 2.0, 3.0], 1, 3),
        Value::Tensor(int_tensor(vec![0, 1, 0], 1, 3)),
        tensor(&[0.0, 0.0, 1.0], 1, 3),
    ]))
    .expect_err("typed coordinates are an extension");
    assert_eq!(
        coordinate_error.identifier(),
        TRIPLOT_INTEGER_COORDINATE_EXTENSION.error_identifier
    );
}

#[test]
fn triplot_explicit_gpu_input_is_gated_before_gather() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
    let handle = runmat_accelerate_api::test_support::TestAllocationOwner::new()
        .allocate_zeroed(
            vec![1, 3],
            runmat_accelerate_api::NumericElementType::F64,
            runmat_accelerate_api::GpuTensorStorage::Real,
        )
        .unwrap()
        .handle;
    let handle = handle
        .with_provenance(runmat_accelerate_api::GpuHandleProvenance::Explicit)
        .unwrap();
    let error = block_on(triplot_builtin(vec![
        Value::GpuTensor(handle),
        tensor(&[0.0, 1.0, 0.0], 1, 3),
        tensor(&[0.0, 0.0, 1.0], 1, 3),
    ]))
    .expect_err("MATLAB mode rejects explicit interactive gpuArray input");
    assert_eq!(
        error.identifier(),
        TRIPLOT_GPU_INPUT_EXTENSION.error_identifier
    );
}

#[test]
fn triplot_column_tensor_reads_typed_integer_storage_exactly() {
    use runmat_value::{IntegerStorage, NumericDType, NumericStorage};
    let column = column_tensor(&int_tensor(vec![1, 2, 3, 4], 2, 2), 1).unwrap();

    assert_eq!(column.materialize_f64(), vec![3.0, 4.0]);
    assert_eq!(column.numeric_dtype(), runmat_value::NumericDType::I16);
    assert_eq!(
        column.integer_storage(),
        Some(&runmat_value::IntegerStorage::I16(vec![3, 4]))
    );
    for (storage, dtype) in [
        (
            NumericStorage::F32(vec![1.0, 2.0, 3.0, 4.0]),
            NumericDType::F32,
        ),
        (
            NumericStorage::U64(vec![0, 1, 9_007_199_254_740_993, 9_007_199_254_740_995]),
            NumericDType::U64,
        ),
    ] {
        let input = Tensor::from_numeric_storage(storage, vec![2, 2]).unwrap();
        let before = input.clone();
        let output = column_tensor(&input, 1).unwrap();
        assert_eq!(output.numeric_dtype(), dtype);
        assert_eq!(output.shape(), [2, 1]);
        assert_eq!(input, before);
        if dtype == NumericDType::F32 {
            assert_eq!(output.as_f32_slice(), Some([3.0_f32, 4.0].as_slice()));
        } else {
            assert_eq!(
                output.integer_storage(),
                Some(&IntegerStorage::U64(vec![
                    9_007_199_254_740_993,
                    9_007_199_254_740_995
                ]))
            );
        }
    }
}

#[test]
fn triplot_builds_nan_separated_triangle_edges() {
    let _guard = setup();
    let handle = block_on(triplot_builtin(vec![
        tensor(&[1.0, 1.0, 2.0, 3.0, 3.0, 4.0], 2, 3),
        tensor(&[0.0, 1.0, 0.0, 1.0], 1, 4),
        tensor(&[0.0, 0.0, 1.0, 1.0], 1, 4),
        Value::String("r--".into()),
    ]))
    .unwrap();
    assert!(handle.is_finite());
    let fig = clone_figure(current_figure_handle()).unwrap();
    let PlotElement::Line(line) = fig.plots().next().unwrap() else {
        panic!("expected line plot");
    };
    let (x, y) = line.host_xy_f64().unwrap().unwrap();
    assert_eq!(x.len(), 10);
    assert_eq!(&x[0..4], &[0.0, 1.0, 0.0, 0.0]);
    assert!(x[4].is_nan());
    assert_eq!(&y[5..9], &[0.0, 1.0, 1.0, 0.0]);
    assert!(y[9].is_nan());
    assert_eq!(line.line_style, runmat_plot::plots::LineStyle::Dashed);
}

#[test]
fn triplot_supports_axes_parent_visible_and_properties() {
    let _guard = setup();
    let ax = subplot_builtin(Value::Num(1.0), Value::Num(2.0), Value::Num(2.0)).unwrap();
    let handle = block_on(triplot_builtin(vec![
        tensor(&[1.0, 2.0, 3.0], 1, 3),
        tensor(&[0.0, 1.0, 0.0], 1, 3),
        tensor(&[0.0, 0.0, 1.0], 1, 3),
        Value::String("Parent".into()),
        Value::Num(ax),
        Value::String("Visible".into()),
        Value::String("off".into()),
        Value::String("LineWidth".into()),
        Value::Num(2.0),
        Value::String("DisplayName".into()),
        Value::String("mesh".into()),
    ]))
    .unwrap();
    let fig = clone_figure(current_figure_handle()).unwrap();
    assert_eq!(fig.plot_axes_indices()[0], 1);
    assert_eq!(
        get_builtin(vec![
            Value::Num(handle),
            Value::String("DisplayName".into())
        ])
        .unwrap(),
        Value::String("mesh".into())
    );
    assert_eq!(
        get_builtin(vec![Value::Num(handle), Value::String("Visible".into())]).unwrap(),
        Value::String("off".into())
    );
    set_builtin(vec![
        Value::Num(handle),
        Value::String("LineWidth".into()),
        Value::Num(3.0),
    ])
    .unwrap();
    assert_eq!(
        get_builtin(vec![Value::Num(handle), Value::String("LineWidth".into())]).unwrap(),
        Value::Num(3.0)
    );
}

#[test]
fn triplot_accepts_triangulation_like_struct() {
    let _guard = setup();
    let mut st = runmat_value::UnboundedStructValueBuilder::new();
    st.fields
        .insert("ConnectivityList".into(), tensor(&[1.0, 2.0, 3.0], 1, 3));
    st.fields.insert(
        "Points".into(),
        tensor(&[0.0, 1.0, 0.0, 0.0, 0.0, 1.0], 3, 2),
    );
    let handle = block_on(triplot_builtin(vec![Value::Struct(st.finish())])).unwrap();
    assert!(handle.is_finite());
    let fig = clone_figure(current_figure_handle()).unwrap();
    let PlotElement::Line(line) = fig.plots().next().unwrap() else {
        panic!("expected line plot");
    };
    let (x_data, y_data) = line.host_xy_f64().unwrap().unwrap();
    assert_eq!(x_data.len(), 5);
    assert_eq!(y_data.len(), 5);
    assert_eq!(x_data[0], x_data[3]);
    assert_eq!(y_data[0], y_data[3]);
    assert!(x_data[4].is_nan());
    assert!(y_data[4].is_nan());
    for (x, y) in x_data.iter().zip(&y_data).take(3) {
        let point = (*x, *y);
        assert!(
            point == (0.0, 0.0) || point == (1.0, 0.0) || point == (0.0, 1.0),
            "unexpected triangle vertex ({x}, {y})"
        );
    }
}

#[test]
fn triplot_accepts_delaunaytri_object() {
    let _guard = setup();
    let dt = block_on(
        crate::builtins::geometry::triangulation::delaunay_tri_builtin(
            crate::builtins::common::test_support::builtin_arguments(vec![tensor(
                &[0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                3,
                2,
            )]),
        ),
    )
    .unwrap();
    let handle = block_on(triplot_builtin(vec![dt])).unwrap();
    assert!(handle.is_finite());
    let fig = clone_figure(current_figure_handle()).unwrap();
    let PlotElement::Line(line) = fig.plots().next().unwrap() else {
        panic!("expected line plot");
    };
    let (x_data, y_data) = line.host_xy_f64().unwrap().unwrap();
    assert_eq!(x_data.len(), 5);
    assert_eq!(y_data.len(), 5);
    assert_eq!(x_data[0], x_data[3]);
    assert_eq!(y_data[0], y_data[3]);
    assert!(x_data[4].is_nan());
    assert!(y_data[4].is_nan());
    for (x, y) in x_data.iter().zip(&y_data).take(3) {
        let point = (*x, *y);
        assert!(
            point == (0.0, 0.0) || point == (1.0, 0.0) || point == (0.0, 1.0),
            "unexpected triangle vertex ({x}, {y})"
        );
    }
}

#[test]
fn triplot_rejects_out_of_range_connectivity() {
    let _guard = setup();
    let err = block_on(triplot_builtin(vec![
        tensor(&[1.0, 2.0, 4.0], 1, 3),
        tensor(&[0.0, 1.0, 0.0], 1, 3),
        tensor(&[0.0, 0.0, 1.0], 1, 3),
    ]))
    .expect_err("invalid vertex index should fail");
    assert_eq!(err.identifier(), TRIPLOT_ERROR_INVALID_ARGUMENT.identifier);
}

#[test]
fn triplot_allows_empty_connectivity() {
    let _guard = setup();
    let handle = block_on(triplot_builtin(vec![
        tensor(&[], 0, 3),
        tensor(&[0.0, 1.0, 0.0], 1, 3),
        tensor(&[0.0, 0.0, 1.0], 1, 3),
    ]))
    .unwrap();
    assert!(handle.is_finite());
    let fig = clone_figure(current_figure_handle()).unwrap();
    let PlotElement::Line(line) = fig.plots().next().unwrap() else {
        panic!("expected line plot");
    };
    let (x, y) = line.host_xy_f64().unwrap().unwrap();
    assert!(x.is_empty());
    assert!(y.is_empty());
}
