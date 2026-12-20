use super::*;
use runmat_builtins::QUIVER_DESCRIPTOR;
async fn quiver_builtin(args: Vec<Value>) -> crate::BuiltinResult<f64> {
    super::quiver_builtin(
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
    subplot::subplot_builtin,
};
use runmat_plot::plots::PlotElement;
use runmat_value::IntegerStorage;

fn vec_tensor(data: &[f64]) -> Tensor {
    Tensor::new(data.to_vec(), vec![data.len()]).expect("quiver test vector")
}

fn int_tensor(data: &[i16], shape: Vec<usize>) -> Tensor {
    Tensor::new_integer(runmat_value::IntegerStorage::I16(data.to_vec()), shape)
        .expect("integer tensor")
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn quiver_default_grid_preserves_dense_rank_boundaries() {
    let scalar = Value::Tensor(Tensor::new(vec![7.0], Vec::new()).unwrap());
    assert_eq!(
        default_quiver_grid_shape(&scalar, &scalar, "quiver").unwrap(),
        (1, 1)
    );

    let vector = Value::Tensor(Tensor::new(vec![1.0, 2.0, 3.0], vec![3]).unwrap());
    let (rows, cols) = default_quiver_grid_shape(&vector, &vector, "quiver").unwrap();
    assert_eq!((rows, cols), (1, 3));
    assert_eq!(
        implicit_quiver_grid_tensor(rows, cols, true)
            .unwrap()
            .materialize_f64(),
        vec![1.0, 2.0, 3.0]
    );
    assert_eq!(
        implicit_quiver_grid_tensor(rows, cols, false)
            .unwrap()
            .materialize_f64(),
        vec![1.0, 1.0, 1.0]
    );
}

#[test]
fn quiver_axis_source_keeps_host_axes_on_gpu_pack_path() {
    let host =
        QuiverCoordinateInput::Explicit(NumericInput::Host(vec_tensor(&[1.0, 2.5, f64::NAN])));
    let f32_axis = quiver_axis_source(
        &host,
        runmat_accelerate_api::ProviderPrecision::F32,
        "X",
        &mut super::super::gpu_helpers::GpuBufferExports::default(),
    )
    .unwrap();
    assert_eq!(f32_axis.len(), 3);
    match f32_axis.axis_data() {
        AxisData::F32(values) => {
            assert_eq!(&values[..2], &[1.0, 2.5]);
            assert!(values[2].is_nan());
        }
        _ => panic!("expected f32 axis data for f32 shader"),
    }
    assert_eq!(
        futures::executor::block_on(f32_axis.bounds(BUILTIN_NAME, &[])).unwrap(),
        (1.0, 2.5)
    );

    let f64_axis = quiver_axis_source(
        &host,
        runmat_accelerate_api::ProviderPrecision::F64,
        "Y",
        &mut super::super::gpu_helpers::GpuBufferExports::default(),
    )
    .unwrap();
    assert_eq!(f64_axis.len(), 3);
    match f64_axis.axis_data() {
        AxisData::F64(values) => {
            assert_eq!(&values[..2], &[1.0, 2.5]);
            assert!(values[2].is_nan());
        }
        _ => panic!("expected f64 axis data for f64 shader"),
    }
    assert_eq!(
        futures::executor::block_on(f64_axis.bounds(BUILTIN_NAME, &[])).unwrap(),
        (1.0, 2.5)
    );
}

#[test]
fn quiver_axis_source_reads_typed_integer_storage_exactly() {
    let tensor = Tensor::new_integer(runmat_value::IntegerStorage::I16(vec![-2, 0, 2]), vec![3])
        .expect("typed quiver axis");
    let host = QuiverCoordinateInput::Explicit(NumericInput::Host(tensor));

    let f64_axis = quiver_axis_source(
        &host,
        runmat_accelerate_api::ProviderPrecision::F64,
        "X",
        &mut super::super::gpu_helpers::GpuBufferExports::default(),
    )
    .unwrap();
    match f64_axis.axis_data() {
        AxisData::F64(values) => assert_eq!(values, &[-2.0, 0.0, 2.0]),
        _ => panic!("expected f64 axis data"),
    }

    let f32_axis = quiver_axis_source(
        &host,
        runmat_accelerate_api::ProviderPrecision::F32,
        "X",
        &mut super::super::gpu_helpers::GpuBufferExports::default(),
    )
    .unwrap();
    match f32_axis.axis_data() {
        AxisData::F32(values) => assert_eq!(values, &[-2.0, 0.0, 2.0]),
        _ => panic!("expected f32 axis data"),
    }
}

#[test]
fn quiver_components_read_typed_integer_vectors_exactly() {
    let components = materialize_quiver_components(
        int_tensor(&[0, 1], vec![2]),
        int_tensor(&[2, 3], vec![2]),
        int_tensor(&[4, 5], vec![2]),
        int_tensor(&[6, 7], vec![2]),
        BUILTIN_NAME,
    )
    .expect("quiver components");

    assert_eq!(
        components.0.storage(),
        &runmat_value::NumericStorage::I16(vec![0, 1])
    );
    assert_eq!(
        components.1.storage(),
        &runmat_value::NumericStorage::I16(vec![2, 3])
    );
    assert_eq!(components.2.materialize_f64(), vec![4.0, 5.0]);
    assert_eq!(components.3.materialize_f64(), vec![6.0, 7.0]);
}

#[test]
fn quiver_components_expand_typed_integer_meshgrid_axes() {
    let components = materialize_quiver_components(
        int_tensor(&[10, 20], vec![1, 2]),
        int_tensor(&[1, 2], vec![2, 1]),
        int_tensor(&[3, 4, 5, 6], vec![2, 2]),
        int_tensor(&[7, 8, 9, 10], vec![2, 2]),
        BUILTIN_NAME,
    )
    .expect("meshgrid-style components");

    assert_eq!(
        components.0.storage(),
        &runmat_value::NumericStorage::I16(vec![10, 10, 20, 20])
    );
    assert_eq!(
        components.1.storage(),
        &runmat_value::NumericStorage::I16(vec![1, 2, 1, 2])
    );
    assert_eq!(components.2.materialize_f64(), vec![3.0, 4.0, 5.0, 6.0]);
    assert_eq!(components.3.materialize_f64(), vec![7.0, 8.0, 9.0, 10.0]);
}

#[test]
fn quiver_properties_preserve_wide_integer_source_storage() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    let wide = (1_u64 << 53) + 1;
    let u = Tensor::new_integer(IntegerStorage::U64(vec![wide, wide + 2]), vec![1, 2])
        .expect("wide u data");
    let handle = futures::executor::block_on(quiver_builtin(vec![
        Value::Tensor(int_tensor(&[0, 1], vec![1, 2])),
        Value::Tensor(int_tensor(&[2, 3], vec![1, 2])),
        Value::Tensor(u),
        Value::Tensor(int_tensor(&[4, 5], vec![1, 2])),
    ]))
    .expect("quiver");

    let value =
        get_builtin(vec![Value::Num(handle), Value::String("UData".into())]).expect("UData");
    let Value::Tensor(value) = value else {
        panic!("expected tensor UData")
    };
    assert_eq!(
        value.integer_storage(),
        Some(&IntegerStorage::U64(vec![wide, wide + 2]))
    );
}

#[test]
fn quiver_axis_source_keeps_implicit_grid_compact() {
    let x_axis = QuiverCoordinateInput::ImplicitX { rows: 3, cols: 2 };
    let y_axis = QuiverCoordinateInput::ImplicitY { rows: 3, cols: 2 };
    let x_source = quiver_axis_source(
        &x_axis,
        runmat_accelerate_api::ProviderPrecision::F64,
        "X",
        &mut super::super::gpu_helpers::GpuBufferExports::default(),
    )
    .unwrap();
    let y_source = quiver_axis_source(
        &y_axis,
        runmat_accelerate_api::ProviderPrecision::F64,
        "Y",
        &mut super::super::gpu_helpers::GpuBufferExports::default(),
    )
    .unwrap();
    assert_eq!(x_source.len(), 2);
    assert_eq!(y_source.len(), 3);
    match x_source.axis_data() {
        AxisData::F64(values) => assert_eq!(values, &[1.0, 2.0]),
        _ => panic!("expected compact f64 x axis"),
    }
    match y_source.axis_data() {
        AxisData::F64(values) => assert_eq!(values, &[1.0, 2.0, 3.0]),
        _ => panic!("expected compact f64 y axis"),
    }

    let x_full = futures::executor::block_on(x_axis.into_tensor_async(BUILTIN_NAME)).unwrap();
    let y_full = futures::executor::block_on(y_axis.into_tensor_async(BUILTIN_NAME)).unwrap();
    assert_eq!(x_full.materialize_f64(), vec![1.0, 1.0, 1.0, 2.0, 2.0, 2.0]);
    assert_eq!(y_full.materialize_f64(), vec![1.0, 2.0, 3.0, 1.0, 2.0, 3.0]);
}

#[test]
fn quiver_builds_plot_and_defaults_grid() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    let _ = futures::executor::block_on(quiver_builtin(vec![
        Value::Tensor(vec_tensor(&[1.0, -1.0])),
        Value::Tensor(vec_tensor(&[0.5, 0.5])),
    ]))
    .unwrap();
    let fig = clone_figure(current_figure_handle()).unwrap();
    let PlotElement::Quiver(quiver) = fig.plots().next().unwrap() else {
        panic!("expected quiver");
    };
    assert_eq!(quiver.x, vec![1.0, 2.0]);
    assert_eq!(quiver.y, vec![1.0, 1.0]);
    let styled = futures::executor::block_on(quiver_builtin(vec![
        Value::Tensor(vec_tensor(&[1.0, -1.0])),
        Value::Tensor(vec_tensor(&[0.5, 0.5])),
        Value::from("r"),
        Value::from("LineWidth"),
        Value::Num(2.0),
    ]))
    .expect("implicit-grid style tail");
    assert_eq!(
        get_builtin(vec![Value::Num(styled), Value::from("LineWidth")]).unwrap(),
        Value::Num(2.0)
    );
}

#[test]
fn quiver_supports_axes_target_and_properties() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    let ax = subplot_builtin(Value::Num(1.0), Value::Num(2.0), Value::Num(2.0)).unwrap();
    let target_figure = current_figure_handle();
    super::super::state::select_figure(super::super::state::FigureHandle::from(9201));
    let handle = futures::executor::block_on(quiver_builtin(vec![
        Value::Num(ax),
        Value::Tensor(vec_tensor(&[0.0, 1.0])),
        Value::Tensor(vec_tensor(&[0.0, 1.0])),
        Value::Tensor(vec_tensor(&[1.0, 0.0])),
        Value::Tensor(vec_tensor(&[0.0, 1.0])),
        Value::String("AutoScaleFactor".into()),
        Value::Num(2.5),
    ]))
    .unwrap();
    assert_eq!(current_figure_handle(), target_figure);
    let fig = clone_figure(current_figure_handle()).unwrap();
    assert_eq!(fig.plot_axes_indices()[0], 1);
    assert_eq!(
        get_builtin(vec![
            Value::Num(handle),
            Value::String("AutoScaleFactor".into())
        ])
        .unwrap(),
        Value::Num(2.5)
    );
    set_builtin(vec![
        Value::Num(handle),
        Value::String("MaxHeadSize".into()),
        Value::Num(0.3),
    ])
    .unwrap();
    let fig = clone_figure(current_figure_handle()).unwrap();
    let PlotElement::Quiver(quiver) = fig.plots().next().unwrap() else {
        panic!("expected quiver");
    };
    assert_eq!(quiver.head_size, 0.3);
}

#[test]
fn quiver_descriptor_signatures_cover_supported_forms() {
    let labels: Vec<&str> = QUIVER_DESCRIPTOR
        .signatures
        .iter()
        .map(|sig| sig.label)
        .collect();
    assert!(labels.contains(&"h = quiver(U, V)"));
    assert!(labels.contains(&"h = quiver(X, Y, U, V)"));
    assert!(labels.contains(&"h = quiver(X, Y, U, V, Name, Value, ...)"));
    assert!(labels.contains(&"h = quiver(ax, U, V)"));
    assert!(labels.contains(&"h = quiver(ax, X, Y, U, V, Name, Value, ...)"));
}

#[test]
fn quiver_missing_post_axes_input_uses_stable_identifier() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    let ax = subplot_builtin(Value::Num(1.0), Value::Num(2.0), Value::Num(2.0)).unwrap();
    let err = futures::executor::block_on(quiver_builtin(vec![Value::Num(ax)]))
        .expect_err("missing post-axes data should fail");
    assert_eq!(err.identifier(), QUIVER_ERROR_INVALID_ARGUMENT.identifier);
    let err = futures::executor::block_on(quiver_builtin(vec![Value::Num(ax), Value::Num(1.0)]))
        .expect_err("axes plus only U is diagnosed rather than unwrapped");
    assert_eq!(err.identifier(), QUIVER_ERROR_INVALID_ARGUMENT.identifier);
}
