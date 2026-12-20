use super::*;
async fn quiver3_builtin(args: Vec<Value>) -> crate::BuiltinResult<f64> {
    super::quiver3_builtin(
        crate::context::legacy::active(),
        crate::builtins::common::test_support::builtin_arguments(args),
    )
    .await
}

use crate::builtins::plotting::get::get_builtin;
use crate::builtins::plotting::tests::{ensure_plot_test_env, lock_plot_registry};
use crate::builtins::plotting::{clear_figure, clone_figure, current_figure_handle};
use runmat_plot::plots::PlotElement;
use runmat_value::IntegerStorage;

fn vec_tensor(data: &[f64]) -> Tensor {
    Tensor::new(data.to_vec(), vec![data.len()]).expect("quiver3 test vector")
}

fn int_vec_tensor(data: Vec<i16>) -> Tensor {
    Tensor::new_integer(IntegerStorage::I16(data.clone()), vec![data.len()])
        .expect("integer tensor")
}

fn mat_tensor(rows: usize, cols: usize, data: &[f64]) -> Tensor {
    Tensor::new(data.to_vec(), vec![rows, cols]).expect("quiver3 test matrix")
}

fn nd_tensor(shape: Vec<usize>, data: &[f64]) -> Tensor {
    Tensor::new(data.to_vec(), shape).expect("quiver3 test tensor")
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn quiver3_default_grid_preserves_dense_rank_boundaries() {
    let scalar = Value::Tensor(Tensor::new(vec![7.0], Vec::new()).unwrap());
    let (x, y) = default_quiver3_grid_from_value(&scalar).unwrap();
    assert_eq!(x.materialize_f64(), vec![1.0]);
    assert_eq!(y.materialize_f64(), vec![1.0]);

    let vector = Value::Tensor(Tensor::new(vec![1.0, 2.0, 3.0], vec![3]).unwrap());
    let (x, y) = default_quiver3_grid_from_value(&vector).unwrap();
    assert_eq!(x.materialize_f64(), vec![1.0, 2.0, 3.0]);
    assert_eq!(y.materialize_f64(), vec![1.0, 1.0, 1.0]);
}

#[test]
fn quiver3_builds_default_grid_and_3d_vectors() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    let _ = clear_figure(None);
    let handle = futures::executor::block_on(quiver3_builtin(vec![
        Value::Tensor(mat_tensor(2, 2, &[10.0, 20.0, 30.0, 40.0])),
        Value::Tensor(mat_tensor(2, 2, &[1.0, 0.0, -1.0, 0.5])),
        Value::Tensor(mat_tensor(2, 2, &[0.0, 1.0, 0.5, -0.5])),
        Value::Tensor(mat_tensor(2, 2, &[2.0, 2.0, 1.0, 1.0])),
    ]))
    .unwrap();
    assert!(handle.is_finite());
    let fig = clone_figure(current_figure_handle()).unwrap();
    let PlotElement::Quiver(quiver) = fig.plots().next().unwrap() else {
        panic!("expected quiver plot");
    };
    assert_eq!(quiver.x, vec![1.0, 1.0, 2.0, 2.0]);
    assert_eq!(quiver.y, vec![1.0, 2.0, 1.0, 2.0]);
    assert_eq!(quiver.z.as_ref().unwrap(), &vec![10.0, 20.0, 30.0, 40.0]);
    assert_eq!(quiver.w.as_ref().unwrap(), &vec![2.0, 2.0, 1.0, 1.0]);
}

#[test]
fn quiver3_default_grid_covers_all_nd_elements() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    let _ = clear_figure(None);
    let data: Vec<f64> = (1..=8).map(|v| v as f64).collect();
    let handle = futures::executor::block_on(quiver3_builtin(vec![
        Value::Tensor(nd_tensor(vec![2, 2, 2], &data)),
        Value::Tensor(nd_tensor(vec![2, 2, 2], &[1.0; 8])),
        Value::Tensor(nd_tensor(vec![2, 2, 2], &[0.0; 8])),
        Value::Tensor(nd_tensor(vec![2, 2, 2], &[0.5; 8])),
    ]))
    .unwrap();
    assert!(handle.is_finite());
    let fig = clone_figure(current_figure_handle()).unwrap();
    let PlotElement::Quiver(quiver) = fig.plots().next().unwrap() else {
        panic!("expected quiver plot");
    };
    assert_eq!(quiver.x.len(), 8);
    assert_eq!(quiver.y.len(), 8);
    assert_eq!(quiver.z.as_ref().unwrap().len(), 8);
    assert_eq!(quiver.x, vec![1.0, 1.0, 2.0, 2.0, 1.0, 1.0, 2.0, 2.0]);
    assert_eq!(quiver.y, vec![1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0]);
}

#[test]
fn quiver3_rejects_equal_length_but_different_shapes() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    let _ = clear_figure(None);
    let err = futures::executor::block_on(quiver3_builtin(vec![
        Value::Tensor(vec_tensor(&[1.0, 2.0, 3.0, 4.0])),
        Value::Tensor(mat_tensor(2, 2, &[1.0, 0.0, -1.0, 0.5])),
        Value::Tensor(mat_tensor(2, 2, &[0.0, 1.0, 0.5, -0.5])),
        Value::Tensor(mat_tensor(2, 2, &[2.0, 2.0, 1.0, 1.0])),
    ]))
    .unwrap_err();
    assert_eq!(err.identifier(), Some("RunMat:quiver3:InvalidArgument"));
    assert!(err.message.contains("identical size"));
}

#[test]
fn quiver3_supports_explicit_coordinates_scale_style_and_get() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    let _ = clear_figure(None);
    let handle = futures::executor::block_on(quiver3_builtin(vec![
        Value::Tensor(vec_tensor(&[0.0, 1.0])),
        Value::Tensor(vec_tensor(&[2.0, 3.0])),
        Value::Tensor(vec_tensor(&[4.0, 5.0])),
        Value::Tensor(vec_tensor(&[0.25, 0.5])),
        Value::Tensor(vec_tensor(&[0.75, 1.0])),
        Value::Tensor(vec_tensor(&[1.25, 1.5])),
        Value::Num(2.0),
        Value::String("r".into()),
        Value::String("DisplayName".into()),
        Value::String("field".into()),
    ]))
    .unwrap();
    let fig = clone_figure(current_figure_handle()).unwrap();
    let PlotElement::Quiver(quiver) = fig.plots().next().unwrap() else {
        panic!("expected quiver plot");
    };
    assert_eq!(quiver.scale, 2.0);
    assert_eq!(quiver.label.as_deref(), Some("field"));
    let z_data = get_builtin(vec![Value::Num(handle), Value::String("ZData".into())]).unwrap();
    let Value::Tensor(z_data) = z_data else {
        panic!("expected tensor zdata");
    };
    assert_eq!(z_data.materialize_f64(), vec![4.0, 5.0]);
}

#[test]
fn quiver3_explicit_vectors_read_typed_integer_storage_exactly() {
    let wide = Value::Int(runmat_value::IntValue::U64(9_007_199_254_740_993));
    let (_, x, _, _, _, _, _, tail) = super::parse_quiver3_args(
        crate::builtins::common::test_support::builtin_arguments(vec![
            wide.clone(),
            wide.clone(),
            wide.clone(),
            wide.clone(),
            wide.clone(),
            wide.clone(),
            Value::from("r"),
        ]),
    )
    .expect("native integer scalars select explicit-six form");
    assert_eq!(x, wide);
    assert_eq!(tail.len(), 1);
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    let _ = clear_figure(None);
    let handle = futures::executor::block_on(quiver3_builtin(vec![
        Value::Tensor(int_vec_tensor(vec![0, 1])),
        Value::Tensor(int_vec_tensor(vec![2, 3])),
        Value::Tensor(int_vec_tensor(vec![4, 5])),
        Value::Tensor(int_vec_tensor(vec![6, 7])),
        Value::Tensor(int_vec_tensor(vec![8, 9])),
        Value::Tensor(int_vec_tensor(vec![10, 11])),
    ]))
    .unwrap();
    assert!(handle.is_finite());
    let fig = clone_figure(current_figure_handle()).unwrap();
    let PlotElement::Quiver(quiver) = fig.plots().next().unwrap() else {
        panic!("expected quiver plot");
    };
    assert_eq!(quiver.x, vec![0.0, 1.0]);
    assert_eq!(quiver.y, vec![2.0, 3.0]);
    assert_eq!(quiver.z.as_ref().unwrap(), &vec![4.0, 5.0]);
    assert_eq!(quiver.u, vec![6.0, 7.0]);
    assert_eq!(quiver.v, vec![8.0, 9.0]);
    assert_eq!(quiver.w.as_ref().unwrap(), &vec![10.0, 11.0]);
}

#[test]
fn quiver3_properties_preserve_wide_integer_source_storage() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    let _ = clear_figure(None);
    let wide = (1_u64 << 53) + 1;
    let w = Tensor::new_integer(IntegerStorage::U64(vec![wide, wide + 2]), vec![2])
        .expect("wide w data");
    let handle = futures::executor::block_on(quiver3_builtin(vec![
        Value::Tensor(int_vec_tensor(vec![0, 1])),
        Value::Tensor(int_vec_tensor(vec![2, 3])),
        Value::Tensor(int_vec_tensor(vec![4, 5])),
        Value::Tensor(int_vec_tensor(vec![6, 7])),
        Value::Tensor(int_vec_tensor(vec![8, 9])),
        Value::Tensor(w),
    ]))
    .expect("quiver3");

    let value =
        get_builtin(vec![Value::Num(handle), Value::String("WData".into())]).expect("WData");
    let Value::Tensor(value) = value else {
        panic!("expected tensor WData")
    };
    assert_eq!(
        value.integer_storage(),
        Some(&IntegerStorage::U64(vec![wide, wide + 2]))
    );
}

#[test]
fn quiver3_rejects_mismatched_typed_integer_vector_lengths() {
    let err = materialize_quiver3_components(
        int_vec_tensor(vec![0, 1]),
        int_vec_tensor(vec![2]),
        int_vec_tensor(vec![4, 5]),
        int_vec_tensor(vec![6, 7]),
        int_vec_tensor(vec![8, 9]),
        int_vec_tensor(vec![10, 11]),
    )
    .expect_err("mismatched typed vectors should reject");

    assert!(format!("{err:?}").contains("same length"));
}

#[test]
fn quiver3_descriptor_signatures_cover_supported_forms() {
    let labels: Vec<&str> = QUIVER3_DESCRIPTOR
        .signatures
        .iter()
        .map(|sig| sig.label)
        .collect();
    assert!(labels.contains(&"h = quiver3(Z, U, V, W)"));
    assert!(labels.contains(&"h = quiver3(X, Y, Z, U, V, W)"));
    assert!(labels.contains(&"h = quiver3(Z, U, V, W, scaleOrStyleOrNameValue...)"));
    assert!(labels.contains(&"h = quiver3(X, Y, Z, U, V, W, scaleOrStyleOrNameValue...)"));
    assert!(labels.contains(&"h = quiver3(ax, Z, U, V, W)"));
    assert!(labels.contains(&"h = quiver3(ax, X, Y, Z, U, V, W)"));
    assert!(labels.contains(&"h = quiver3(ax, Z, U, V, W, scaleOrStyleOrNameValue...)"));
    assert!(labels.contains(&"h = quiver3(ax, X, Y, Z, U, V, W, scaleOrStyleOrNameValue...)"));
}
