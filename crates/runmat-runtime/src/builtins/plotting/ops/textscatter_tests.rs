use super::*;
use crate::builtins::plotting::get::get_builtin;
use crate::builtins::plotting::set::set_builtin;
use crate::builtins::plotting::tests::{ensure_plot_test_env, lock_plot_registry};
use crate::builtins::plotting::{
    clear_figure, clone_figure, current_figure_handle, reset_hold_state_for_run,
};

fn setup() -> crate::builtins::plotting::state::PlotTestLockGuard {
    let guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    guard
}

fn row(values: &[f64]) -> Value {
    Value::Tensor(Tensor::new_2d(values.to_vec(), 1, values.len()).unwrap())
}

fn int_tensor(values: Vec<i16>, rows: usize, cols: usize) -> Tensor {
    Tensor::new_integer(runmat_value::IntegerStorage::I16(values), vec![rows, cols])
        .expect("integer tensor")
}

#[test]
fn typed_integer_tensor_is_not_empty_when_mirror_is_cleared() {
    let value = Value::Tensor(int_tensor(vec![1, 2], 1, 2));
    assert!(!is_empty_numeric(&value));
    assert!(is_empty_numeric(&Value::Tensor(
        Tensor::new(Vec::new(), vec![0, 0]).expect("empty tensor")
    )));
}

#[test]
fn textscatter_coordinates_read_typed_integer_storage_exactly() {
    let (x, y, z) = coordinates_from_matrix(
        &int_tensor(vec![1, 2, 3, 4, 5, 6], 2, 3),
        3,
        TEXTSCATTER3_NAME,
    )
    .expect("coordinates");

    assert_eq!(x.storage(), &runmat_value::NumericStorage::I16(vec![1, 2]));
    assert_eq!(y.storage(), &runmat_value::NumericStorage::I16(vec![3, 4]));
    assert_eq!(
        z.unwrap().storage(),
        &runmat_value::NumericStorage::I16(vec![5, 6])
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn textscatter_preserves_dense_rank_one_coordinate_matrix_geometry() {
    let _guard = setup();
    let labels = StringArray::new(vec!["point".into()], vec![1, 1]).expect("label");
    let handle = futures::executor::block_on(textscatter_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Tensor(Tensor::new(vec![4.0, 5.0], vec![2]).expect("rank-one coordinates")),
            Value::StringArray(labels.clone()),
        ]),
    ))
    .expect("rank-one two-column coordinate matrix is one point");
    assert!(handle.is_finite());

    let error = futures::executor::block_on(textscatter_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Tensor(Tensor::new(vec![4.0], Vec::new()).expect("rank-zero coordinates")),
            Value::StringArray(labels),
        ]),
    ))
    .expect_err("rank-zero coordinate data has no matrix columns");
    assert!(error.message().contains("coordinate matrix must be N-by-2"));
}

#[test]
fn textscatter_vector_coordinates_read_typed_integer_storage_exactly() {
    let _guard = setup();
    let labels = runmat_value::StringArray::new(vec!["a".to_string(), "b".to_string()], vec![1, 2])
        .expect("labels");
    let handle = futures::executor::block_on(textscatter3_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Tensor(int_tensor(vec![1, 2], 1, 2)),
            Value::Tensor(int_tensor(vec![3, 4], 1, 2)),
            Value::Tensor(int_tensor(vec![5, 6], 1, 2)),
            Value::StringArray(labels),
        ]),
    ))
    .expect("textscatter3");
    assert!(handle.is_finite());
}

#[test]
fn textscatter_get_and_set_preserve_wide_integer_coordinate_storage() {
    let _guard = setup();
    let wide = 9_007_199_254_740_993_u64;
    let labels = StringArray::new(vec!["a".into(), "b".into()], vec![1, 2]).unwrap();
    let x = Tensor::from_numeric_storage(
        runmat_value::NumericStorage::U64(vec![wide, wide + 1]),
        vec![1, 2],
    )
    .unwrap();
    let handle = futures::executor::block_on(textscatter_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Tensor(x),
            row(&[3.0, 4.0]),
            Value::StringArray(labels),
        ]),
    ))
    .unwrap();

    let actual = Tensor::try_from(
        &get_builtin(vec![Value::Num(handle), Value::String("XData".into())]).unwrap(),
    )
    .unwrap()
    .into_numeric_storage()
    .unwrap();
    assert_eq!(
        actual,
        runmat_value::NumericStorage::U64(vec![wide, wide + 1])
    );

    let replacement = Tensor::from_numeric_storage(
        runmat_value::NumericStorage::I64(vec![-(wide as i64), wide as i64]),
        vec![2, 1],
    )
    .unwrap();
    set_builtin(vec![
        Value::Num(handle),
        Value::String("XData".into()),
        Value::Tensor(replacement),
    ])
    .unwrap();
    let actual = Tensor::try_from(
        &get_builtin(vec![Value::Num(handle), Value::String("XData".into())]).unwrap(),
    )
    .unwrap();
    assert_eq!(actual.shape(), [2, 1]);
    assert_eq!(
        actual.into_numeric_storage().unwrap(),
        runmat_value::NumericStorage::I64(vec![-(wide as i64), wide as i64])
    );
}

#[test]
fn textscatter_documented_integer_coordinates_remain_available_in_compatibility_mode() {
    let _guard = setup();
    let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
    let labels = StringArray::new(vec!["a".into(), "b".into()], vec![1, 2]).unwrap();
    let handle = futures::executor::block_on(textscatter_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Tensor(int_tensor(vec![1, 2], 1, 2)),
            Value::Tensor(int_tensor(vec![3, 4], 1, 2)),
            Value::StringArray(labels),
        ]),
    ))
    .expect("documented integer coordinates");
    let x = Tensor::try_from(
        &get_builtin(vec![Value::Num(handle), Value::String("XData".into())]).unwrap(),
    )
    .unwrap();
    assert_eq!(
        x.into_numeric_storage().unwrap(),
        runmat_value::NumericStorage::I16(vec![1, 2])
    );
}

#[test]
fn textscatter_color_matrix_reads_typed_integer_storage_exactly() {
    assert_eq!(
        color_matrix(
            &Value::Tensor(int_tensor(vec![1, 0, 0, 1, 0, 0], 2, 3)),
            TEXTSCATTER_NAME
        )
        .expect("colors"),
        vec![Vec4::new(1.0, 0.0, 0.0, 1.0), Vec4::new(0.0, 1.0, 0.0, 1.0)]
    );
}

#[test]
fn textscatter_descriptor_covers_core_forms() {
    let labels: Vec<&str> = TEXTSCATTER_DESCRIPTOR
        .signatures
        .iter()
        .map(|sig| sig.label)
        .collect();
    assert!(labels.contains(&"ts = textscatter(x, y, str)"));
    assert!(labels.contains(&"ts = textscatter(xy, str)"));
    let labels3: Vec<&str> = TEXTSCATTER3_DESCRIPTOR
        .signatures
        .iter()
        .map(|sig| sig.label)
        .collect();
    assert!(labels3.contains(&"ts = textscatter3(x, y, z, str)"));
    assert!(labels3.contains(&"ts = textscatter3(xyz, str)"));
}

#[test]
fn textscatter_creates_textscatter_handle_and_annotations() {
    let _guard = setup();
    let labels = Value::StringArray(
        StringArray::new(
            vec!["alpha".into(), "beta".into(), "gamma".into()],
            vec![1, 3],
        )
        .unwrap(),
    );
    let handle = futures::executor::block_on(textscatter_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            row(&[1.0, 2.0, 3.0]),
            row(&[4.0, 5.0, 6.0]),
            labels,
            Value::String("TextDensityPercentage".into()),
            Value::Num(100.0),
            Value::String("MaxTextLength".into()),
            Value::Num(5.0),
        ]),
    ))
    .unwrap();

    assert_eq!(
        get_builtin(vec![Value::Num(handle), Value::String("Type".into())]).unwrap(),
        Value::String("textscatter".into())
    );
    let fig = clone_figure(current_figure_handle()).unwrap();
    assert_eq!(fig.axes_text_annotations(0).len(), 3);
    assert_eq!(fig.axes_text_annotations(0)[0].text, "alpha");
    let x = Tensor::try_from(
        &get_builtin(vec![Value::Num(handle), Value::String("XData".into())]).unwrap(),
    )
    .unwrap();
    assert_eq!(x.materialize_f64(), vec![1.0, 2.0, 3.0]);
}

#[test]
fn textscatter_accepts_coordinate_matrix_and_colordata() {
    let _guard = setup();
    let xy = Value::Tensor(Tensor::new_2d(vec![1.0, 2.0, 3.0, 4.0], 2, 2).unwrap());
    let labels =
        Value::StringArray(StringArray::new(vec!["one".into(), "two".into()], vec![1, 2]).unwrap());
    let colors = Value::Tensor(Tensor::new_2d(vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0], 2, 3).unwrap());
    let handle = futures::executor::block_on(textscatter_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            xy,
            labels,
            Value::String("ColorData".into()),
            colors,
            Value::String("MarkerColor".into()),
            Value::String("auto".into()),
        ]),
    ))
    .unwrap();
    let color_data = Tensor::try_from(
        &get_builtin(vec![Value::Num(handle), Value::String("ColorData".into())]).unwrap(),
    )
    .unwrap();
    assert_eq!(color_data.shape(), [2, 3]);
}

#[test]
fn textscatter3_supports_xyz_matrix_and_zdata() {
    let _guard = setup();
    let xyz =
        Value::Tensor(Tensor::new_2d(vec![1.0, 2.0, 10.0, 20.0, 100.0, 200.0], 2, 3).unwrap());
    let labels =
        Value::StringArray(StringArray::new(vec!["one".into(), "two".into()], vec![1, 2]).unwrap());
    let handle = futures::executor::block_on(textscatter3_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![xyz, labels]),
    ))
    .unwrap();
    let z = Tensor::try_from(
        &get_builtin(vec![Value::Num(handle), Value::String("ZData".into())]).unwrap(),
    )
    .unwrap();
    assert_eq!(z.materialize_f64(), vec![100.0, 200.0]);
}

#[test]
fn textscatter_set_updates_chart_state_and_annotations() {
    let _guard = setup();
    let labels = Value::StringArray(
        StringArray::new(vec!["alphabet".into(), "betatron".into()], vec![1, 2]).unwrap(),
    );
    let handle = futures::executor::block_on(textscatter_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            row(&[1.0, 2.0]),
            row(&[3.0, 4.0]),
            labels,
        ]),
    ))
    .unwrap();
    set_builtin(vec![
        Value::Num(handle),
        Value::String("MaxTextLength".into()),
        Value::Num(5.0),
        Value::String("TextDensityPercentage".into()),
        Value::Num(0.0),
        Value::String("FontSize".into()),
        Value::Num(14.0),
    ])
    .unwrap();
    assert_eq!(
        get_builtin(vec![
            Value::Num(handle),
            Value::String("MaxTextLength".into())
        ])
        .unwrap(),
        Value::Num(5.0)
    );
    let fig = clone_figure(current_figure_handle()).unwrap();
    assert_eq!(fig.axes_text_annotations(0)[0].text, "al...");
    assert!(!fig.axes_text_annotations(0)[0].style.visible);
    assert_eq!(fig.axes_text_annotations(0)[0].style.font_size, Some(14.0));
}

#[test]
fn textscatter_creation_textdata_overrides_positional_labels() {
    let _guard = setup();
    let original = Value::StringArray(
        StringArray::new(vec!["old-a".into(), "old-b".into()], vec![1, 2]).unwrap(),
    );
    let replacement = Value::StringArray(
        StringArray::new(vec!["new-a".into(), "new-b".into()], vec![1, 2]).unwrap(),
    );
    let handle = futures::executor::block_on(textscatter_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            row(&[1.0, 2.0]),
            row(&[3.0, 4.0]),
            original,
            Value::String("TextData".into()),
            replacement,
            Value::String("TextDensityPercentage".into()),
            Value::Num(100.0),
        ]),
    ))
    .unwrap();

    let labels = get_builtin(vec![Value::Num(handle), Value::String("TextData".into())]).unwrap();
    let Value::StringArray(labels) = labels else {
        panic!("expected string array labels");
    };
    assert_eq!(
        labels.data(),
        vec!["new-a".to_string(), "new-b".to_string()]
    );
    let fig = clone_figure(current_figure_handle()).unwrap();
    assert_eq!(fig.axes_text_annotations(0)[0].text, "new-a");
}

#[test]
fn textscatter_set_density_creates_marker_plot_when_needed() {
    let _guard = setup();
    let labels = Value::StringArray(
        StringArray::new(vec!["one".into(), "two".into(), "three".into()], vec![1, 3]).unwrap(),
    );
    let handle = futures::executor::block_on(textscatter_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            row(&[1.0, 2.0, 3.0]),
            row(&[4.0, 5.0, 6.0]),
            labels,
            Value::String("TextDensityPercentage".into()),
            Value::Num(100.0),
        ]),
    ))
    .unwrap();
    let fig = clone_figure(current_figure_handle()).unwrap();
    assert_eq!(fig.len(), 0);

    set_builtin(vec![
        Value::Num(handle),
        Value::String("TextDensityPercentage".into()),
        Value::Num(50.0),
    ])
    .unwrap();
    let fig = clone_figure(current_figure_handle()).unwrap();
    assert_eq!(fig.len(), 1);
}

#[test]
fn textscatter_rejects_zdata_set_on_2d_chart() {
    let _guard = setup();
    let labels =
        Value::StringArray(StringArray::new(vec!["one".into(), "two".into()], vec![1, 2]).unwrap());
    let handle = futures::executor::block_on(textscatter_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            row(&[1.0, 2.0]),
            row(&[3.0, 4.0]),
            labels,
        ]),
    ))
    .unwrap();
    let err = set_builtin(vec![
        Value::Num(handle),
        Value::String("ZData".into()),
        row(&[5.0, 6.0]),
    ])
    .expect_err("2-D textscatter should reject zdata mutation");
    assert!(err
        .to_string()
        .contains("ZData can only be set on textscatter3"));
}

#[test]
fn textscatter_rejects_length_mismatch() {
    let _guard = setup();
    let labels =
        Value::StringArray(StringArray::new(vec!["one".into(), "two".into()], vec![1, 2]).unwrap());
    let err = futures::executor::block_on(textscatter_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            row(&[1.0]),
            row(&[2.0]),
            labels,
        ]),
    ))
    .expect_err("length mismatch");
    assert_eq!(err.identifier(), Some("RunMat:textscatter:InvalidArgument"));
}
