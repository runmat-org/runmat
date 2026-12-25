use super::*;
use runmat_builtins::{
    BuiltinIntegerInputAvailability, FILL_INTEGER_CAPABILITIES as INTEGER_CAPABILITIES,
};
fn fill_builtin(args: Vec<Value>) -> crate::BuiltinResult<Value> {
    super::fill_builtin(
        crate::context::legacy::active(),
        crate::builtins::common::test_support::builtin_arguments(args),
    )
}

use crate::builtins::plotting::get::get_builtin;
use crate::builtins::plotting::tests::{ensure_plot_test_env, lock_plot_registry};
use crate::builtins::plotting::{
    clear_figure, clone_figure, current_figure_handle, reset_hold_state_for_run,
};
use runmat_value::{IntValue, IntegerStorage};

fn setup() -> crate::builtins::plotting::state::PlotTestLockGuard {
    let guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    guard
}

fn integer_tensor(storage: IntegerStorage, shape: Vec<usize>) -> Value {
    Value::Tensor(Tensor::new_integer(storage, shape).expect("integer patch data"))
}

#[test]
fn fill_rgb_literal_and_indexed_colors_keep_distinct_patch_sources() {
    let parse = |color| {
        let args = crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Tensor(Tensor::new(vec![0.0, 1.0, 1.0, 0.0], vec![4, 1]).unwrap()),
            Value::Tensor(Tensor::new(vec![0.0, 0.0, 1.0, 1.0], vec![4, 1]).unwrap()),
            color,
        ]);
        let mut groups = parse_groups(args).unwrap();
        assert_eq!(groups.len(), 1);
        crate::builtins::plotting::patch::parse_patch_plot(groups.pop().unwrap()).unwrap()
    };
    let rgb = parse(Value::Tensor(
        Tensor::new(vec![0.3, 0.6, 0.9], vec![1, 3]).unwrap(),
    ));
    assert_eq!(rgb.face_color(), glam::Vec4::new(0.3, 0.6, 0.9, 1.0));
    assert_eq!(
        rgb.face_color_mode(),
        runmat_plot::plots::PatchFaceColorMode::Color
    );
    assert!(rgb.source_data().3.is_none());

    let indexed = parse(integer_tensor(
        IntegerStorage::U16(vec![1, 2, 3, 4]),
        vec![4, 1],
    ));
    assert_eq!(
        indexed.color_source_kind(),
        runmat_plot::plots::PatchColorSourceKind::CoordinateGrid
    );
    let colors = indexed.source_data().3.unwrap();
    assert_eq!(colors.shape(), [4, 1]);
    assert_eq!(
        colors.storage(),
        &runmat_value::NumericStorage::U16(vec![1, 2, 3, 4])
    );

    let scalar = parse(Value::Int(IntValue::U8(2)));
    assert_eq!(
        scalar.color_source_kind(),
        runmat_plot::plots::PatchColorSourceKind::FaceVertex
    );
    assert_eq!(
        scalar.source_data().3.unwrap().storage(),
        &runmat_value::NumericStorage::U8(vec![2])
    );
}

#[test]
fn fill_preserves_wide_integer_xdata_and_shape() {
    let _guard = setup();
    let wide = 9_007_199_254_740_993_u64;
    let handle = fill_builtin(vec![
        integer_tensor(IntegerStorage::U64(vec![wide, 1, 0]), vec![1, 3]),
        integer_tensor(IntegerStorage::U64(vec![0, 0, 1]), vec![1, 3]),
        Value::Int(IntValue::U8(1)),
    ])
    .expect("integer fill plot");
    let Value::Num(handle) = handle else {
        panic!("expected scalar Patch handle");
    };
    let x_data = get_builtin(vec![Value::Num(handle), Value::from("XData")]).expect("Patch XData");
    let Value::Tensor(x_data) = x_data else {
        panic!("expected typed XData tensor");
    };
    assert_eq!(x_data.shape(), [1, 3]);
    assert_eq!(
        x_data.integer_storage(),
        Some(&IntegerStorage::U64(vec![wide, 1, 0]))
    );
}

#[test]
fn fill_declares_all_integer_coordinate_color_capabilities() {
    assert_eq!(INTEGER_CAPABILITIES.len(), 4);
    for capability in &INTEGER_CAPABILITIES[..3] {
        assert_eq!(capability.inputs[0].classes.len(), 8);
        assert_eq!(
            capability.inputs[0].availability,
            BuiltinIntegerInputAvailability::Documented
        );
    }
}

#[test]
fn fill_matrix_columns_create_distinct_patches_with_exact_properties() {
    let _guard = setup();
    let wide = 9_007_199_254_740_993_u64;
    let handles = fill_builtin(vec![
        integer_tensor(
            IntegerStorage::U64(vec![wide, 2, 3, wide + 2, 5, 6]),
            vec![3, 2],
        ),
        integer_tensor(IntegerStorage::I16(vec![0, 0, 1, 2, 2, 3]), vec![3, 2]),
        integer_tensor(
            IntegerStorage::U16(vec![10, 20, 30, 40, 50, 60]),
            vec![3, 2],
        ),
    ])
    .expect("matrix fill");
    let Value::Tensor(handles) = handles else {
        panic!("expected patch handle vector");
    };
    let handles = handles.materialize_f64();
    assert_eq!(handles.len(), 2);
    assert_eq!(clone_figure(current_figure_handle()).unwrap().len(), 2);

    for (index, expected_x, expected_y, expected_c) in [
        (
            0,
            IntegerStorage::U64(vec![wide, 2, 3]),
            IntegerStorage::I16(vec![0, 0, 1]),
            IntegerStorage::U16(vec![10, 20, 30]),
        ),
        (
            1,
            IntegerStorage::U64(vec![wide + 2, 5, 6]),
            IntegerStorage::I16(vec![2, 2, 3]),
            IntegerStorage::U16(vec![40, 50, 60]),
        ),
    ] {
        for (property, expected) in [
            ("XData", expected_x),
            ("YData", expected_y),
            ("CData", expected_c),
        ] {
            let Value::Tensor(data) =
                get_builtin(vec![Value::Num(handles[index]), Value::from(property)])
                    .expect("exact Patch property")
            else {
                panic!("expected typed {property}");
            };
            assert_eq!(data.shape(), [3, 1]);
            assert_eq!(data.integer_storage(), Some(&expected));
        }
    }
}

#[test]
fn fill_accepts_equal_length_vectors_with_different_orientations() {
    let _guard = setup();
    let wide = 9_007_199_254_740_993_u64;
    let handle = fill_builtin(vec![
        integer_tensor(IntegerStorage::U64(vec![wide, 2, 3]), vec![1, 3]),
        integer_tensor(IntegerStorage::I16(vec![0, 0, 1]), vec![3, 1]),
        Value::Int(IntValue::U8(1)),
    ])
    .expect("oriented vector fill");
    let Value::Num(handle) = handle else {
        panic!("expected scalar Patch handle");
    };
    for (property, shape, expected) in [
        ("XData", vec![1, 3], IntegerStorage::U64(vec![wide, 2, 3])),
        ("YData", vec![3, 1], IntegerStorage::I16(vec![0, 0, 1])),
    ] {
        let Value::Tensor(data) =
            get_builtin(vec![Value::Num(handle), Value::from(property)]).unwrap()
        else {
            panic!("expected typed {property}");
        };
        assert_eq!(data.shape(), shape);
        assert_eq!(data.integer_storage(), Some(&expected));
    }
}

#[test]
fn fill_broadcasts_shared_wide_integer_vector_across_matrix_columns() {
    let _guard = setup();
    let wide = 9_007_199_254_740_993_u64;
    let handles = fill_builtin(vec![
        integer_tensor(IntegerStorage::U64(vec![wide, 2, 3]), vec![1, 3]),
        integer_tensor(IntegerStorage::I16(vec![0, 0, 1, 2, 2, 3]), vec![3, 2]),
        integer_tensor(
            IntegerStorage::U16(vec![10, 20, 30, 40, 50, 60]),
            vec![3, 2],
        ),
    ])
    .expect("shared-vector matrix fill");
    let Value::Tensor(handles) = handles else {
        panic!("expected Patch handle vector");
    };
    let handles = handles.materialize_f64();
    assert_eq!(handles.len(), 2);
    for (index, expected_y) in [
        IntegerStorage::I16(vec![0, 0, 1]),
        IntegerStorage::I16(vec![2, 2, 3]),
    ]
    .into_iter()
    .enumerate()
    {
        let Value::Tensor(x_data) =
            get_builtin(vec![Value::Num(handles[index]), Value::from("XData")]).unwrap()
        else {
            panic!("expected XData");
        };
        assert_eq!(x_data.shape(), [1, 3]);
        assert_eq!(
            x_data.integer_storage(),
            Some(&IntegerStorage::U64(vec![wide, 2, 3]))
        );
        let Value::Tensor(y_data) =
            get_builtin(vec![Value::Num(handles[index]), Value::from("YData")]).unwrap()
        else {
            panic!("expected YData");
        };
        assert_eq!(y_data.shape(), [3, 1]);
        assert_eq!(y_data.integer_storage(), Some(&expected_y));
    }
}
