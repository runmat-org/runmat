use super::*;
use runmat_builtins::FILL3_DESCRIPTOR;
fn fill3_builtin(args: Vec<Value>) -> crate::BuiltinResult<Value> {
    super::fill3_builtin(
        crate::context::legacy::active(),
        crate::builtins::common::test_support::builtin_arguments(args),
    )
}

use crate::builtins::plotting::get::get_builtin;
use crate::builtins::plotting::tests::{ensure_plot_test_env, lock_plot_registry};
use crate::builtins::plotting::{clear_figure, clone_figure, current_figure_handle};
use glam::Vec4;
use runmat_plot::plots::figure::PlotElement;
use runmat_plot::plots::{PatchEdgeColorMode, PatchFaceColorMode};
use runmat_value::IntegerStorage;

fn setup() -> crate::builtins::plotting::state::PlotTestLockGuard {
    let guard = lock_plot_registry();
    ensure_plot_test_env();
    super::super::state::reset_hold_state_for_run();
    let _ = clear_figure(None);
    guard
}

fn tensor(rows: usize, cols: usize, data: &[f64]) -> Value {
    Value::Tensor(Tensor::new(data.to_vec(), vec![rows, cols]).expect("fill3 test tensor"))
}

fn integer_tensor(storage: IntegerStorage, shape: Vec<usize>) -> Value {
    Value::Tensor(Tensor::new_integer(storage, shape).expect("fill3 integer tensor"))
}

#[test]
fn fill3_preserves_wide_integer_coordinate_and_cdata_properties() {
    let _guard = setup();
    let wide = 9_007_199_254_740_993_u64;
    let handle = fill3_builtin(vec![
        integer_tensor(IntegerStorage::U64(vec![wide, 1, 0]), vec![1, 3]),
        integer_tensor(IntegerStorage::U64(vec![0, 0, 1]), vec![1, 3]),
        integer_tensor(IntegerStorage::I64(vec![0, 1, 2]), vec![1, 3]),
        integer_tensor(IntegerStorage::U16(vec![1]), vec![1, 1]),
    ])
    .expect("integer fill3");
    let Value::Num(handle) = handle else {
        panic!("expected scalar Patch handle");
    };
    let Value::Tensor(x_data) =
        get_builtin(vec![Value::Num(handle), Value::from("XData")]).unwrap()
    else {
        panic!("expected XData tensor");
    };
    assert_eq!(x_data.shape(), [1, 3]);
    assert_eq!(
        x_data.integer_storage(),
        Some(&IntegerStorage::U64(vec![wide, 1, 0]))
    );
    let Value::Tensor(c_data) =
        get_builtin(vec![Value::Num(handle), Value::from("CData")]).unwrap()
    else {
        panic!("expected CData tensor");
    };
    assert_eq!(
        c_data.integer_storage(),
        Some(&IntegerStorage::U16(vec![1]))
    );
}

#[test]
fn fill3_positional_color_string_builds_patch() {
    let _guard = setup();
    let handle = fill3_builtin(vec![
        tensor(3, 1, &[0.0, 1.0, 0.0]),
        tensor(3, 1, &[0.0, 0.0, 1.0]),
        tensor(3, 1, &[0.0, 0.5, 0.0]),
        Value::String("r".into()),
    ])
    .unwrap();

    assert!(matches!(handle, Value::Num(_)));
    let figure = clone_figure(current_figure_handle()).unwrap();
    assert_eq!(figure.len(), 1);
    let meta = figure.axes_metadata(0).unwrap();
    assert_eq!(meta.view_azimuth_deg, Some(-37.5));
    assert_eq!(meta.view_elevation_deg, Some(30.0));
    let Some(PlotElement::Patch(patch)) = figure.plots().next() else {
        panic!("expected patch plot");
    };
    assert!(patch.force_3d());
    assert_eq!(patch.faces().len(), 1);
    assert_eq!(patch.vertices()[1].z, 0.5);
    assert_eq!(patch.face_color(), Vec4::new(1.0, 0.0, 0.0, 1.0));
}

#[test]
fn fill3_multiple_polygon_groups_return_handle_vector() {
    let _guard = setup();
    let handles = fill3_builtin(vec![
        tensor(3, 1, &[0.0, 1.0, 0.0]),
        tensor(3, 1, &[0.0, 0.0, 1.0]),
        tensor(3, 1, &[0.0, 0.0, 0.0]),
        Value::String("g".into()),
        tensor(4, 1, &[2.0, 3.0, 3.0, 2.0]),
        tensor(4, 1, &[0.0, 0.0, 1.0, 1.0]),
        tensor(4, 1, &[1.0, 1.0, 1.0, 1.0]),
        tensor(1, 3, &[0.0, 0.0, 1.0]),
    ])
    .unwrap();

    let Value::Tensor(handles) = handles else {
        panic!("expected vector of handles");
    };
    assert_eq!(handles.materialize_f64().len(), 2);
    let figure = clone_figure(current_figure_handle()).unwrap();
    assert_eq!(figure.len(), 2);
    let patches = figure.plots().collect::<Vec<_>>();
    let PlotElement::Patch(first) = patches[0] else {
        panic!("expected first patch plot");
    };
    assert_eq!(first.vertices()[0].z, 0.0);
    assert_eq!(first.face_color(), Vec4::new(0.0, 1.0, 0.0, 1.0));
    let PlotElement::Patch(second) = patches[1] else {
        panic!("expected second patch plot");
    };
    assert_eq!(second.vertices()[0].z, 1.0);
    assert_eq!(second.face_color(), Vec4::new(0.0, 0.0, 1.0, 1.0));
}

#[test]
fn fill3_matrix_columns_create_distinct_patches_with_exact_properties() {
    let _guard = setup();
    let wide = 9_007_199_254_740_993_u64;
    let handles = fill3_builtin(vec![
        integer_tensor(
            IntegerStorage::U64(vec![wide, 2, 3, wide + 2, 5, 6]),
            vec![3, 2],
        ),
        integer_tensor(IntegerStorage::I16(vec![0, 0, 1, 2, 2, 3]), vec![3, 2]),
        integer_tensor(IntegerStorage::I32(vec![7, 8, 9, 10, 11, 12]), vec![3, 2]),
        integer_tensor(
            IntegerStorage::U16(vec![10, 20, 30, 40, 50, 60]),
            vec![3, 2],
        ),
    ])
    .expect("matrix fill3");
    let Value::Tensor(handles) = handles else {
        panic!("expected patch handle vector");
    };
    let handles = handles.materialize_f64();
    assert_eq!(handles.len(), 2);
    assert_eq!(clone_figure(current_figure_handle()).unwrap().len(), 2);

    for (index, expected) in [
        [
            IntegerStorage::U64(vec![wide, 2, 3]),
            IntegerStorage::I16(vec![0, 0, 1]),
            IntegerStorage::I32(vec![7, 8, 9]),
            IntegerStorage::U16(vec![10, 20, 30]),
        ],
        [
            IntegerStorage::U64(vec![wide + 2, 5, 6]),
            IntegerStorage::I16(vec![2, 2, 3]),
            IntegerStorage::I32(vec![10, 11, 12]),
            IntegerStorage::U16(vec![40, 50, 60]),
        ],
    ]
    .into_iter()
    .enumerate()
    {
        for (property, expected) in ["XData", "YData", "ZData", "CData"]
            .into_iter()
            .zip(expected)
        {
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
fn fill3_accepts_equal_length_vectors_with_different_orientations() {
    let _guard = setup();
    let wide = 9_007_199_254_740_993_u64;
    let handle = fill3_builtin(vec![
        integer_tensor(IntegerStorage::U64(vec![wide, 2, 3]), vec![1, 3]),
        integer_tensor(IntegerStorage::I16(vec![0, 0, 1]), vec![3, 1]),
        integer_tensor(IntegerStorage::I32(vec![7, 8, 9]), vec![1, 3]),
        integer_tensor(IntegerStorage::U16(vec![10]), vec![1, 1]),
    ])
    .expect("oriented vector fill3");
    let Value::Num(handle) = handle else {
        panic!("expected scalar Patch handle");
    };
    for (property, shape, expected) in [
        ("XData", vec![1, 3], IntegerStorage::U64(vec![wide, 2, 3])),
        ("YData", vec![3, 1], IntegerStorage::I16(vec![0, 0, 1])),
        ("ZData", vec![1, 3], IntegerStorage::I32(vec![7, 8, 9])),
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
fn fill3_broadcasts_shared_wide_integer_vector_across_matrix_columns() {
    let _guard = setup();
    let wide = 9_007_199_254_740_993_u64;
    let handles = fill3_builtin(vec![
        integer_tensor(IntegerStorage::U64(vec![wide, 2, 3]), vec![3, 1]),
        integer_tensor(IntegerStorage::I16(vec![0, 0, 1, 2, 2, 3]), vec![3, 2]),
        integer_tensor(IntegerStorage::I32(vec![7, 8, 9, 10, 11, 12]), vec![3, 2]),
        integer_tensor(
            IntegerStorage::U16(vec![10, 20, 30, 40, 50, 60]),
            vec![3, 2],
        ),
    ])
    .expect("shared-vector matrix fill3");
    let Value::Tensor(handles) = handles else {
        panic!("expected Patch handle vector");
    };
    let handles = handles.materialize_f64();
    assert_eq!(handles.len(), 2);
    for (index, expected_y, expected_z) in [
        (
            0,
            IntegerStorage::I16(vec![0, 0, 1]),
            IntegerStorage::I32(vec![7, 8, 9]),
        ),
        (
            1,
            IntegerStorage::I16(vec![2, 2, 3]),
            IntegerStorage::I32(vec![10, 11, 12]),
        ),
    ] {
        let Value::Tensor(x_data) =
            get_builtin(vec![Value::Num(handles[index]), Value::from("XData")]).unwrap()
        else {
            panic!("expected XData");
        };
        assert_eq!(x_data.shape(), [3, 1]);
        assert_eq!(
            x_data.integer_storage(),
            Some(&IntegerStorage::U64(vec![wide, 2, 3]))
        );
        for (property, expected) in [("YData", expected_y), ("ZData", expected_z)] {
            let Value::Tensor(data) =
                get_builtin(vec![Value::Num(handles[index]), Value::from(property)]).unwrap()
            else {
                panic!("expected {property}");
            };
            assert_eq!(data.shape(), [3, 1]);
            assert_eq!(data.integer_storage(), Some(&expected));
        }
    }
}

#[test]
fn fill3_trailing_patch_properties_apply_to_each_group() {
    let _guard = setup();
    let handle = fill3_builtin(vec![
        tensor(3, 1, &[0.0, 1.0, 0.0]),
        tensor(3, 1, &[0.0, 0.0, 1.0]),
        tensor(3, 1, &[0.25, 0.5, 0.75]),
        tensor(1, 3, &[0.25, 0.5, 0.75]),
        Value::String("EdgeColor".into()),
        Value::String("none".into()),
        Value::String("FaceAlpha".into()),
        Value::Num(0.5),
    ])
    .unwrap();

    let Value::Num(handle) = handle else {
        panic!("expected scalar handle");
    };
    assert_eq!(
        get_builtin(vec![Value::Num(handle), Value::String("Type".into())]).unwrap(),
        Value::String("patch".into())
    );
    let figure = clone_figure(current_figure_handle()).unwrap();
    let Some(PlotElement::Patch(patch)) = figure.plots().next() else {
        panic!("expected patch plot");
    };
    assert_eq!(patch.face_color(), Vec4::new(0.25, 0.5, 0.75, 1.0));
    assert_eq!(patch.edge_color_mode(), PatchEdgeColorMode::None);
    assert_eq!(patch.face_color_mode(), PatchFaceColorMode::Color);
    assert_eq!(patch.face_alpha(), 0.5);
}

#[test]
fn fill3_unknown_trailing_string_keys_are_property_pairs() {
    let args = vec![
        tensor(3, 1, &[0.0, 1.0, 0.0]),
        tensor(3, 1, &[0.0, 0.0, 1.0]),
        tensor(3, 1, &[0.25, 0.5, 0.75]),
        tensor(1, 3, &[0.25, 0.5, 0.75]),
        Value::String("FuturePatchProperty".into()),
        Value::Num(1.0),
        Value::CharArray(runmat_value::CharArray::new_row("AnotherFutureProperty")),
        Value::String("value".into()),
    ];

    assert_eq!(
        find_trailing_property_start(crate::call::FunctionArgumentView::from_slice(&args)),
        4
    );
}

#[test]
fn fill3_string_color_before_dangling_property_reports_pair_error() {
    let err = fill3_builtin(vec![
        tensor(3, 1, &[0.0, 1.0, 0.0]),
        tensor(3, 1, &[0.0, 0.0, 1.0]),
        tensor(3, 1, &[0.25, 0.5, 0.75]),
        Value::String("r".into()),
        Value::String("EdgeColor".into()),
    ])
    .unwrap_err()
    .to_string();

    assert!(err.contains("property/value arguments must come in pairs"));
}

#[test]
fn fill3_descriptor_signatures_cover_supported_forms() {
    let labels: Vec<&str> = FILL3_DESCRIPTOR
        .signatures
        .iter()
        .map(|sig| sig.label)
        .collect();
    assert!(labels.contains(&"h = fill3(X, Y, Z, C)"));
    assert!(labels.contains(&"h = fill3(X1, Y1, Z1, C1, ..., Xn, Yn, Zn, Cn)"));
    assert!(labels.contains(&"h = fill3(ax, X, Y, Z, C)"));
    assert!(labels.contains(&"h = fill3(ax, X1, Y1, Z1, C1, ..., Name, Value, ...)"));
}

#[test]
fn fill3_missing_args_uses_stable_identifier() {
    let _guard = setup();
    let err = fill3_builtin(vec![]).expect_err("missing args should fail");
    assert_eq!(err.identifier(), FILL3_ERROR_INVALID_ARGUMENT.identifier);
}
