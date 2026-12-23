use super::*;
use crate::builtins::plotting::get::get_builtin;
use crate::builtins::plotting::tests::{ensure_plot_test_env, lock_plot_registry};
use crate::builtins::plotting::{clear_figure, reset_hold_state_for_run};
use runmat_value::IntegerStorage;

fn tensor(rows: usize, cols: usize, data: &[f64]) -> Value {
    Value::Tensor(Tensor::new(data.to_vec(), vec![rows, cols]).expect("patch test tensor"))
}

fn int_tensor(rows: usize, cols: usize, storage: IntegerStorage) -> Value {
    let tensor = Tensor::new_integer(storage, vec![rows, cols]).expect("integer tensor");
    Value::Tensor(tensor)
}

fn setup_plot_test() -> crate::builtins::plotting::state::PlotTestLockGuard {
    let guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    guard
}

#[test]
fn patch_xyc_vector_builds_single_polygon() {
    let plot = parse_patch_plot(vec![
        tensor(3, 1, &[0.0, 1.0, 0.0]),
        tensor(3, 1, &[0.0, 0.0, 1.0]),
        Value::String("r".into()),
    ])
    .unwrap();
    assert_eq!(plot.faces().len(), 1);
    assert_eq!(plot.vertices().len(), 3);
    assert_eq!(plot.face_color(), Vec4::new(1.0, 0.0, 0.0, 1.0));
}

#[test]
fn patch_xy_rgb_row_vector_treats_third_argument_as_color() {
    let plot = parse_patch_plot(vec![
        tensor(1, 3, &[0.0, 1.0, 0.0]),
        tensor(1, 3, &[0.0, 0.0, 1.0]),
        tensor(1, 3, &[1.0, 0.0, 0.0]),
    ])
    .unwrap();
    assert_eq!(plot.vertices().len(), 3);
    assert!(plot.vertices().iter().all(|vertex| vertex.z == 0.0));
    assert_eq!(plot.face_color(), Vec4::new(1.0, 0.0, 0.0, 1.0));
}

#[test]
fn explicit_interpolated_face_color_survives_face_vertex_data_order() {
    let data = tensor(3, 3, &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
    let geometry = [
        tensor(3, 1, &[0.0, 1.0, 0.0]),
        tensor(3, 1, &[0.0, 0.0, 1.0]),
    ];
    for data_first in [false, true] {
        let mut args = geometry.to_vec();
        let colors = [Value::String("FaceVertexCData".into()), data.clone()];
        let mode = [
            Value::String("FaceColor".into()),
            Value::String("interp".into()),
        ];
        if data_first {
            args.extend(colors);
            args.extend(mode);
        } else {
            args.extend(mode);
            args.extend(colors);
        }
        let mut plot = parse_patch_plot(args).expect("interpolated vertex colors");
        assert_eq!(plot.face_color_mode(), PatchFaceColorMode::Interp);
        let vertices = plot.render_data().vertices;
        assert_ne!(vertices[0].color, vertices[1].color);
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn patch_rank_geometry_keeps_row_vectors_and_empty_rank_zero_data() {
    assert_eq!(patch_tensor_dimensions(&[]), (0, 0));
    assert_eq!(patch_tensor_dimensions(&[3]), (1, 3));

    let x = Tensor::new(vec![0.0, 1.0, 0.0], vec![3]).expect("rank-one x");
    let y = Tensor::new(vec![0.0, 0.0, 1.0], vec![3]).expect("rank-one y");
    let color = Tensor::new(vec![1.0, 0.0, 0.0], vec![3]).expect("rank-one color");
    let plot = parse_patch_plot(vec![
        Value::Tensor(x),
        Value::Tensor(y),
        Value::Tensor(color),
    ])
    .expect("rank-one coordinates and RGB row");
    assert_eq!(plot.vertices().len(), 3);
    assert!(plot.vertices().iter().all(|vertex| vertex.z == 0.0));
    assert_eq!(plot.face_color(), Vec4::new(1.0, 0.0, 0.0, 1.0));

    let rank_zero = Tensor::new(vec![1.0], vec![]).expect("rank-zero faces");
    let error = faces_from_tensor(&rank_zero).expect_err("rank-zero faces are empty geometry");
    assert_eq!(error.identifier(), PATCH_ERROR_INVALID_ARGUMENT.identifier);
}

#[test]
fn patch_matrix_columns_build_multiple_polygons() {
    let plot = parse_patch_plot(vec![
        tensor(4, 2, &[0.0, 1.0, 1.0, 0.0, 2.0, 3.0, 3.0, 2.0]),
        tensor(4, 2, &[0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0]),
        Value::String("g".into()),
    ])
    .unwrap();
    assert_eq!(plot.faces().len(), 2);
    assert_eq!(plot.vertices().len(), 8);
}

#[test]
fn patch_three_data_arguments_are_coordinate_colors_not_z() {
    let plot = parse_patch_plot(vec![
        tensor(3, 1, &[0.0, 1.0, 0.0]),
        tensor(3, 1, &[0.0, 0.0, 1.0]),
        tensor(3, 1, &[1.0, 2.0, 3.0]),
        Value::String("FaceColor".into()),
        Value::String("interp".into()),
    ])
    .expect("coordinate indexed colors");
    assert!(plot.vertices().iter().all(|vertex| vertex.z == 0.0));
    assert_eq!(
        plot.color_source_kind(),
        runmat_plot::plots::PatchColorSourceKind::CoordinateGrid
    );
    let (_, _, z, c, _, _) = plot.source_data();
    assert!(z.is_none());
    assert_eq!(c.expect("coordinate colors").shape(), &[3, 1]);

    let mixed_orientation = parse_patch_plot(vec![
        tensor(1, 3, &[0.0, 1.0, 0.0]),
        tensor(3, 1, &[0.0, 0.0, 1.0]),
        tensor(3, 1, &[1.0, 2.0, 3.0]),
    ])
    .expect("vector coordinate orientations preserve color pairing");
    assert_eq!(mixed_orientation.vertices().len(), 3);
    assert_eq!(
        mixed_orientation.color_source_kind(),
        plot.color_source_kind()
    );
}

#[test]
fn patch_xyz_properties_preserve_z_data() {
    let plot = parse_patch_plot(vec![
        Value::String("XData".into()),
        tensor(3, 1, &[0.0, 1.0, 0.0]),
        Value::String("YData".into()),
        tensor(3, 1, &[0.0, 0.0, 1.0]),
        Value::String("ZData".into()),
        tensor(3, 1, &[0.25, 0.5, 0.75]),
    ])
    .unwrap();
    assert_eq!(plot.vertices().len(), 3);
    assert_eq!(plot.vertices()[0].z, 0.25);
    assert_eq!(plot.vertices()[1].z, 0.5);
    assert_eq!(plot.vertices()[2].z, 0.75);
}

#[test]
fn patch_xyz_properties_read_typed_integer_storage_exactly() {
    let plot = parse_patch_plot(vec![
        Value::String("XData".into()),
        int_tensor(3, 1, IntegerStorage::I16(vec![0, 1, 0])),
        Value::String("YData".into()),
        int_tensor(3, 1, IntegerStorage::I16(vec![0, 0, 1])),
        Value::String("ZData".into()),
        int_tensor(3, 1, IntegerStorage::I16(vec![2, 3, 4])),
    ])
    .unwrap();
    assert_eq!(plot.faces(), &[vec![0, 1, 2]]);
    assert_eq!(plot.vertices()[0], Vec3::new(0.0, 0.0, 2.0));
    assert_eq!(plot.vertices()[1], Vec3::new(1.0, 0.0, 3.0));
    assert_eq!(plot.vertices()[2], Vec3::new(0.0, 1.0, 4.0));
}

#[test]
fn patch_xyz_properties_accept_trailing_name_value_pairs() {
    let plot = parse_patch_plot(vec![
        Value::String("XData".into()),
        tensor(3, 1, &[0.0, 1.0, 0.0]),
        Value::String("YData".into()),
        tensor(3, 1, &[0.0, 0.0, 1.0]),
        Value::String("ZData".into()),
        tensor(3, 1, &[0.25, 0.5, 0.75]),
        Value::String("FaceColor".into()),
        Value::String("r".into()),
    ])
    .unwrap();
    assert_eq!(plot.vertices()[0].z, 0.25);
    assert_eq!(plot.vertices()[1].z, 0.5);
    assert_eq!(plot.vertices()[2].z, 0.75);
    assert_eq!(plot.face_color(), Vec4::new(1.0, 0.0, 0.0, 1.0));
}

#[test]
fn patch_xy_accepts_trailing_name_value_pairs() {
    let plot = parse_patch_plot(vec![
        tensor(3, 1, &[0.0, 1.0, 0.0]),
        tensor(3, 1, &[0.0, 0.0, 1.0]),
        Value::String("FaceColor".into()),
        Value::String("r".into()),
        Value::String("EdgeColor".into()),
        Value::String("none".into()),
    ])
    .unwrap();
    assert_eq!(plot.face_color(), Vec4::new(1.0, 0.0, 0.0, 1.0));
    assert_eq!(plot.edge_color_mode(), PatchEdgeColorMode::None);
}

#[test]
fn patch_faces_vertices_uses_one_based_faces() {
    let plot = parse_patch_plot(vec![
        Value::String("Faces".into()),
        tensor(1, 3, &[1.0, 2.0, 3.0]),
        Value::String("Vertices".into()),
        tensor(3, 2, &[0.0, 1.0, 0.0, 0.0, 0.0, 1.0]),
        Value::String("EdgeColor".into()),
        Value::String("none".into()),
    ])
    .unwrap();
    assert_eq!(plot.faces(), &[vec![0, 1, 2]]);
    assert_eq!(plot.edge_color_mode(), PatchEdgeColorMode::None);
}

#[test]
fn patch_faces_vertices_read_typed_integer_storage_exactly() {
    let plot = parse_patch_plot(vec![
        Value::String("Faces".into()),
        int_tensor(1, 3, IntegerStorage::I16(vec![1, 2, 3])),
        Value::String("Vertices".into()),
        int_tensor(3, 2, IntegerStorage::I16(vec![0, 1, 0, 0, 0, 1])),
    ])
    .unwrap();
    assert_eq!(plot.faces(), &[vec![0, 1, 2]]);
    assert_eq!(plot.vertices()[0], Vec3::new(0.0, 0.0, 0.0));
    assert_eq!(plot.vertices()[1], Vec3::new(1.0, 0.0, 0.0));
    assert_eq!(plot.vertices()[2], Vec3::new(0.0, 1.0, 0.0));
}

#[test]
fn patch_faces_vertices_properties_retain_integer_storage() {
    let _guard = setup_plot_test();
    let faces = IntegerStorage::I16(vec![1, 2, 3]);
    let vertices = IntegerStorage::I16(vec![0, 1, 0, 0, 0, 1]);
    let handle = crate::call_builtin(
        "patch",
        &[
            Value::String("Faces".into()),
            int_tensor(1, 3, faces.clone()),
            Value::String("Vertices".into()),
            int_tensor(3, 2, vertices.clone()),
        ],
    )
    .expect("integer patch");
    let Value::Num(handle) = handle.value() else {
        panic!("expected patch handle");
    };
    let handle = *handle;
    let retained_faces =
        get_builtin(vec![Value::Num(handle), Value::String("Faces".into())]).expect("patch Faces");
    let retained_vertices = get_builtin(vec![Value::Num(handle), Value::String("Vertices".into())])
        .expect("patch Vertices");

    assert!(
        matches!(retained_faces, Value::Tensor(tensor) if tensor.shape() == [1, 3] && tensor.integer_storage() == Some(&faces))
    );
    assert!(
        matches!(retained_vertices, Value::Tensor(tensor) if tensor.shape() == [3, 2] && tensor.integer_storage() == Some(&vertices))
    );
}

#[test]
fn patch_typed_axes_alias_is_gated_before_plotting() {
    let _guard = setup_plot_test();
    let axes = crate::builtins::plotting::gca::gca_builtin(Vec::new()).expect("axes handle");
    let Value::Num(axes) = axes else {
        panic!("expected numeric axes handle");
    };
    let _strict = crate::compatibility::push_runmat_extensions_enabled(false);
    let error = patch_builtin(crate::builtins::common::test_support::builtin_arguments(
        vec![
            Value::Int(runmat_value::IntValue::U64(axes as u64)),
            tensor(3, 1, &[0.0, 1.0, 0.0]),
            tensor(3, 1, &[0.0, 0.0, 1.0]),
        ],
    ))
    .expect_err("typed axes alias must be gated");

    assert_eq!(
        error.identifier(),
        Some("RunMat:compatibility:PatchIntegerAxesHandleExtension")
    );
}

#[test]
fn patch_rejects_invalid_integer_relevant_properties_without_clamping() {
    let base = || {
        vec![
            Value::String("XData".into()),
            tensor(3, 1, &[0.0, 1.0, 0.0]),
            Value::String("YData".into()),
            tensor(3, 1, &[0.0, 0.0, 1.0]),
        ]
    };
    for (name, value) in [
        ("FaceAlpha", Value::Num(2.0)),
        ("EdgeAlpha", Value::Num(-0.5)),
        ("LineWidth", Value::Int(runmat_value::IntValue::I16(0))),
        ("Visible", Value::Int(runmat_value::IntValue::U8(2))),
        ("FutureProperty", Value::Num(1.0)),
    ] {
        let mut args = base();
        args.push(Value::String(name.into()));
        args.push(value);
        assert!(parse_patch_plot(args).is_err(), "{name} must be rejected");
    }
}

#[test]
fn patch_registers_as_dispatch_builtin_and_returns_handle() {
    let _guard = setup_plot_test();
    let handle = crate::call_builtin(
        "patch",
        &[
            tensor(3, 1, &[0.0, 1.0, 0.0]),
            tensor(3, 1, &[0.0, 0.0, 1.0]),
            Value::String("b".into()),
        ],
    )
    .expect("patch builtin should dispatch");
    let Value::Num(handle) = handle.value() else {
        panic!("expected numeric graphics handle");
    };
    let handle = *handle;
    let ty = crate::call_builtin("get", &[Value::Num(handle), Value::String("Type".into())])
        .expect("get patch type");
    assert_eq!(ty.value(), &Value::String("patch".into()));
}

#[test]
fn patch_get_visible_tracks_set_visible() {
    let _guard = setup_plot_test();
    let handle = crate::call_builtin(
        "patch",
        &[
            tensor(3, 1, &[0.0, 1.0, 0.0]),
            tensor(3, 1, &[0.0, 0.0, 1.0]),
            Value::String("b".into()),
        ],
    )
    .expect("patch builtin should dispatch");
    let Value::Num(handle) = handle.value() else {
        panic!("expected numeric graphics handle");
    };
    let handle = *handle;
    crate::call_builtin(
        "set",
        &[
            Value::Num(handle),
            Value::String("Visible".into()),
            Value::Bool(false),
        ],
    )
    .expect("set patch visible");

    let visible = crate::call_builtin(
        "get",
        &[Value::Num(handle), Value::String("Visible".into())],
    )
    .expect("get patch visible");
    assert_eq!(visible.value(), &Value::Bool(false));

    let all = crate::call_builtin("get", &[Value::Num(handle)]).expect("get patch struct");
    let Value::Struct(st) = all.value() else {
        panic!("expected patch property struct");
    };
    assert_eq!(st.fields.get("Visible"), Some(&Value::Bool(false)));
}

#[test]
fn patch_descriptor_includes_core_signatures() {
    let labels: Vec<&str> = PATCH_DESCRIPTOR
        .signatures
        .iter()
        .map(|sig| sig.label)
        .collect();
    assert!(labels.contains(&"h = patch(X, Y, C)"));
    assert!(labels.contains(&"h = patch(S)"));
    assert!(labels.contains(&"h = patch(ax, ...)"));
}

#[test]
fn patch_missing_input_uses_stable_identifier() {
    let err = patch_builtin(crate::builtins::common::test_support::builtin_arguments(
        Vec::new(),
    ))
    .expect_err("expected patch argument validation error");
    assert_eq!(err.identifier(), PATCH_ERROR_INVALID_ARGUMENT.identifier);
}
