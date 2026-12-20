use super::*;
async fn image_builtin(args: Vec<Value>) -> crate::BuiltinResult<f64> {
    super::image_builtin(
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
};
use runmat_plot::plots::PlotElement;
use runmat_value::IntegerStorage;

fn truecolor_tensor() -> Tensor {
    Tensor::new(
        vec![1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0],
        vec![2, 2, 3],
    )
    .expect("truecolor image")
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn image_input_preserves_indexed_rank_boundaries() {
    let row = Value::Tensor(Tensor::new(vec![1.0, 2.0, 3.0], vec![3]).unwrap());
    let (rows, cols, kind, retained) =
        futures::executor::block_on(classify_image_input(&row, "image")).unwrap();
    assert_eq!((rows, cols), (1, 3));
    assert!(matches!(kind, ImageInputKind::Indexed(_)));
    assert_eq!(retained.shape(), [3]);

    let scalar = Value::Tensor(Tensor::new(vec![1.0], Vec::new()).unwrap());
    let error = match futures::executor::block_on(classify_image_input(&scalar, "image")) {
        Ok(_) => panic!("rank-zero image has no indexed grid extent"),
        Err(error) => error,
    };
    assert!(error.message().contains("at least a 2-D grid"));
}

fn typed_truecolor_tensor() -> Tensor {
    Tensor::new_integer(
        IntegerStorage::U8(vec![255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255]),
        vec![2, 2, 3],
    )
    .expect("typed truecolor")
}

#[test]
fn image_truecolor_builds_image_surface_and_handle() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    let handle =
        futures::executor::block_on(image_builtin(vec![Value::Tensor(truecolor_tensor())]))
            .unwrap();
    let fig = clone_figure(current_figure_handle()).unwrap();
    let PlotElement::Surface(surface) = fig.plots().next().unwrap() else {
        panic!("expected surface");
    };
    assert!(surface.image_mode);
    assert!(surface.color_grid.is_some());
    assert_eq!(
        get_builtin(vec![Value::Num(handle), Value::String("Type".into())]).unwrap(),
        Value::String("image".into())
    );
}

#[test]
fn image_truecolor_reads_typed_integer_storage_without_mirror() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);

    futures::executor::block_on(image_builtin(vec![Value::Tensor(typed_truecolor_tensor())]))
        .unwrap();

    let fig = clone_figure(current_figure_handle()).unwrap();
    let PlotElement::Surface(surface) = fig.plots().next().unwrap() else {
        panic!("expected surface");
    };
    let grid = surface.color_grid.as_ref().expect("color grid");
    assert_eq!(grid[0][0], glam::Vec4::new(1.0, 0.0, 0.0, 1.0));
    assert_eq!(grid[0][1], glam::Vec4::new(0.0, 1.0, 0.0, 1.0));
    assert_eq!(grid[1][0], glam::Vec4::new(0.0, 0.0, 1.0, 1.0));
    assert_eq!(grid[1][1], glam::Vec4::new(1.0, 1.0, 1.0, 1.0));
}

#[test]
fn image_accepts_two_element_extent_vectors() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    let c = Tensor::new((1..=12).map(|v| v as f64).collect(), vec![3, 4]).expect("indexed image");
    let _ = futures::executor::block_on(image_builtin(vec![
        Value::Tensor(Tensor::new(vec![10.0, 20.0], vec![2]).expect("image x extent")),
        Value::Tensor(Tensor::new(vec![1.0, 5.0], vec![2]).expect("image y extent")),
        Value::Tensor(c),
    ]))
    .expect("image with extent vectors should succeed");
    let fig = clone_figure(current_figure_handle()).unwrap();
    let PlotElement::Surface(surface) = fig.plots().next().unwrap() else {
        panic!("expected surface")
    };
    assert_eq!(
        surface.x_data,
        vec![10.0, 13.333333333333332, 16.666666666666664, 20.0]
    );
    assert_eq!(surface.y_data, vec![1.0, 3.0, 5.0]);
    assert_eq!(
        surface.z_data.as_deref(),
        Some(
            &[
                vec![1.0, 2.0, 3.0],
                vec![4.0, 5.0, 6.0],
                vec![7.0, 8.0, 9.0],
                vec![10.0, 11.0, 12.0],
            ][..]
        )
    );
}

#[test]
fn image_truecolor_preserves_non_square_matlab_pixel_order() {
    let tensor = Tensor::new(
        vec![
            0.1, 0.2, 0.3, 0.4, 0.5, 0.6, // red
            0.7, 0.8, 0.9, 1.0, 0.1, 0.2, // green
            0.3, 0.4, 0.5, 0.6, 0.7, 0.8, // blue
        ],
        vec![2, 3, 3],
    )
    .expect("valid truecolor tensor");
    let surface = build_truecolor_image_surface(tensor, vec![1.0, 2.0, 3.0], vec![1.0, 2.0])
        .expect("truecolor image should build");
    let colors = surface.color_grid.expect("expected truecolor grid");

    assert_eq!(colors.len(), 3);
    assert_eq!(colors[0].len(), 2);
    assert_eq!(colors[0][0], glam::Vec4::new(0.1, 0.7, 0.3, 1.0));
    assert_eq!(colors[0][1], glam::Vec4::new(0.2, 0.8, 0.4, 1.0));
    assert_eq!(colors[1][0], glam::Vec4::new(0.3, 0.9, 0.5, 1.0));
    assert_eq!(colors[2][1], glam::Vec4::new(0.6, 0.2, 0.8, 1.0));
}

#[test]
fn image_non_square_truecolor_preserves_axes_shape_and_integer_cdata() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    let data = IntegerStorage::I8(vec![i8::MIN; 18]);
    let input = Tensor::new_integer(data, vec![2, 3, 3]).unwrap();
    let handle = futures::executor::block_on(image_builtin(vec![Value::Tensor(input)]))
        .expect("non-square integer truecolor image");
    let fig = clone_figure(current_figure_handle()).unwrap();
    let PlotElement::Surface(surface) = fig.plots().next().unwrap() else {
        panic!("expected surface")
    };
    assert_eq!(surface.x_data, vec![1.0, 2.0, 3.0]);
    assert_eq!(surface.y_data, vec![1.0, 2.0]);
    assert_eq!(surface.color_grid.as_ref().unwrap().len(), 3);
    assert_eq!(surface.color_grid.as_ref().unwrap()[0].len(), 2);
    let retained = get_builtin(vec![Value::Num(handle), Value::String("CData".into())])
        .expect("retained CData");
    let retained = Tensor::try_from(&retained).unwrap();
    assert_eq!(retained.numeric_dtype(), NumericDType::I8);
    assert_eq!(retained.shape(), [2, 3, 3]);
    assert_eq!(
        get_builtin(vec![
            Value::Num(handle),
            Value::String("CDataMapping".into())
        ])
        .unwrap(),
        Value::String("direct".into())
    );
}

#[test]
fn image_cdata_set_rejects_instead_of_silently_succeeding() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    let handle = futures::executor::block_on(image_builtin(vec![Value::Tensor(
        Tensor::new_integer(IntegerStorage::U8(vec![1, 2, 3, 4]), vec![2, 2]).unwrap(),
    )]))
    .unwrap();
    let error = set_builtin(vec![
        Value::Num(handle),
        Value::String("CData".into()),
        Value::Tensor(Tensor::new(vec![5.0, 6.0, 7.0, 8.0], vec![2, 2]).unwrap()),
    ])
    .expect_err("unsupported CData mutation must be explicit");
    assert!(error
        .message
        .contains("setting image CData is not implemented"));
}

#[test]
fn image_direct_mapping_uses_colormap_indices_and_mapping_updates_renderer_limits() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    let handle = futures::executor::block_on(image_builtin(vec![Value::Tensor(
        Tensor::new_integer(IntegerStorage::U8(vec![0, 1]), vec![1, 2]).unwrap(),
    )]))
    .unwrap();
    let figure = clone_figure(current_figure_handle()).unwrap();
    let PlotElement::Surface(surface) = figure.plots().next().unwrap() else {
        panic!("expected image surface");
    };
    assert_eq!(surface.color_limits, Some((0.0, 255.0)));
    assert_eq!(
        surface.color_mapping,
        runmat_plot::plots::surface::SurfaceColorMapping::Direct
    );
    assert_eq!(
        surface.scalar_color_range(),
        runmat_plot::plots::surface::ScalarColorRange::NotMapped
    );

    set_builtin(vec![
        Value::Num(handle),
        Value::String("CDataMapping".into()),
        Value::String("scaled".into()),
    ])
    .unwrap();
    let figure = clone_figure(current_figure_handle()).unwrap();
    let PlotElement::Surface(surface) = figure.plots().next().unwrap() else {
        panic!("expected image surface");
    };
    assert_eq!(surface.color_limits, None);
    assert_eq!(
        surface.color_mapping,
        runmat_plot::plots::surface::SurfaceColorMapping::Scaled
    );
    assert_eq!(
        surface.scalar_color_range(),
        runmat_plot::plots::surface::ScalarColorRange::Known(0., 1.)
    );
}

#[test]
fn image_constructor_accepts_cdata_mapping_and_colormap_resize_refreshes_limits() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    let handle = futures::executor::block_on(image_builtin(vec![
        Value::Tensor(Tensor::new_integer(IntegerStorage::U8(vec![0, 1]), vec![1, 2]).unwrap()),
        Value::String("CDataMapping".into()),
        Value::String("direct".into()),
    ]))
    .expect("constructor CDataMapping");
    assert_eq!(
        get_builtin(vec![
            Value::Num(handle),
            Value::String("CDataMapping".into())
        ])
        .unwrap(),
        Value::String("direct".into())
    );

    crate::builtins::plotting::state::set_colormap_with_length(ColorMap::Parula, 2);
    let figure = clone_figure(current_figure_handle()).unwrap();
    let PlotElement::Surface(surface) = figure.plots().next().unwrap() else {
        panic!("expected image surface");
    };
    assert_eq!(surface.color_limits, Some((0.0, 1.0)));
}

#[test]
fn image_descriptor_signatures_cover_core_forms() {
    let labels: Vec<&str> = runmat_builtins::IMAGE_DESCRIPTOR
        .signatures
        .iter()
        .map(|sig| sig.label)
        .collect();
    assert!(labels.contains(&"h = image(C)"));
    assert!(labels.contains(&"h = image(X, Y, C)"));
    assert!(labels.contains(&"h = image(X, Y, C, Name, Value, ...)"));
}

#[test]
fn image_missing_input_uses_stable_identifier() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    let err =
        futures::executor::block_on(image_builtin(vec![])).expect_err("missing args should fail");
    assert_eq!(err.identifier(), IMAGE_ERROR_INVALID_ARGUMENT.identifier);
}
