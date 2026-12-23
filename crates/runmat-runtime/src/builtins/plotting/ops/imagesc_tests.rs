use super::*;
async fn imagesc_builtin(args: Vec<Value>) -> crate::BuiltinResult<f64> {
    super::imagesc_builtin(
        crate::context::legacy::active(),
        crate::builtins::common::test_support::builtin_arguments(args),
    )
    .await
}

use crate::builtins::plotting::get::get_builtin;
use crate::builtins::plotting::tests::{ensure_plot_test_env, lock_plot_registry};
use crate::builtins::plotting::{
    clear_figure, clone_figure, current_figure_handle, reset_hold_state_for_run,
};
use runmat_plot::plots::PlotElement;
use runmat_value::Tensor;

fn grid_tensor(data: Vec<f64>, rows: usize, cols: usize) -> Tensor {
    Tensor::new(data, vec![rows, cols]).expect("imagesc test grid")
}

#[test]
fn imagesc_four_channel_cdata_is_strictly_extension_gated() {
    let _strict = crate::compatibility::push_runmat_extensions_enabled(false);
    let rgba = Value::Tensor(Tensor::new(vec![0.0; 4], vec![1, 1, 4]).expect("RGBA"));
    let error = futures::executor::block_on(imagesc_builtin(vec![rgba]))
        .expect_err("four-channel imagesc should be gated");
    assert_eq!(
        error.identifier(),
        Some("RunMat:compatibility:ImagescFourChannelCDataExtension")
    );
}

#[test]
fn imagesc_z_only_shorthand_builds_flattened_surface() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);

    let _ = futures::executor::block_on(imagesc_builtin(vec![Value::Tensor(grid_tensor(
        vec![1.0, 2.0, 3.0, 4.0],
        2,
        2,
    ))]));
    let fig = clone_figure(current_figure_handle()).unwrap();
    let plot = fig.plots().next().unwrap();
    let PlotElement::Surface(surface) = plot else {
        panic!("expected surface");
    };
    assert!(surface.flatten_z);
    assert!(surface.image_mode);
    assert_eq!(surface.x_data, vec![1.0, 2.0]);
    assert_eq!(surface.y_data, vec![1.0, 2.0]);
}

#[test]
fn imagesc_cdata_property_form_is_not_misparsed_as_explicit_axes() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    let result = futures::executor::block_on(imagesc_builtin(vec![
        Value::Tensor(grid_tensor(vec![1.0, 2.0, 3.0, 4.0], 2, 2)),
        Value::String("Alpha".into()),
        Value::Num(0.5),
    ]));
    assert!(
        result.is_ok(),
        "CData property form should parse: {result:?}"
    );
}

#[test]
fn imagesc_constructor_accepts_direct_cdata_mapping() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    let handle = futures::executor::block_on(imagesc_builtin(vec![
        Value::Tensor(grid_tensor(vec![1.0, 2.0, 3.0, 4.0], 2, 2)),
        Value::String("CDataMapping".into()),
        Value::String("direct".into()),
    ]))
    .expect("imagesc constructor CDataMapping");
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
fn imagesc_direct_mapping_ignores_existing_clim_for_integer_and_float_cdata() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    crate::builtins::plotting::state::set_color_limits_runtime(Some((20.0, 30.0)));

    futures::executor::block_on(imagesc_builtin(vec![
        Value::Tensor(
            Tensor::new_integer(runmat_value::IntegerStorage::U8(vec![0, 1]), vec![1, 2]).unwrap(),
        ),
        Value::String("CDataMapping".into()),
        Value::String("direct".into()),
    ]))
    .expect("integer direct imagesc");
    let figure = clone_figure(current_figure_handle()).unwrap();
    let PlotElement::Surface(integer_surface) = figure.plots().next().unwrap() else {
        panic!("expected integer image surface");
    };
    assert_eq!(integer_surface.color_limits, Some((0.0, 255.0)));

    let _ = clear_figure(None);
    crate::builtins::plotting::state::set_color_limits_runtime(Some((20.0, 30.0)));
    futures::executor::block_on(imagesc_builtin(vec![
        Value::Tensor(grid_tensor(vec![1.0, 2.0], 1, 2)),
        Value::String("CDataMapping".into()),
        Value::String("direct".into()),
    ]))
    .expect("floating direct imagesc");
    let figure = clone_figure(current_figure_handle()).unwrap();
    let PlotElement::Surface(float_surface) = figure.plots().next().unwrap() else {
        panic!("expected floating image surface");
    };
    assert_eq!(float_surface.color_limits, Some((1.0, 256.0)));
}

#[test]
fn imagesc_two_argument_color_limits_update_axes_and_surface() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    futures::executor::block_on(imagesc_builtin(vec![
        Value::Tensor(grid_tensor(vec![1.0, 2.0, 3.0, 4.0], 2, 2)),
        Value::Tensor(Tensor::new(vec![0.0, 5.0], vec![1, 2]).unwrap()),
    ]))
    .expect("imagesc(C,clims)");
    let figure = clone_figure(current_figure_handle()).unwrap();
    assert_eq!(
        figure.axes_metadata(0).unwrap().color_limits,
        Some((0.0, 5.0))
    );
    let PlotElement::Surface(surface) = figure.plots().next().unwrap() else {
        panic!("expected surface")
    };
    assert_eq!(surface.color_limits, Some((0.0, 5.0)));
}

#[test]
fn imagesc_integer_truecolor_uses_truecolor_grid_and_retains_cdata() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    let source = Tensor::new_integer(
        runmat_value::IntegerStorage::U8(vec![255, 0, 0, 255, 0, 0]),
        vec![1, 2, 3],
    )
    .unwrap();
    let handle = futures::executor::block_on(imagesc_builtin(vec![Value::Tensor(source.clone())]))
        .expect("integer truecolor imagesc");
    let resolved =
        crate::builtins::plotting::properties::resolve_plot_handle(&Value::Num(handle), "get")
            .unwrap();
    let retained =
        crate::builtins::plotting::properties::get_properties(resolved, Some("CData"), "get")
            .unwrap();
    assert_eq!(Tensor::try_from(&retained).unwrap(), source);
    let figure = clone_figure(current_figure_handle()).unwrap();
    let PlotElement::Surface(surface) = figure.plots().next().unwrap() else {
        panic!("expected surface")
    };
    assert!(surface.color_grid.is_some());
}

#[test]
fn imagesc_applies_explicit_axes_and_color_limits() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    crate::builtins::plotting::state::set_color_limits_runtime(Some((0.0, 10.0)));

    let _ = futures::executor::block_on(imagesc_builtin(vec![
        Value::Tensor(Tensor::new(vec![10.0, 20.0], vec![2]).expect("imagesc x extent")),
        Value::Tensor(Tensor::new(vec![1.0, 2.0], vec![2]).expect("imagesc y extent")),
        Value::Tensor(grid_tensor(vec![1.0, 2.0, 3.0, 4.0], 2, 2)),
    ]));
    let fig = clone_figure(current_figure_handle()).unwrap();
    let PlotElement::Surface(surface) = fig.plots().next().unwrap() else {
        panic!("expected surface");
    };
    assert_eq!(surface.x_data, vec![10.0, 20.0]);
    assert_eq!(surface.y_data, vec![1.0, 2.0]);
    assert_eq!(surface.color_limits, Some((0.0, 10.0)));
}

#[test]
fn imagesc_accepts_two_element_extent_vectors() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    let _ = futures::executor::block_on(imagesc_builtin(vec![
        Value::Tensor(Tensor::new(vec![10.0, 20.0], vec![2]).expect("imagesc x extent")),
        Value::Tensor(Tensor::new(vec![1.0, 5.0], vec![2]).expect("imagesc y extent")),
        Value::Tensor(grid_tensor((1..=12).map(|v| v as f64).collect(), 3, 4)),
    ]))
    .expect("imagesc with extent vectors should succeed");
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
fn imagesc_descriptor_signatures_cover_core_forms() {
    let labels: Vec<&str> = runmat_builtins::IMAGESC_DESCRIPTOR
        .signatures
        .iter()
        .map(|sig| sig.label)
        .collect();
    assert!(labels.contains(&"h = imagesc(C)"));
    assert!(labels.contains(&"h = imagesc(X, Y, C)"));
    assert!(labels.contains(&"h = imagesc(X, Y, C, Name, Value, ...)"));
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn color_limit_parser_retains_two_element_low_rank_admission() {
    let scalar = Value::Tensor(Tensor::new(vec![1.0], Vec::new()).unwrap());
    assert_eq!(parse_imagesc_color_limits(&scalar).unwrap(), None);

    let vector = Value::Tensor(Tensor::new(vec![1.0, 2.0], vec![2]).unwrap());
    assert_eq!(
        parse_imagesc_color_limits(&vector).unwrap(),
        Some((1.0, 2.0))
    );
}

#[test]
fn imagesc_missing_input_uses_stable_identifier() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    let err =
        futures::executor::block_on(imagesc_builtin(vec![])).expect_err("missing args should fail");
    assert_eq!(err.identifier(), IMAGESC_ERROR_INVALID_ARGUMENT.identifier);
}
