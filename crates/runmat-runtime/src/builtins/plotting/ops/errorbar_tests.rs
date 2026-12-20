use runmat_builtins::BuiltinIntegerInputAvailability;
use runmat_builtins::{ERRORBAR_DESCRIPTOR, ERRORBAR_INTEGER_CAPABILITIES};
fn errorbar_builtin(args: Vec<Value>) -> crate::BuiltinResult<f64> {
    futures::executor::block_on(super::errorbar_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(args),
    ))
}
use super::*;
use crate::builtins::plotting::get::get_builtin;
use crate::builtins::plotting::set::set_builtin;
use crate::builtins::plotting::state;
use crate::builtins::plotting::tests::{ensure_plot_test_env, lock_plot_registry};
use crate::builtins::plotting::{
    clear_figure, clone_figure, current_figure_handle, reset_hold_state_for_run,
    subplot::subplot_builtin,
};
use runmat_plot::plots::PlotElement;
use runmat_value::IntegerStorage;

fn vec_tensor(data: &[f64]) -> Tensor {
    Tensor::new(data.to_vec(), vec![data.len()]).expect("errorbar test vector")
}

#[test]
fn axes_target_without_error_data_returns_diagnostic_instead_of_panicking() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let axes = state::current_axes_state();
    let handle = state::encode_axes_handle(axes.handle, axes.active_index);
    let error = errorbar_builtin(vec![Value::Num(handle), Value::Num(2.0)])
        .expect_err("missing error data");
    assert_eq!(
        error.identifier(),
        ERRORBAR_ERROR_INVALID_ARGUMENT.identifier
    );
}

#[test]
fn implicit_errorbar_axis_uses_exact_integer_storage_length() {
    let y = Tensor::new_integer(IntegerStorage::U64(vec![7, 8, 9]), vec![1, 3])
        .expect("integer y values");

    let x = infer_errorbar_x_from_y(&Value::Tensor(y)).expect("implicit x");
    let Value::Tensor(x) = x else {
        panic!("expected tensor axis");
    };
    assert_eq!(x.materialize_f64(), vec![1.0, 2.0, 3.0]);
    assert_eq!(x.shape(), &[3]);
}

#[test]
fn errorbar_builds_vertical_plot() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    let _ = errorbar_builtin(vec![
        Value::Tensor(vec_tensor(&[1.0, 2.0])),
        Value::Tensor(vec_tensor(&[0.1, 0.2])),
    ]);
    let fig = clone_figure(current_figure_handle()).unwrap();
    assert!(matches!(
        fig.plots().next().unwrap(),
        PlotElement::ErrorBar(_)
    ));
}

#[test]
fn errorbar_supports_axes_target_and_capsize() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    let ax = subplot_builtin(Value::Num(1.0), Value::Num(2.0), Value::Num(2.0)).unwrap();
    let _ = errorbar_builtin(vec![
        Value::Num(ax),
        Value::Tensor(vec_tensor(&[1.0, 2.0])),
        Value::Tensor(vec_tensor(&[3.0, 4.0])),
        Value::Tensor(vec_tensor(&[0.2, 0.3])),
        Value::String("CapSize".into()),
        Value::Num(10.0),
    ]);
    let fig = clone_figure(current_figure_handle()).unwrap();
    assert_eq!(fig.plot_axes_indices()[0], 1);
}

#[test]
fn errorbar_supports_both_direction_form() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    let _ = errorbar_builtin(vec![
        Value::Tensor(vec_tensor(&[1.0, 2.0])),
        Value::Tensor(vec_tensor(&[3.0, 4.0])),
        Value::Tensor(vec_tensor(&[0.2, 0.3])),
        Value::Tensor(vec_tensor(&[0.2, 0.3])),
        Value::Tensor(vec_tensor(&[0.1, 0.2])),
        Value::Tensor(vec_tensor(&[0.1, 0.2])),
    ]);
    let fig = clone_figure(current_figure_handle()).unwrap();
    let PlotElement::ErrorBar(error) = fig.plots().next().unwrap() else {
        panic!("expected errorbar");
    };
    assert_eq!(
        error.orientation,
        runmat_plot::plots::errorbar::ErrorBarOrientation::Both
    );
    assert_eq!(error.x_neg, vec![0.1, 0.2]);
    assert_eq!(error.y_pos, vec![0.2, 0.3]);
}

#[test]
fn errorbar_accepts_line_spec_before_name_value_pairs() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    errorbar_builtin(vec![
        Value::Tensor(vec_tensor(&[1.0, 2.0])),
        Value::Tensor(vec_tensor(&[3.0, 4.0])),
        Value::Tensor(vec_tensor(&[0.2, 0.3])),
        Value::Tensor(vec_tensor(&[0.4, 0.5])),
        Value::String("o-".into()),
        Value::String("LineWidth".into()),
        Value::Num(1.5),
    ])
    .unwrap();
    let fig = clone_figure(current_figure_handle()).unwrap();
    let PlotElement::ErrorBar(error) = fig.plots().next().unwrap() else {
        panic!("expected errorbar");
    };
    assert_eq!(
        error.orientation,
        runmat_plot::plots::errorbar::ErrorBarOrientation::Vertical
    );
    assert_eq!(error.line_style, runmat_plot::plots::LineStyle::Solid);
    assert_eq!(error.line_width, 1.5);
    let marker = error.marker.as_ref().expect("expected marker");
    assert_eq!(
        marker.kind,
        runmat_plot::plots::scatter::MarkerStyle::Circle
    );
}

#[test]
fn errorbar_accepts_name_value_pairs_after_asymmetric_vertical_data() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    errorbar_builtin(vec![
        Value::Tensor(vec_tensor(&[1.0, 2.0])),
        Value::Tensor(vec_tensor(&[3.0, 4.0])),
        Value::Tensor(vec_tensor(&[0.2, 0.3])),
        Value::Tensor(vec_tensor(&[0.4, 0.5])),
        Value::String("LineWidth".into()),
        Value::Num(1.5),
    ])
    .unwrap();
    let fig = clone_figure(current_figure_handle()).unwrap();
    let PlotElement::ErrorBar(error) = fig.plots().next().unwrap() else {
        panic!("expected errorbar");
    };
    assert_eq!(
        error.orientation,
        runmat_plot::plots::errorbar::ErrorBarOrientation::Vertical
    );
    assert_eq!(error.line_width, 1.5);
}

#[test]
fn errorbar_accepts_y_only_line_spec_before_name_value_pairs() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    errorbar_builtin(vec![
        Value::Tensor(vec_tensor(&[3.0, 4.0])),
        Value::Tensor(vec_tensor(&[0.2, 0.3])),
        Value::String("o-".into()),
        Value::String("LineWidth".into()),
        Value::Num(1.5),
    ])
    .unwrap();
    let fig = clone_figure(current_figure_handle()).unwrap();
    let PlotElement::ErrorBar(error) = fig.plots().next().unwrap() else {
        panic!("expected errorbar");
    };
    assert_eq!(error.x, vec![1.0, 2.0]);
    assert_eq!(error.y, vec![3.0, 4.0]);
    assert_eq!(error.y_neg, vec![0.2, 0.3]);
    assert_eq!(error.y_pos, vec![0.2, 0.3]);
    assert_eq!(error.line_width, 1.5);
    let marker = error.marker.as_ref().expect("expected marker");
    assert_eq!(
        marker.kind,
        runmat_plot::plots::scatter::MarkerStyle::Circle
    );
}

#[test]
fn errorbar_preserves_explicit_x_y_err_with_trailing_line_spec() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    errorbar_builtin(vec![
        Value::Tensor(vec_tensor(&[1.0, 2.0])),
        Value::Tensor(vec_tensor(&[3.0, 4.0])),
        Value::Tensor(vec_tensor(&[0.2, 0.3])),
        Value::String("o-".into()),
        Value::String("LineWidth".into()),
        Value::Num(1.5),
    ])
    .unwrap();
    let fig = clone_figure(current_figure_handle()).unwrap();
    let PlotElement::ErrorBar(error) = fig.plots().next().unwrap() else {
        panic!("expected errorbar");
    };
    assert_eq!(
        error.orientation,
        runmat_plot::plots::errorbar::ErrorBarOrientation::Vertical
    );
    assert_eq!(error.x, vec![1.0, 2.0]);
    assert_eq!(error.y, vec![3.0, 4.0]);
    assert_eq!(error.y_neg, vec![0.2, 0.3]);
    assert_eq!(error.y_pos, vec![0.2, 0.3]);
    assert_eq!(error.line_width, 1.5);
    let marker = error.marker.as_ref().expect("expected marker");
    assert_eq!(
        marker.kind,
        runmat_plot::plots::scatter::MarkerStyle::Circle
    );
}

#[test]
fn errorbar_preserves_both_direction_form_with_trailing_style() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    errorbar_builtin(vec![
        Value::Tensor(vec_tensor(&[1.0, 2.0])),
        Value::Tensor(vec_tensor(&[3.0, 4.0])),
        Value::Tensor(vec_tensor(&[0.2, 0.3])),
        Value::Tensor(vec_tensor(&[0.4, 0.5])),
        Value::Tensor(vec_tensor(&[0.1, 0.2])),
        Value::Tensor(vec_tensor(&[0.2, 0.3])),
        Value::String("o-".into()),
        Value::String("LineWidth".into()),
        Value::Num(1.5),
    ])
    .unwrap();
    let fig = clone_figure(current_figure_handle()).unwrap();
    let PlotElement::ErrorBar(error) = fig.plots().next().unwrap() else {
        panic!("expected errorbar");
    };
    assert_eq!(
        error.orientation,
        runmat_plot::plots::errorbar::ErrorBarOrientation::Both
    );
    assert_eq!(error.x_neg, vec![0.1, 0.2]);
    assert_eq!(error.x_pos, vec![0.2, 0.3]);
    assert_eq!(error.line_width, 1.5);
    let marker = error.marker.as_ref().expect("expected marker");
    assert_eq!(
        marker.kind,
        runmat_plot::plots::scatter::MarkerStyle::Circle
    );
}

#[test]
fn errorbar_handle_exposes_runtime_properties() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    let handle = errorbar_builtin(vec![
        Value::Tensor(vec_tensor(&[1.0, 2.0])),
        Value::Tensor(vec_tensor(&[0.1, 0.2])),
    ])
    .unwrap();
    let props = get_builtin(vec![Value::Num(handle)]).unwrap();
    let Value::Struct(st) = props else {
        panic!("expected struct");
    };
    assert_eq!(
        st.fields.get("Type"),
        Some(&Value::String("errorbar".into()))
    );
    assert!(st.fields.contains_key("CapSize"));
}

#[test]
fn errorbar_handle_set_updates_properties() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    let handle = errorbar_builtin(vec![
        Value::Tensor(vec_tensor(&[1.0, 2.0])),
        Value::Tensor(vec_tensor(&[0.1, 0.2])),
    ])
    .unwrap();
    set_builtin(vec![
        Value::Num(handle),
        Value::String("CapSize".into()),
        Value::Num(12.0),
    ])
    .unwrap();
    let cap = get_builtin(vec![Value::Num(handle), Value::String("CapSize".into())]).unwrap();
    assert_eq!(cap, Value::Num(12.0));
}

#[test]
fn errorbar_accepts_scalar_point() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    let _ = errorbar_builtin(vec![Value::Num(1.0), Value::Num(2.0), Value::Num(0.3)]).unwrap();
    let fig = clone_figure(current_figure_handle()).unwrap();
    let PlotElement::ErrorBar(plot) = fig.plots().next().unwrap() else {
        panic!("expected errorbar")
    };
    assert_eq!(plot.x, vec![1.0]);
    assert_eq!(plot.y, vec![2.0]);
}

#[test]
fn errorbar_descriptor_includes_core_signatures() {
    let labels: Vec<&str> = ERRORBAR_DESCRIPTOR
        .signatures
        .iter()
        .map(|sig| sig.label)
        .collect();
    assert!(labels.contains(&"h = errorbar(Y, E)"));
    assert!(labels.contains(&"h = errorbar(X, Y, E)"));
    assert!(labels.contains(&"h = errorbar(X, Y, YNeg, YPos, XNeg, XPos)"));
}

#[test]
fn errorbar_missing_data_uses_stable_identifier() {
    let err = errorbar_builtin(vec![Value::Num(1.0)])
        .expect_err("expected errorbar argument validation error");
    assert_eq!(err.identifier(), ERRORBAR_ERROR_INVALID_ARGUMENT.identifier);
}

#[test]
fn errorbar_supports_documented_orientation_tokens() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    errorbar_builtin(vec![
        Value::Tensor(vec_tensor(&[1.0, 2.0])),
        Value::Tensor(vec_tensor(&[3.0, 4.0])),
        Value::Tensor(vec_tensor(&[0.2, 0.3])),
        Value::String("horizontal".into()),
    ])
    .unwrap();
    let fig = clone_figure(current_figure_handle()).unwrap();
    let PlotElement::ErrorBar(error) = fig.plots().next().unwrap() else {
        panic!("expected errorbar");
    };
    assert_eq!(
        error.orientation,
        runmat_plot::plots::errorbar::ErrorBarOrientation::Horizontal
    );
    assert_eq!(error.x_neg, vec![0.2, 0.3]);
    assert_eq!(error.y_neg, vec![0.0, 0.0]);
}

#[test]
fn errorbar_matrix_inputs_create_one_series_per_column() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    let y = Tensor::new(vec![1.0, 2.0, 10.0, 20.0, 100.0, 200.0], vec![2, 3]).unwrap();
    let err = Tensor::new(vec![0.1; 6], vec![2, 3]).unwrap();
    errorbar_builtin(vec![Value::Tensor(y), Value::Tensor(err)]).unwrap();
    let fig = clone_figure(current_figure_handle()).unwrap();
    let plots: Vec<_> = fig.plots().collect();
    assert_eq!(plots.len(), 3);
    let PlotElement::ErrorBar(first) = plots[0] else {
        panic!("expected errorbar");
    };
    assert_eq!(first.x, vec![1.0, 2.0]);
    assert_eq!(first.y, vec![1.0, 2.0]);
}

#[test]
fn errorbar_accepts_logical_arrays_and_defaults_to_no_marker() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    let y = runmat_value::LogicalArray::new(vec![0, 1], vec![1, 2]).unwrap();
    let err = runmat_value::LogicalArray::new(vec![1, 1], vec![1, 2]).unwrap();
    errorbar_builtin(vec![Value::LogicalArray(y), Value::LogicalArray(err)]).unwrap();
    let fig = clone_figure(current_figure_handle()).unwrap();
    let PlotElement::ErrorBar(error) = fig.plots().next().unwrap() else {
        panic!("expected errorbar");
    };
    assert_eq!(error.y, vec![0.0, 1.0]);
    assert!(error.marker.is_none());
}

fn assert_invalid_errorbar_calls_preserve_state(assert_unchanged: impl Fn()) {
    let error = errorbar_builtin(vec![Value::Complex(1.0, 1.0), Value::Num(0.2)])
        .expect_err("complex data");
    assert_eq!(
        error.identifier(),
        ERRORBAR_ERROR_INVALID_ARGUMENT.identifier
    );
    assert_unchanged();

    let _outputs = crate::output_count::push_output_count(Some(2)).expect("output-count scope");
    let error =
        errorbar_builtin(vec![Value::Num(1.0), Value::Num(0.2)]).expect_err("excess outputs");
    assert_eq!(
        error.identifier(),
        runmat_builtins::COORDINATE_ERROR_TOO_MANY_OUTPUTS.identifier
    );
    assert_unchanged();
}

#[test]
fn errorbar_rejects_complex_and_excess_outputs_without_creating_a_figure() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    state::reset_plot_state();
    assert!(state::figure_handles().is_empty());
    assert!(state::current_figure_handle_if_exists().is_none());
    assert_invalid_errorbar_calls_preserve_state(|| {
        assert!(state::figure_handles().is_empty());
        assert!(state::current_figure_handle_if_exists().is_none());
    });
}

#[test]
fn errorbar_rejects_complex_and_excess_outputs_without_mutating_an_existing_figure() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    state::reset_plot_state();
    errorbar_builtin(vec![Value::Num(1.0), Value::Num(0.2)])
        .expect("a valid errorbar creates the sentinel plot");
    let handle = current_figure_handle();
    let handles = state::figure_handles();
    let revision = state::current_figure_revision(handle);
    assert_eq!(clone_figure(handle).unwrap().plots().count(), 1);
    assert!(revision.is_some());
    assert_invalid_errorbar_calls_preserve_state(|| {
        assert_eq!(state::figure_handles(), handles);
        assert_eq!(state::current_figure_handle_if_exists(), Some(handle));
        assert_eq!(state::current_figure_revision(handle), revision);
        assert_eq!(clone_figure(handle).unwrap().plots().count(), 1);
    });
}

#[test]
fn errorbar_integer_capabilities_cover_every_documented_role() {
    assert_eq!(ERRORBAR_INTEGER_CAPABILITIES.len(), 4);
    for capability in ERRORBAR_INTEGER_CAPABILITIES {
        for input in capability.inputs {
            assert_eq!(
                input.classes,
                crate::builtins::common::integer_capability::ALL_INTEGER_CLASSES
            );
            assert_eq!(
                input.availability,
                BuiltinIntegerInputAvailability::Documented
            );
        }
    }
}

#[test]
fn errorbar_host_boundary_accepts_all_integer_classes() {
    let storages = vec![
        IntegerStorage::I8(vec![1, 2]),
        IntegerStorage::I16(vec![1, 2]),
        IntegerStorage::I32(vec![1, 2]),
        IntegerStorage::I64(vec![1, 2]),
        IntegerStorage::U8(vec![1, 2]),
        IntegerStorage::U16(vec![1, 2]),
        IntegerStorage::U32(vec![1, 2]),
        IntegerStorage::U64(vec![1, 2]),
    ];
    let parsed = parse_errorbar_style_args(&[]).unwrap();
    for storage in storages {
        let y = Tensor::new_integer(storage, vec![1, 2]).unwrap();
        let plots = build_errorbar_host_plots(
            vec_tensor(&[1.0, 2.0]),
            y,
            None,
            None,
            vec_tensor(&[1.0, 1.0]),
            vec_tensor(&[1.0, 1.0]),
            &parsed,
            "Data",
        )
        .unwrap();
        assert_eq!(plots[0].y, vec![1.0, 2.0]);
    }
}

#[test]
fn errorbar_resident_integer_never_enters_floating_gpu_geometry() {
    let owner = runmat_accelerate_api::test_support::TestAllocationOwner::new();
    let make = |element| {
        NumericInput::Gpu(
            owner
                .allocate_zeroed(
                    vec![1, 2],
                    element,
                    runmat_accelerate_api::GpuTensorStorage::Real,
                )
                .unwrap()
                .handle,
        )
    };
    let x = make(runmat_accelerate_api::NumericElementType::F64);
    let y = make(runmat_accelerate_api::NumericElementType::U64);
    let yn = make(runmat_accelerate_api::NumericElementType::F64);
    let yp = make(runmat_accelerate_api::NumericElementType::F64);
    assert!(!errorbar_gpu_inputs_eligible(&x, &y, None, None, &yn, &yp));
}
