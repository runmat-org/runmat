fn zoom_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    arguments: Vec<Value>,
) -> BuiltinResult<Value> {
    let arguments = crate::call::BuiltinArguments::from_borrowed(&arguments, runtime.as_ref())?;
    super::zoom_builtin(runtime, arguments)
}

use super::*;
use crate::builtins::plotting::get::get_builtin;
use crate::builtins::plotting::set::set_builtin;
use crate::builtins::plotting::tests::{ensure_plot_test_env, lock_plot_registry};
use crate::builtins::plotting::{
    clear_figure, clone_figure, current_figure_handle, reset_hold_state_for_run,
};
use runmat_value::IntValue;

fn setup_plot_tests() -> crate::builtins::plotting::state::PlotTestLockGuard {
    let guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    guard
}

#[test]
fn zoom_option_toggles_mode_and_returns_live_object_state() {
    let _guard = setup_plot_tests();
    zoom_builtin(None, vec![Value::String("on".into())]).unwrap();

    let z = zoom_builtin(None, Vec::new()).unwrap();
    assert_eq!(
        get_builtin(vec![z.clone(), Value::String("Enable".into())]).unwrap(),
        Value::String("on".into())
    );

    set_builtin(vec![
        z.clone(),
        Value::String("Motion".into()),
        Value::String("horizontal".into()),
        Value::String("Direction".into()),
        Value::String("out".into()),
        Value::String("RightClickAction".into()),
        Value::String("InverseZoom".into()),
        Value::String("ActionPreCallback".into()),
        Value::String("pre".into()),
    ])
    .unwrap();

    assert_eq!(
        get_builtin(vec![z.clone(), Value::String("Motion".into())]).unwrap(),
        Value::String("horizontal".into())
    );
    assert_eq!(
        get_builtin(vec![z, Value::String("RightClickAction".into())]).unwrap(),
        Value::String("InverseZoom".into())
    );
    let z = zoom_builtin(None, Vec::new()).unwrap();
    set_builtin(vec![
        z.clone(),
        Value::String("ActionPreCallback".into()),
        Value::String("pre".into()),
    ])
    .unwrap();
    assert_eq!(
        get_builtin(vec![z, Value::String("ActionPreCallback".into())]).unwrap(),
        Value::String("pre".into())
    );

    let z = zoom_builtin(None, Vec::new()).unwrap();
    set_builtin(vec![
        z.clone(),
        Value::String("Motion".into()),
        Value::String("horizontal".into()),
        Value::String("Enable".into()),
        Value::String("on".into()),
        Value::String("ContextMenu".into()),
        Value::Num(123.0),
    ])
    .unwrap();
    assert_eq!(
        get_builtin(vec![z.clone(), Value::String("Motion".into())]).unwrap(),
        Value::String("horizontal".into())
    );
    assert_eq!(
        get_builtin(vec![z, Value::String("ContextMenu".into())]).unwrap(),
        Value::Num(123.0)
    );
}

#[test]
fn zoom_factor_updates_current_axes_limits_directly() {
    let _guard = setup_plot_tests();
    crate::builtins::plotting::state::set_axis_limits(Some((0.0, 10.0)), Some((0.0, 20.0)));

    let _outputs = crate::output_count::push_output_count(Some(0)).expect("output-count scope");
    zoom_builtin(None, vec![Value::Num(2.0)]).unwrap();

    let fig = clone_figure(current_figure_handle()).unwrap();
    let meta = fig.axes_metadata(0).unwrap();
    assert_eq!(meta.x_limits, Some((2.5, 7.5)));
    assert_eq!(meta.y_limits, Some((5.0, 15.0)));
}

#[test]
fn zoom_reset_and_out_restore_recorded_baseline() {
    let _guard = setup_plot_tests();
    crate::builtins::plotting::state::set_axis_limits(Some((0.0, 10.0)), Some((0.0, 20.0)));
    zoom_builtin(None, vec![Value::String("reset".into())]).unwrap();

    crate::builtins::plotting::state::set_axis_limits(Some((1.0, 2.0)), Some((3.0, 4.0)));
    zoom_builtin(None, vec![Value::String("out".into())]).unwrap();

    let fig = clone_figure(current_figure_handle()).unwrap();
    let meta = fig.axes_metadata(0).unwrap();
    assert_eq!(meta.x_limits, Some((0.0, 10.0)));
    assert_eq!(meta.y_limits, Some((0.0, 20.0)));
}

#[test]
fn zoom_explicit_axes_does_not_change_current_axes() {
    let _guard = setup_plot_tests();
    let ax1 = crate::builtins::plotting::subplot::subplot_builtin(
        Value::Num(1.0),
        Value::Num(2.0),
        Value::Num(1.0),
    )
    .unwrap();
    let ax2 = crate::builtins::plotting::subplot::subplot_builtin(
        Value::Num(1.0),
        Value::Num(2.0),
        Value::Num(2.0),
    )
    .unwrap();
    let (figure, axes_index) =
        crate::builtins::plotting::state::decode_axes_handle(ax1).expect("axes handle");
    crate::builtins::plotting::state::set_axis_manual_limits_for_axes(
        figure,
        axes_index,
        Some((0.0, 10.0)),
        Some((0.0, 20.0)),
    )
    .unwrap();
    crate::builtins::plotting::state::select_axes_for_figure(figure, 1).unwrap();

    let _outputs = crate::output_count::push_output_count(Some(0)).expect("output-count scope");
    zoom_builtin(None, vec![Value::Num(ax1), Value::Num(2.0)]).unwrap();

    assert_eq!(
        crate::builtins::plotting::gca::gca_builtin(Vec::new()).unwrap(),
        Value::Num(ax2)
    );
    let fig = clone_figure(figure).unwrap();
    let first = fig.axes_metadata(0).unwrap();
    let second = fig.axes_metadata(1).unwrap();
    assert_eq!(first.x_limits, Some((2.5, 7.5)));
    assert_eq!(first.y_limits, Some((5.0, 15.0)));
    assert_eq!(second.x_limits, None);
    assert_eq!(second.y_limits, None);
}

#[test]
fn zoom_descriptor_covers_object_and_statement_forms() {
    let labels: Vec<&str> = ZOOM_DESCRIPTOR
        .signatures
        .iter()
        .map(|sig| sig.label)
        .collect();
    assert!(labels.contains(&"z = zoom()"));
    assert!(labels.contains(&"zoom()"));
    assert!(labels.contains(&"status = zoom(factor)"));
    assert!(labels.contains(&"status = zoom(target, option)"));
}

#[test]
fn typed_integer_single_argument_is_a_zoom_factor() {
    let _guard = setup_plot_tests();
    crate::builtins::plotting::state::set_axis_limits(Some((0.0, 10.0)), Some((0.0, 20.0)));
    let _outputs = crate::output_count::push_output_count(Some(0)).expect("output-count scope");
    zoom_builtin(None, vec![Value::Int(IntValue::U8(2))]).expect("integer factor");
    let fig = clone_figure(current_figure_handle()).unwrap();
    let meta = fig.axes_metadata(0).unwrap();
    assert_eq!(meta.x_limits, Some((2.5, 7.5)));
    assert_eq!(meta.y_limits, Some((5.0, 15.0)));
}
