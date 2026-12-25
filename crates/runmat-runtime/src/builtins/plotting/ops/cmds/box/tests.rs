use super::super::test_support::setup;
use super::*;
use runmat_value::Value;

#[test]
fn extra_arguments_do_not_create_figure() {
    let _guard = setup();
    crate::builtins::plotting::state::reset_plot_state();
    assert!(
        box_builtin(crate::builtins::common::test_support::builtin_arguments(
            vec![Value::String("on".into()), Value::String("extra".into())]
        ))
        .is_err()
    );
    assert!(crate::builtins::plotting::state::current_figure_handle_if_exists().is_none());
}

#[test]
fn leading_axes_handle_targets_that_axes() {
    let _guard = setup();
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
    let get = crate::builtins::plotting::get::get_builtin;
    let box_of = |ax: f64| get(vec![Value::Num(ax), Value::String("Box".into())]).unwrap();
    let ax2_before = box_of(ax2);
    for (mode, expected) in [("off", false), ("on", true)] {
        let enabled = box_builtin(crate::builtins::common::test_support::builtin_arguments(
            vec![Value::Num(ax1), Value::String(mode.into())],
        ))
        .unwrap();
        assert_eq!(enabled, expected);
        assert_eq!(box_of(ax1), Value::String(mode.into()));
        // RunMat axes start with Box on, so the untouched axes keep their
        // own state rather than a fixed default.
        assert_eq!(box_of(ax2), ax2_before);
    }
}
