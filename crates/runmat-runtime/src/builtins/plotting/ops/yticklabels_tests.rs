use super::*;
use crate::builtins::plotting::axis_tick_labels::{label_cell_texts, tensor};
use crate::builtins::plotting::get::get_builtin;
use crate::builtins::plotting::set::set_builtin;
use crate::builtins::plotting::tests::{ensure_plot_test_env, lock_plot_registry};
use crate::builtins::plotting::{clear_figure, reset_hold_state_for_run};
use runmat_value::{CellArray, CharArray};

fn setup_plot_tests() -> crate::builtins::plotting::state::PlotTestLockGuard {
    let guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    guard
}

#[test]
fn yticklabels_supports_set_get_properties_and_manual_freeze() {
    let _guard = setup_plot_tests();
    let ax = crate::builtins::plotting::gca::gca_builtin(Vec::new()).unwrap();
    crate::builtins::plotting::yticks::yticks_builtin(vec![tensor(vec![0.0, 50.0, 100.0])])
        .unwrap();

    let labels = Value::Cell(
        CellArray::new(
            vec![
                Value::CharArray(CharArray::new_row("low")),
                Value::CharArray(CharArray::new_row("mid")),
                Value::CharArray(CharArray::new_row("high")),
            ],
            1,
            3,
        )
        .unwrap(),
    );
    yticklabels_builtin(vec![labels]).unwrap();
    assert_eq!(
        label_cell_texts(&yticklabels_builtin(Vec::new()).unwrap()),
        vec!["low", "mid", "high"]
    );
    assert_eq!(
        yticklabels_builtin(vec![Value::String("mode".into())]).unwrap(),
        Value::String("manual".into())
    );
    let prop = get_builtin(vec![ax.clone(), Value::String("YTickLabel".into())]).unwrap();
    assert_eq!(label_cell_texts(&prop), vec!["low", "mid", "high"]);
    let tick_mode = get_builtin(vec![ax, Value::String("YTickMode".into())]).unwrap();
    assert_eq!(tick_mode, Value::String("manual".into()));
}

#[test]
fn yticklabels_property_set_and_auto_mode_round_trip() {
    let _guard = setup_plot_tests();
    let ax = crate::builtins::plotting::gca::gca_builtin(Vec::new()).unwrap();
    crate::builtins::plotting::yticks::yticks_builtin(vec![tensor(vec![1.0, 4.0])]).unwrap();

    set_builtin(vec![
        ax.clone(),
        Value::String("YTickLabel".into()),
        Value::Cell(
            CellArray::new(
                vec![
                    Value::CharArray(CharArray::new_row("one")),
                    Value::CharArray(CharArray::new_row("four")),
                ],
                1,
                2,
            )
            .unwrap(),
        ),
    ])
    .unwrap();
    assert_eq!(
        label_cell_texts(&yticklabels_builtin(Vec::new()).unwrap()),
        vec!["one", "four"]
    );

    set_builtin(vec![
        ax.clone(),
        Value::String("YTickLabelMode".into()),
        Value::String("auto".into()),
    ])
    .unwrap();
    assert_eq!(
        yticklabels_builtin(vec![Value::String("mode".into())]).unwrap(),
        Value::String("auto".into())
    );
    assert_eq!(
        label_cell_texts(&yticklabels_builtin(Vec::new()).unwrap()),
        vec!["1", "4"]
    );
}
