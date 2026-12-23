use super::*;
use crate::builtins::plotting::axis_tick_labels::{label_cell_texts, tensor};
use crate::builtins::plotting::get::get_builtin;
use crate::builtins::plotting::tests::{ensure_plot_test_env, lock_plot_registry};
use crate::builtins::plotting::{clear_figure, reset_hold_state_for_run};

#[test]
fn ytickformat_sets_queries_and_formats_auto_labels() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);

    crate::builtins::plotting::yticks::yticks_builtin(vec![tensor(vec![0.0, 0.5, 1.0])]).unwrap();
    assert_eq!(
        ytickformat_builtin(vec![Value::String("percentage".into())]).unwrap(),
        Value::String("%g%%".into())
    );

    let labels = crate::builtins::plotting::yticklabels::yticklabels_builtin(Vec::new()).unwrap();
    assert_eq!(label_cell_texts(&labels), vec!["0%", "0.5%", "1%"]);

    let ax = crate::builtins::plotting::gca::gca_builtin(Vec::new()).unwrap();
    let y_axis = get_builtin(vec![ax, Value::String("YAxis".into())]).unwrap();
    let prop = get_builtin(vec![y_axis, Value::String("TickLabelFormat".into())]).unwrap();
    assert_eq!(prop, Value::String("%g%%".into()));
}
