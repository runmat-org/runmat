use super::*;
use crate::builtins::plotting::get::get_builtin;
use crate::builtins::plotting::set::set_builtin;
use crate::builtins::plotting::tests::{ensure_plot_test_env, lock_plot_registry};
use crate::builtins::plotting::{clear_figure, reset_hold_state_for_run};

fn tensor(data: Vec<f64>) -> Value {
    let len = data.len();
    Value::Tensor(runmat_value::Tensor::new(data, vec![1, len]).expect("y tick row"))
}

#[test]
fn yticks_supports_properties_and_manual_freeze() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    let ax = crate::builtins::plotting::gca::gca_builtin(Vec::new()).unwrap();

    let _ = set_builtin(vec![
        ax.clone(),
        Value::String("YTick".into()),
        tensor(vec![1.0, 3.0, 9.0]),
    ])
    .unwrap();
    let queried = yticks_builtin(Vec::new()).unwrap();
    assert_eq!(
        runmat_value::Tensor::try_from(&queried)
            .unwrap()
            .materialize_f64(),
        vec![1.0, 3.0, 9.0]
    );
    let mode = get_builtin(vec![ax.clone(), Value::String("YTickMode".into())]).unwrap();
    assert_eq!(mode, Value::String("manual".into()));

    let _ = set_builtin(vec![
        ax,
        Value::String("YTickMode".into()),
        Value::String("auto".into()),
    ])
    .unwrap();
    assert_eq!(
        yticks_builtin(vec![Value::String("mode".into())]).unwrap(),
        Value::String("auto".into())
    );
    let _ = yticks_builtin(vec![Value::String("manual".into())]).unwrap();
    assert_eq!(
        yticks_builtin(vec![Value::String("mode".into())]).unwrap(),
        Value::String("manual".into())
    );
}
