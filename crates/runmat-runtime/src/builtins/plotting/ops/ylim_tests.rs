use super::*;
use crate::builtins::plotting::tests::{ensure_plot_test_env, lock_plot_registry};
use crate::builtins::plotting::{clear_figure, reset_hold_state_for_run};

#[test]
fn ylim_descriptor_signatures_cover_core_forms() {
    let labels: Vec<&str> = YLIM_DESCRIPTOR
        .signatures
        .iter()
        .map(|sig| sig.label)
        .collect();
    assert!(labels.contains(&"limits = ylim()"));
    assert!(labels.contains(&"ylim([ymin ymax])"));
    assert!(labels.contains(&"mode = ylim('mode')"));
}

#[test]
fn ylim_supports_auto_reset() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);

    let _ = ylim_builtin(vec![Value::Tensor(
        runmat_value::Tensor::new(vec![1.0, 5.0], vec![1, 2]).expect("y limits"),
    )])
    .unwrap();
    let manual = ylim_builtin(Vec::new()).expect("manual limits on empty axes");
    assert_eq!(
        runmat_value::Tensor::try_from(&manual)
            .expect("manual limits tensor")
            .materialize_f64(),
        vec![1.0, 5.0]
    );
    let _ = ylim_builtin(vec![Value::String("auto".into())]).unwrap();
    let queried = ylim_builtin(Vec::new()).unwrap();
    let tensor = runmat_value::Tensor::try_from(&queried).unwrap();
    assert_eq!(tensor.materialize_f64(), vec![0.0, 1.0]);
}
