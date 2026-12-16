use super::*;
use crate::builtins::plotting::tests::{ensure_plot_test_env, lock_plot_registry};
use crate::builtins::plotting::{clear_figure, reset_hold_state_for_run};

#[test]
fn zlim_descriptor_signatures_cover_core_forms() {
    let labels: Vec<&str> = ZLIM_DESCRIPTOR
        .signatures
        .iter()
        .map(|sig| sig.label)
        .collect();
    assert!(labels.contains(&"limits = zlim()"));
    assert!(labels.contains(&"zlim([zmin zmax])"));
    assert!(labels.contains(&"mode = zlim('mode')"));
}

#[test]
fn zlim_queries_and_sets_limits() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);

    let _ = zlim_builtin(vec![Value::Tensor(
        runmat_value::Tensor::new(vec![-1.0, 1.0], vec![1, 2]).expect("z limits"),
    )])
    .unwrap();
    let queried = zlim_builtin(Vec::new()).unwrap();
    let tensor = runmat_value::Tensor::try_from(&queried).unwrap();
    assert_eq!(tensor.materialize_f64(), vec![-1.0, 1.0]);
}
