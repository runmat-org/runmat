use super::*;
use runmat_value::{IntegerStorage, Tensor};

#[test]
fn axes_target_parser_reads_typed_integer_storage_exactly() {
    use crate::builtins::plotting::subplot::subplot_builtin;
    use crate::builtins::plotting::tests::{ensure_plot_test_env, lock_plot_registry};
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    crate::builtins::plotting::reset_plot_state();
    let encoded = subplot_builtin(Value::Num(1.0), Value::Num(3.0), Value::Num(3.0)).unwrap();
    // Grid position is not the registry index. Keep the selected target
    // and switch to a different live Axes before resolving its alias.
    let target = current_axes_target();
    let other = subplot_builtin(Value::Num(1.0), Value::Num(3.0), Value::Num(1.0)).unwrap();
    let current = current_axes_target();
    assert_eq!(target.0, current.0);
    assert_ne!(target.1, current.1);
    assert_ne!(encoded, other);
    assert!(encoded > f64::from(u32::MAX) && is_axes_handle_alias_number(encoded));
    let tensor =
        Tensor::new_integer(IntegerStorage::U64(vec![encoded as u64]), vec![1, 1]).unwrap();

    assert_eq!(
        try_parse_axes_target("legend", &Value::Tensor(tensor)),
        Some(target)
    );
}
