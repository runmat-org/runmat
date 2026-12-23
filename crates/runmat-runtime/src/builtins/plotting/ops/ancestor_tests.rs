use super::*;
use crate::builtins::plotting::get::get_builtin;
use crate::builtins::plotting::legend::legend_builtin;
use crate::builtins::plotting::plot::plot_builtin;
use crate::builtins::plotting::set::set_builtin;
use crate::builtins::plotting::state::{
    current_axes_state, reset_hold_state_for_run, PlotTestLockGuard,
};
use crate::builtins::plotting::tests::{ensure_plot_test_env, lock_plot_registry};
use crate::builtins::plotting::{clear_figure, reset_plot_state};
use futures::executor::block_on;
use runmat_builtins::BuiltinIntegerAuditKind;
use runmat_builtins::{ANCESTOR_DESCRIPTOR, ANCESTOR_INTEGER_AUDIT};
use runmat_value::{CellArray, IntValue, IntegerStorage, Tensor, Value};

fn setup() -> PlotTestLockGuard {
    let guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_plot_state();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    guard
}

fn vec_tensor(data: Vec<f64>) -> Value {
    Value::Tensor(Tensor::new(data, vec![1, 2]).expect("test tensor"))
}

#[test]
fn descriptor_lists_supported_forms() {
    let labels = ANCESTOR_DESCRIPTOR
        .signatures
        .iter()
        .map(|sig| sig.label)
        .collect::<Vec<_>>();
    assert!(labels.contains(&"p = ancestor(h, type)"));
    assert!(labels.contains(&"p = ancestor(h, type, 'toplevel')"));
    assert_eq!(
        ANCESTOR_INTEGER_AUDIT.kind,
        BuiltinIntegerAuditKind::NotApplicable
    );
}

#[test]
fn line_ancestor_includes_self_axes_figure_and_root() {
    let _guard = setup();
    let line_handle = block_on(plot_builtin(vec![Value::Tensor(
        Tensor::new(vec![1.0, 2.0, 3.0], vec![1, 3]).unwrap(),
    )]))
    .unwrap();

    let axes = current_axes_state();
    let axes_handle = encode_axes_handle(axes.handle, axes.active_index);
    let figure_handle = axes.handle.as_u32() as f64;

    assert_eq!(
        ancestor_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![
                Value::Num(line_handle),
                Value::String("line".into())
            ])
        )
        .unwrap(),
        Value::Num(line_handle)
    );
    assert_eq!(
        ancestor_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![
                Value::Num(line_handle),
                Value::String("axes".into())
            ])
        )
        .unwrap(),
        Value::Num(axes_handle)
    );
    assert_eq!(
        ancestor_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![
                Value::Num(line_handle),
                Value::String("figure".into())
            ])
        )
        .unwrap(),
        Value::Num(figure_handle)
    );
    assert_eq!(
        ancestor_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![
                Value::Num(line_handle),
                Value::String("root".into())
            ])
        )
        .unwrap(),
        Value::Num(0.0)
    );
}

#[test]
fn type_lists_return_nearest_or_top_level_match() {
    let _guard = setup();
    let line_handle = block_on(plot_builtin(vec![Value::Tensor(
        Tensor::new(vec![1.0, 2.0, 3.0], vec![1, 3]).unwrap(),
    )]))
    .unwrap();
    let axes = current_axes_state();
    let axes_handle = encode_axes_handle(axes.handle, axes.active_index);
    let figure_handle = axes.handle.as_u32() as f64;
    let types = CellArray::new(
        vec![Value::String("axes".into()), Value::String("figure".into())],
        1,
        2,
    )
    .unwrap();

    assert_eq!(
        ancestor_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![
                Value::Num(line_handle),
                Value::Cell(types.clone())
            ])
        )
        .unwrap(),
        Value::Num(axes_handle)
    );
    assert_eq!(
        ancestor_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![
                Value::Num(line_handle),
                Value::Cell(types),
                Value::String("toplevel".into())
            ])
        )
        .unwrap(),
        Value::Num(figure_handle)
    );
}

#[test]
fn pseudo_objects_use_encoded_parent_chain() {
    let _guard = setup();
    let _line = block_on(plot_builtin(vec![Value::Tensor(
        Tensor::new(vec![1.0, 2.0, 3.0], vec![1, 3]).unwrap(),
    )]))
    .unwrap();
    let axes = current_axes_state();
    let axes_handle = encode_axes_handle(axes.handle, axes.active_index);
    let x_axis = get_builtin(vec![Value::Num(axes_handle), Value::String("XAxis".into())]).unwrap();
    let Value::Num(x_axis_handle) = x_axis else {
        panic!("XAxis should be numeric ruler handle");
    };

    assert_eq!(
        ancestor_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![
                Value::Num(x_axis_handle),
                Value::String("numericruler".into())
            ])
        )
        .unwrap(),
        Value::Num(x_axis_handle)
    );
    assert_eq!(
        ancestor_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![
                Value::Num(x_axis_handle),
                Value::String("axes".into())
            ])
        )
        .unwrap(),
        Value::Num(axes_handle)
    );
}

#[test]
fn absent_optional_pseudo_objects_return_empty() {
    let _guard = setup();
    let axes = current_axes_state();
    let axes_handle = encode_axes_handle(axes.handle, axes.active_index);
    let legend = get_builtin(vec![
        Value::Num(axes_handle),
        Value::String("Legend".into()),
    ])
    .unwrap();
    assert!(matches!(legend, Value::Tensor(array) if array.shape() == [1, 0]));

    // Only a real legend issues an alias. Retiring it must also retire
    // the captured alias rather than reconstructing it from coordinates.
    let _line = block_on(plot_builtin(vec![Value::Tensor(
        Tensor::new(vec![1.0, 2.0, 3.0], vec![1, 3]).unwrap(),
    )]))
    .unwrap();
    let axes = current_axes_state();
    let axes_handle = encode_axes_handle(axes.handle, axes.active_index);
    let legend_handle = legend_builtin(crate::builtins::common::test_support::builtin_arguments(
        vec![Value::from("signal")],
    ))
    .unwrap();
    assert_eq!(
        get_builtin(vec![Value::Num(axes_handle), Value::from("Legend")]).unwrap(),
        Value::Num(legend_handle),
    );
    legend_builtin(crate::builtins::common::test_support::builtin_arguments(
        vec![Value::from("off")],
    ))
    .unwrap();

    let result = ancestor_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Num(legend_handle),
            Value::String("legend".into()),
        ]),
    )
    .unwrap();
    assert_empty_handle_array(result);
}

#[test]
fn created_legend_matches_itself_and_axes() {
    let _guard = setup();
    let line_handle = block_on(plot_builtin(vec![Value::Tensor(
        Tensor::new(vec![1.0, 2.0, 3.0], vec![1, 3]).unwrap(),
    )]))
    .unwrap();
    set_builtin(vec![
        Value::Num(line_handle),
        Value::String("DisplayName".into()),
        Value::String("signal".into()),
    ])
    .unwrap();
    let legend_handle = legend_builtin(crate::builtins::common::test_support::builtin_arguments(
        vec![],
    ))
    .unwrap();
    let axes = current_axes_state();
    let axes_handle = encode_axes_handle(axes.handle, axes.active_index);

    assert_eq!(
        ancestor_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![
                Value::Num(legend_handle),
                Value::String("legend".into())
            ])
        )
        .unwrap(),
        Value::Num(legend_handle)
    );
    assert_eq!(
        ancestor_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![
                Value::Num(legend_handle),
                Value::String("axes".into())
            ])
        )
        .unwrap(),
        Value::Num(axes_handle)
    );
}

#[test]
fn invalid_scalar_handle_returns_empty() {
    let _guard = setup();
    let result = ancestor_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Num(f64::NAN),
            Value::String("axes".into()),
        ]),
    )
    .unwrap();
    let Value::Tensor(tensor) = result else {
        panic!("expected empty tensor");
    };
    assert_eq!(tensor.shape(), [0, 0]);
    assert!(tensor.materialize_f64().is_empty());
}

#[test]
fn vector_handles_return_matches_without_placeholder_entries() {
    let _guard = setup();
    let line_handle = block_on(plot_builtin(vec![Value::Tensor(
        Tensor::new(vec![1.0, 2.0, 3.0], vec![1, 3]).unwrap(),
    )]))
    .unwrap();
    let axes = current_axes_state();
    let axes_handle = encode_axes_handle(axes.handle, axes.active_index);

    let result = ancestor_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            vec_tensor(vec![line_handle, f64::NAN]),
            Value::String("axes".into()),
        ]),
    )
    .unwrap();
    let Value::Tensor(tensor) = result else {
        panic!("expected tensor result");
    };
    assert_eq!(tensor.shape(), [1, 1]);
    assert_eq!(tensor.materialize_f64()[0], axes_handle);
}

#[test]
fn root_matches_itself() {
    let _guard = setup();
    assert_eq!(
        ancestor_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![
                Value::Num(0.0),
                Value::String("root".into())
            ])
        )
        .unwrap(),
        Value::Num(0.0)
    );
}

#[test]
fn integer_values_are_non_graphics_inputs_and_return_empty() {
    let _guard = setup();
    let scalars = [
        IntValue::I8(0),
        IntValue::I16(0),
        IntValue::I32(0),
        IntValue::I64(0),
        IntValue::U8(0),
        IntValue::U16(0),
        IntValue::U32(0),
        IntValue::U64(0),
    ];
    let arrays = [
        IntegerStorage::I8(vec![0]),
        IntegerStorage::I16(vec![0]),
        IntegerStorage::I32(vec![0]),
        IntegerStorage::I64(vec![0]),
        IntegerStorage::U8(vec![0]),
        IntegerStorage::U16(vec![0]),
        IntegerStorage::U32(vec![0]),
        IntegerStorage::U64(vec![0]),
    ];
    for scalar in scalars {
        assert_empty_handle_array(
            ancestor_builtin(
                None,
                crate::builtins::common::test_support::builtin_arguments(vec![
                    Value::Int(scalar),
                    Value::String("root".into()),
                ]),
            )
            .unwrap(),
        );
    }
    for storage in arrays {
        let handle = Tensor::new_integer(storage, vec![1, 1]).expect("typed non-handle");
        assert_empty_handle_array(
            ancestor_builtin(
                None,
                crate::builtins::common::test_support::builtin_arguments(vec![
                    Value::Tensor(handle),
                    Value::String("root".into()),
                ]),
            )
            .unwrap(),
        );
    }
}

fn assert_empty_handle_array(value: Value) {
    let Value::Tensor(tensor) = value else {
        panic!("expected empty handle array");
    };
    assert_eq!(tensor.numeric_dtype(), NumericDType::F64);
    assert_eq!(tensor.shape(), [0, 0]);
    assert!(tensor.materialize_f64().is_empty());
}
