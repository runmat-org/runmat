use super::*;
use runmat_builtins::STEM_DESCRIPTOR;
fn stem_builtin(args: Vec<Value>) -> crate::BuiltinResult<f64> {
    futures::executor::block_on(super::stem_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(args),
    ))
}
use crate::builtins::plotting::get::get_builtin;
use crate::builtins::plotting::set::set_builtin;
use crate::builtins::plotting::subplot::subplot_builtin;
use crate::builtins::plotting::tests::{ensure_plot_test_env, lock_plot_registry};
use crate::builtins::plotting::{
    clear_figure, clone_figure, current_figure_handle, reset_hold_state_for_run,
};
use runmat_plot::plots::PlotElement;

fn tensor_from(data: &[f64]) -> Tensor {
    Tensor::new(data.to_vec(), vec![data.len()]).expect("stem test vector")
}

#[test]
fn stem_builds_plot_from_y_only() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    let handle = stem_builtin(vec![Value::Tensor(tensor_from(&[1.0, 2.0, 3.0]))]).unwrap();
    let fig = clone_figure(current_figure_handle()).unwrap();
    assert!(matches!(fig.plots().next().unwrap(), PlotElement::Stem(_)));
    let ty = get_builtin(vec![Value::Num(handle), Value::String("Type".into())]).unwrap();
    assert_eq!(ty, Value::String("stem".into()));
    let live_axes_id = subplot_builtin(Value::Num(1.0), Value::Num(1.0), Value::Num(1.0))
        .expect("live axes handle");
    for y in [
        Value::Num(live_axes_id),
        Value::Int(runmat_value::IntValue::U64(9_007_199_254_740_993)),
        Value::Tensor(Tensor::from_f32(vec![4.0], vec![1, 1]).unwrap()),
    ] {
        let expected = NumericInput::from_value(y.clone(), "stem").unwrap();
        let NumericInput::Host(expected) = expected else {
            panic!("host scalar")
        };
        let handle = stem_builtin(vec![y]).expect("scalar stem");
        let Value::Tensor(x) = get_builtin(vec![Value::Num(handle), Value::from("XData")]).unwrap()
        else {
            panic!("XData")
        };
        let Value::Tensor(y) = get_builtin(vec![Value::Num(handle), Value::from("YData")]).unwrap()
        else {
            panic!("YData")
        };
        assert_eq!(x.materialize_f64(), vec![1.0]);
        assert_eq!(y.numeric_dtype(), expected.numeric_dtype());
        assert_eq!(y.integer_storage(), expected.integer_storage());
        assert_eq!(y.materialize_f64(), expected.materialize_f64());
    }
    let styled = stem_builtin(vec![Value::Num(live_axes_id), Value::from("filled")]).unwrap();
    assert_eq!(
        get_builtin(vec![Value::Num(styled), Value::from("Filled")]).unwrap(),
        Value::Bool(true)
    );
}

#[test]
fn stem_graphics_properties_preserve_wide_integer_source_storage() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    let wide = 9_007_199_254_740_993_u64;
    let x = Tensor::new_integer(
        runmat_value::IntegerStorage::U64(vec![wide, wide + 2]),
        vec![1, 2],
    )
    .expect("XData");
    let y = Tensor::new_integer(runmat_value::IntegerStorage::I16(vec![-3, 4]), vec![2, 1])
        .expect("YData");
    let handle = stem_builtin(vec![Value::Tensor(x), Value::Tensor(y)]).expect("stem");
    let Value::Tensor(x) =
        get_builtin(vec![Value::Num(handle), Value::from("XData")]).expect("XData")
    else {
        panic!("expected XData tensor");
    };
    let Value::Tensor(y) =
        get_builtin(vec![Value::Num(handle), Value::from("YData")]).expect("YData")
    else {
        panic!("expected YData tensor");
    };
    assert_eq!(
        x.integer_storage(),
        Some(&runmat_value::IntegerStorage::U64(vec![wide, wide + 2]))
    );
    assert_eq!(
        y.integer_storage(),
        Some(&runmat_value::IntegerStorage::I16(vec![-3, 4]))
    );
    assert_eq!(x.shape(), [1, 2]);
    assert_eq!(y.shape(), [2, 1]);
}

#[test]
fn stem_supports_axes_target_and_filled_option() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    let ax = subplot_builtin(Value::Num(1.0), Value::Num(2.0), Value::Num(2.0)).unwrap();
    let target = current_figure_handle();
    let other = crate::builtins::plotting::state::new_figure_handle();
    let result = stem_builtin(vec![
        Value::Num(ax),
        Value::Tensor(tensor_from(&[1.0, 2.0])),
        Value::Tensor(tensor_from(&[3.0, 4.0])),
        Value::String("DisplayName".into()),
        Value::String("Impulse".into()),
        Value::String("BaseValue".into()),
        Value::Num(-1.0),
        Value::String("filled".into()),
    ]);
    if let Err(err) = &result {
        assert!(crate::builtins::plotting::state::presentation_unavailable(
            err
        ));
    }
    let handle = result.unwrap_or(-1.0);
    assert!(clone_figure(other).unwrap().plots().next().is_none());
    let fig = clone_figure(target).unwrap();
    assert_eq!(fig.plot_axes_indices()[0], 1);
    let PlotElement::Stem(stem) = fig.plots().next().unwrap() else {
        panic!("expected stem");
    };
    assert_eq!(stem.baseline, -1.0);
    assert_eq!(stem.label.as_deref(), Some("Impulse"));
    assert!(stem.marker.as_ref().map(|m| m.filled).unwrap_or(false));
    set_builtin(vec![
        Value::Num(handle),
        Value::String("Filled".into()),
        Value::Bool(false),
    ])
    .unwrap();
    let filled = get_builtin(vec![Value::Num(handle), Value::String("Filled".into())]).unwrap();
    assert_eq!(filled, Value::Bool(false));

    runmat_gc::gc_test_context(|| {
        use crate::builtins::plotting::state::{
            axes_graphics_receiver, graphics_receiver_object, select_figure,
        };
        select_figure(other);
        let receiver = axes_graphics_receiver(target, 1).unwrap().unwrap();
        let axes = graphics_receiver_object(receiver).unwrap().unwrap();
        assert!(matches!(axes, Value::HandleObject(_)));
        let stem = stem_builtin(vec![axes, Value::Num(7.0)]).unwrap();
        assert_eq!(
            get_builtin(vec![Value::Num(stem), Value::from("Type")]).unwrap(),
            Value::from("stem")
        );
        let figure = clone_figure(target).unwrap();
        assert_eq!(figure.plot_axes_indices(), &[1]);
        assert!(clone_figure(other).unwrap().plots().next().is_none());
    });
}

#[test]
fn stem_accepts_scalar_point() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    let _ = stem_builtin(vec![Value::Num(1.0), Value::Num(2.0)]).unwrap();
    let fig = clone_figure(current_figure_handle()).unwrap();
    let PlotElement::Stem(plot) = fig.plots().next().unwrap() else {
        panic!("expected stem")
    };
    assert_eq!(plot.x, vec![1.0]);
    assert_eq!(plot.y, vec![2.0]);
}

#[test]
fn stem_descriptor_signatures_cover_supported_forms() {
    let labels: Vec<&str> = STEM_DESCRIPTOR
        .signatures
        .iter()
        .map(|sig| sig.label)
        .collect();
    assert!(labels.contains(&"h = stem(Y)"));
    assert!(labels.contains(&"h = stem(Y, LineSpec)"));
    assert!(labels.contains(&"h = stem(X, Y)"));
    assert!(labels.contains(&"h = stem(ax, Y, Name, Value, ...)"));
    assert!(labels.contains(&"h = stem(ax, X, Y, Name, Value, ...)"));
}

#[test]
fn stem_missing_input_uses_stable_identifier() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    let err = stem_builtin(vec![]).expect_err("missing args should fail");
    assert_eq!(err.identifier(), STEM_ERROR_INVALID_ARGUMENT.identifier);
}
