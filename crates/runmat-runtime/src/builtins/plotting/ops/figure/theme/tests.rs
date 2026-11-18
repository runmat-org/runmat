use super::*;
use crate::builtins::common::test_support::builtin_arguments;
use crate::builtins::plotting::tests::{ensure_plot_test_env, lock_plot_registry};
use runmat_value::Tensor;

fn call(args: Vec<Value>) -> BuiltinResult<Value> {
    futures::executor::block_on(theme_builtin(None, builtin_arguments(args)))
}

fn style(value: &Value) -> String {
    let Value::Object(object) = value else {
        panic!("expected a GraphicsTheme: {value:?}");
    };
    assert!(object.is_class(GRAPHICS_THEME));
    value_text_scalar_string(object.property("BaseColorStyle").unwrap()).unwrap()
}

fn alias(handle: state::FigureHandle) -> Value {
    Value::Num(f64::from(handle.as_u32()))
}

#[test]
fn theme_round_trips_figure_properties_and_array_shape() {
    let _lock = lock_plot_registry();
    ensure_plot_test_env();
    state::reset_plot_state();
    assert!(call(vec![chars("wrong")]).is_err());
    assert!(state::current_figure_handle_if_exists().is_none());
    {
        let _outputs = crate::output_count::push_output_count(Some(2)).unwrap();
        assert!(call(vec![chars("light")]).is_err());
        assert!(state::current_figure_handle_if_exists().is_none());
    }

    let first = state::new_figure_handle();
    let second = state::new_figure_handle();
    let dark = call(vec![alias(first), chars("dark")]).unwrap();
    assert_eq!(style(&dark), "dark");
    assert_eq!(style(&call(vec![chars("light")]).unwrap()), "light");
    assert_eq!(state::current_figure_handle_if_exists(), Some(second));
    let pair = Value::Tensor(
        Tensor::new(
            vec![f64::from(first.as_u32()), f64::from(second.as_u32())],
            vec![2, 1],
        )
        .unwrap(),
    );
    let Value::ObjectArray(array) = call(vec![pair.clone()]).unwrap() else {
        panic!("expected an array of GraphicsTheme values");
    };
    assert_eq!(array.shape(), &[2, 1]);
    assert_eq!(style(&array.data()[0]), "dark");
    assert_eq!(style(&array.data()[1]), "light");
    call(vec![pair, dark]).unwrap();
    assert_eq!(style(&call(vec![alias(second)]).unwrap()), "dark");

    let handle = properties::PlotHandle::Figure(first);
    assert_eq!(
        properties::get_properties(handle.clone(), Some("ThemeMode"), NAME).unwrap(),
        chars("manual"),
    );
    call(vec![alias(first), chars("auto")]).unwrap();
    assert_eq!(
        properties::get_properties(handle.clone(), Some("ThemeMode"), NAME).unwrap(),
        chars("auto"),
    );
    let implied = call(vec![alias(first)]).unwrap();
    properties::set_properties_with_runtime(
        None,
        handle.clone(),
        FunctionArgumentView::from_slice(&[chars("ThemeMode"), chars("manual")]),
        NAME,
    )
    .unwrap();
    assert_eq!(call(vec![alias(first)]).unwrap(), implied);
    assert_eq!(
        properties::get_properties(handle, Some("ThemeMode"), NAME).unwrap(),
        chars("manual"),
    );
    let malformed =
        Value::Tensor(Tensor::new(vec![f64::from(second.as_u32()), 0.0], vec![1, 2]).unwrap());
    assert!(call(vec![malformed, chars("light")]).is_err());
    assert_eq!(style(&call(vec![alias(second)]).unwrap()), "dark");
}
