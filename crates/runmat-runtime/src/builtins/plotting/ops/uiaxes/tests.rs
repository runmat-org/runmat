use super::*;
use crate::builtins::plotting::state::{
    clone_figure, close_figure, current_figure_handle, figure_handles, lock_plot_test_registry,
    reset_plot_state,
};
use runmat_plot::plots::figure::{AxesPresentation, FigureKind};
use runmat_value::{GraphicsReceiverKind, Tensor, Value};

fn vector(values: &[f64]) -> Value {
    Value::Tensor(Tensor::new(values.to_vec(), vec![1, values.len()]).unwrap())
}

#[test]
fn uiaxes_creates_an_exact_parent_and_shares_plot_dispatch() {
    let _guard = lock_plot_test_registry();
    runmat_gc::gc_test_context(|| {
        reset_plot_state();
        let create = |values: &[Value]| {
            uiaxes_builtin(None, BuiltinArguments::from_borrowed(values, None).unwrap())
        };
        let property = |value: &Value, key: &str| {
            let values = [value.clone(), Value::from(key)];
            futures::executor::block_on(crate::builtins::plotting::get::get_builtin_async(
                BuiltinArguments::from_borrowed(&values, None).unwrap(),
            ))
            .unwrap()
        };
        let initial_handles = figure_handles();
        assert!(create(&[
            Value::from("FontSize"),
            Value::Num(15.),
            Value::from("Position"),
            vector(&[0., 0., -1., 20.]),
        ])
        .is_err());
        assert_eq!(figure_handles(), initial_handles);

        let bare = create(&[]).unwrap();
        let implicit = current_figure_handle();
        let figure = clone_figure(implicit).unwrap();
        let meta = figure.axes_metadata(0).unwrap();
        assert_eq!(figure.kind(), FigureKind::Ui);
        assert_eq!(meta.presentation, AxesPresentation::Ui);
        assert_eq!(meta.position, [10., 10., 400., 300.]);
        assert_eq!(meta.units, "pixels");
        let parent = property(bare.value(), "Parent");
        let selection =
            crate::builtins::plotting::properties::select_graphics_property(&parent, "uiaxes")
                .unwrap()
                .unwrap();
        assert_eq!(selection.figure_handle(), implicit);
        assert!(matches!(
            selection.receiver().kind(),
            GraphicsReceiverKind::Figure { .. }
        ));
        assert!(create(&[
            parent.clone(),
            Value::from("Unsupported"),
            Value::Bool(true)
        ])
        .is_err());
        assert!(!clone_figure(implicit).unwrap().axes_is_live(1));

        let named = create(&[
            parent.clone(),
            Value::from("OuterPosition"),
            vector(&[30., 40., 210., 190.]),
            Value::from("YLim"),
            vector(&[-1., 8.]),
        ])
        .unwrap();
        assert_eq!(current_figure_handle(), implicit);
        let Value::HandleObject(handle) = named.value() else {
            panic!("expected a UIAxes object");
        };
        assert_eq!(handle.class_name, runmat_types::standard::UI_AXES);
        let meta = clone_figure(implicit).unwrap();
        let meta = meta.axes_metadata(1).unwrap();
        assert_eq!(meta.position, [30., 40., 210., 190.]);
        assert_eq!(meta.y_limits, Some((-1., 8.)));
        assert!(matches!(
            property(named.value(), "OuterPosition"),
            Value::Tensor(_)
        ));

        futures::executor::block_on(crate::builtins::plotting::plot::plot_builtin(vec![
            named.value().clone(),
            vector(&[1., 2., 3.]),
            vector(&[1., 4., 9.]),
        ]))
        .unwrap();
        assert_eq!(clone_figure(implicit).unwrap().plot_axes_indices(), &[1]);
        let explicit = create(&[parent.clone()]).unwrap();
        assert!(matches!(explicit.value(), Value::HandleObject(_)));
        assert_eq!(current_figure_handle(), implicit);
        let properties_only = create(&[Value::from("FontSize"), Value::Num(18.)]).unwrap();
        let other = current_figure_handle();
        assert_ne!(other, implicit);
        assert!(matches!(
            property(properties_only.value(), "FontSize"),
            Value::Num(18.)
        ));
        close_figure(Some(other)).unwrap();
        close_figure(Some(implicit)).unwrap();
        assert!(create(&[parent]).is_err());
    });
}
