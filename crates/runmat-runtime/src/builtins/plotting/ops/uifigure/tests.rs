use super::*;
use crate::builtins::plotting::state::{
    clone_figure, close_figure, create_axes_for_figure, current_figure_handle,
    figure_graphics_receiver, figure_handles, graphics_receiver_valid, install_figure_observer,
    lock_plot_test_registry, reset_plot_state, select_figure, FigureEventKind, FigureHandle,
};
use runmat_plot::plots::figure::FigureKind;
use runmat_value::Value;
use std::sync::{Arc, Mutex};

#[test]
fn uifigure_publishes_only_valid_initial_state_and_a_live_object() {
    let _guard = lock_plot_test_registry();
    runmat_gc::gc_test_context(|| {
        let runtime = RuntimeContext::new(std::rc::Rc::new(
            crate::execution::RuntimeExecutionService::new(),
        ));
        let _scope = runtime.enter();
        reset_plot_state();
        select_figure(FigureHandle::from(2));
        let initial_current = current_figure_handle();
        let initial_handles = figure_handles();
        let events = Arc::new(Mutex::new(Vec::new()));
        let receiver = Arc::downgrade(&events);
        install_figure_observer(Arc::new(move |event| {
            if let Some(events) = receiver.upgrade() {
                if let Some(figure) = event
                    .figure
                    .filter(|figure| figure.kind() == FigureKind::Ui)
                {
                    events.lock().unwrap().push((
                        event.kind,
                        figure.name.clone(),
                        figure.visible,
                        event.receiver.is_some() && event.scene.is_some(),
                    ));
                }
            }
        }))
        .unwrap();

        let call = |values: &[Value]| {
            futures::executor::block_on(uifigure_builtin(
                Some(runtime.clone()),
                BuiltinArguments::from_borrowed(values, Some(&runtime)).unwrap(),
            ))
        };
        assert!(call(&[
            Value::from("Name"),
            Value::from("Must not publish"),
            Value::from("Position"),
            Value::Num(7.),
        ])
        .is_err());
        assert_eq!(current_figure_handle(), initial_current);
        assert_eq!(figure_handles(), initial_handles);
        assert!(events.lock().unwrap().is_empty());

        let bare = call(&[]).unwrap();
        let bare_handle = current_figure_handle();
        assert_ne!(bare_handle, initial_current);
        assert_eq!(
            clone_figure(initial_current).unwrap().kind(),
            FigureKind::Plot
        );
        let bare_figure = clone_figure(bare_handle).unwrap();
        assert_eq!(bare_figure.kind(), FigureKind::Ui);
        assert!(bare_figure.visible);
        assert!(!bare_figure.number_title);
        for property in ["Children", "CurrentAxes", "Number"] {
            let values = [bare.value().clone(), Value::from(property)];
            let args = BuiltinArguments::from_borrowed(&values, Some(&runtime)).unwrap();
            let value = futures::executor::block_on(
                crate::builtins::plotting::get::get_builtin_async(args),
            )
            .unwrap();
            if property == "Children" {
                assert!(matches!(
                    value,
                    Value::ObjectArray(array) if array.is_empty()
                        && array.class_name().is(runmat_types::standard::GRAPHICS_PLACEHOLDER)
                ));
            } else {
                assert!(matches!(value, Value::Tensor(tensor) if tensor.is_empty()));
            }
        }

        let named = call(&[
            Value::from("Name"),
            Value::from("Results"),
            Value::from("Visible"),
            Value::from("off"),
        ])
        .unwrap();
        let named_handle = current_figure_handle();
        assert_ne!(bare_handle, named_handle);
        let Value::HandleObject(object) = named.value() else {
            panic!("expected a live typed figure");
        };
        assert_eq!(object.class_name, runmat_types::standard::FIGURE);
        let lease = runmat_gc::gc_with_value(&object.target, |value| match value {
            Value::Object(object) => object.graphics_receiver().cloned(),
            _ => None,
        })
        .unwrap()
        .unwrap();
        assert!(lease.shares_lease(&figure_graphics_receiver(named_handle).unwrap().unwrap()));
        assert_eq!(
            events.lock().unwrap().as_slice(),
            &[
                (FigureEventKind::Created, None, true, true),
                (
                    FigureEventKind::Created,
                    Some("Results".into()),
                    false,
                    true
                )
            ]
        );

        assert_eq!(
            create_axes_for_figure(Some(bare_handle)).unwrap(),
            (bare_handle, 0)
        );
        assert!(clone_figure(bare_handle).unwrap().axes_is_live(0));
        close_figure(Some(named_handle)).unwrap();
        select_figure(FigureHandle::from(named_handle.as_u32()));
        assert!(!graphics_receiver_valid(&lease));
        close_figure(Some(named_handle)).unwrap();
        close_figure(Some(bare_handle)).unwrap();
        close_figure(Some(initial_current)).unwrap();
        drop(bare);
    });
}

#[test]
fn uifigure_keeps_user_data_and_reads_position_in_its_units() {
    let _guard = lock_plot_test_registry();
    runmat_gc::gc_test_context(|| {
        let runtime = RuntimeContext::new(std::rc::Rc::new(
            crate::execution::RuntimeExecutionService::new(),
        ));
        let _scope = runtime.enter();
        reset_plot_state();
        let fig = futures::executor::block_on(uifigure_builtin(
            Some(runtime.clone()),
            BuiltinArguments::from_borrowed(
                &[
                    Value::from("Visible"),
                    Value::from("off"),
                    Value::from("UserData"),
                    Value::Num(7.0),
                    Value::from("Position"),
                    Value::Tensor(
                        runmat_value::Tensor::new(vec![97.0, 97.0, 480.0, 288.0], vec![1, 4])
                            .unwrap(),
                    ),
                ],
                Some(&runtime),
            )
            .unwrap(),
        ))
        .unwrap();
        let fig = fig.value().clone();
        // `set` on the typed object needs a presentation adapter; the
        // numeric alias selects the same Figure through the registry.
        let alias = Value::Num(f64::from(current_figure_handle().as_u32()));
        let get = |property: &str| {
            let values = [fig.clone(), Value::from(property)];
            futures::executor::block_on(crate::builtins::plotting::get::get_builtin_async(
                BuiltinArguments::from_borrowed(&values, Some(&runtime)).unwrap(),
            ))
            .unwrap()
        };
        let set =
            |property: &str, value: Value| {
                futures::executor::block_on(crate::builtins::plotting::set::set_builtin_async(
                    vec![alias.clone(), Value::from(property), value],
                ))
                .unwrap();
            };
        assert_eq!(get("UserData"), Value::Num(7.0));
        set("UserData", Value::from("note"));
        assert_eq!(get("UserData"), Value::from("note"));
        assert_eq!(get("Units"), Value::from("pixels"));
        set("Units", Value::from("inches"));
        assert_eq!(get("Units"), Value::from("inches"));
        let Value::Tensor(inches) = get("Position") else {
            panic!("Position is numeric");
        };
        assert_eq!(
            crate::builtins::common::tensor::tensor_values_f64(&inches),
            [1.0, 1.0, 5.0, 3.0]
        );
        set(
            "Position",
            Value::Tensor(runmat_value::Tensor::new(vec![2.0, 1.0, 4.0, 3.0], vec![1, 4]).unwrap()),
        );
        set("Units", Value::from("pixels"));
        let Value::Tensor(pixels) = get("Position") else {
            panic!("Position is numeric");
        };
        assert_eq!(
            crate::builtins::common::tensor::tensor_values_f64(&pixels),
            [193.0, 97.0, 384.0, 288.0]
        );
        assert!(
            futures::executor::block_on(crate::builtins::plotting::set::set_builtin_async(vec![
                alias.clone(),
                Value::from("Units"),
                Value::from("furlongs"),
            ]))
            .is_err()
        );
    });
}
