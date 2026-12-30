use super::*;
use crate::builtins::plotting::state::{
    clone_figure, close_figure, current_figure_handle, figure_handles, lock_plot_test_registry,
    reset_plot_state, set_figure_name, SelectedAppFigure,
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
            futures::executor::block_on(uiaxes_builtin(
                None,
                BuiltinArguments::from_borrowed(values, None).unwrap(),
            ))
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
        assert_eq!(
            meta.next_plot,
            Some(runmat_plot::plots::figure::AxesNextPlot::ReplaceChildren)
        );
        let bare_receiver =
            crate::builtins::plotting::properties::select_graphics_property(bare.value(), "uiaxes")
                .unwrap()
                .unwrap();
        assert_eq!(
            crate::builtins::plotting::state::graphics_receiver_object(
                bare_receiver.receiver().clone(),
            )
            .unwrap(),
            Some(bare.value().clone()),
        );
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
        let stale = SelectedAppFigure::capture(selection, BUILTIN).unwrap();
        set_figure_name(implicit, "Changed while preparing a child".into()).unwrap();
        let stale_error =
            create_app_axes(None, Some(stale), Default::default(), || Ok(())).unwrap_err();
        assert_eq!(
            stale_error.identifier(),
            Some("RunMat:graphics:AppParentChanged")
        );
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
        let unit_update = |units| {
            futures::executor::block_on(crate::builtins::plotting::set::set_builtin_async(vec![
                named.value().clone(),
                Value::from("Units"),
                Value::from(units),
            ]))
        };
        unit_update("inches").unwrap();
        let converted = clone_figure(implicit).unwrap();
        let converted = converted.axes_metadata(1).unwrap();
        assert_eq!(converted.units, "inches");
        for (actual, expected) in converted.position.into_iter().zip([30., 40., 210., 190.]) {
            assert!((actual * 96.0 - expected).abs() < 1.0e-12);
        }
        assert!(unit_update("characters").is_err());
        assert_eq!(
            clone_figure(implicit)
                .unwrap()
                .axes_metadata(1)
                .unwrap()
                .position,
            converted.position
        );
        unit_update("pixels").unwrap();

        let draw = |hidden| {
            let mut args = vec![
                named.value().clone(),
                vector(&[1., 2., 3.]),
                vector(&[1., 4., 9.]),
            ];
            if hidden {
                args.extend([Value::from("HandleVisibility"), Value::from("off")]);
            }
            futures::executor::block_on(crate::builtins::plotting::plot::plot_builtin(args))
                .unwrap()
        };
        let hidden = draw(true);
        let former = draw(false);
        let latest = draw(false);
        let after = clone_figure(implicit).unwrap();
        assert_eq!(after.plot_axes_indices(), &[1, 1]);
        assert_eq!(after.axes_metadata(1).unwrap().y_limits, Some((-1., 8.)));
        assert!(crate::builtins::plotting::state::plot_child_handle_snapshot(hidden).is_ok());
        assert!(crate::builtins::plotting::state::plot_child_handle_snapshot(former).is_err());
        assert!(crate::builtins::plotting::state::plot_child_handle_snapshot(latest).is_ok());

        futures::executor::block_on(crate::builtins::plotting::set::set_builtin_async(vec![
            named.value().clone(),
            Value::from("NextPlot"),
            Value::from("add"),
        ]))
        .unwrap();
        draw(false);
        assert_eq!(clone_figure(implicit).unwrap().len(), 3);
        crate::builtins::plotting::hold::hold_builtin_source(vec![
            named.value().clone(),
            Value::from("off"),
        ])
        .unwrap();
        draw(false);
        let after = clone_figure(implicit).unwrap();
        assert_eq!(after.len(), 1);
        assert_eq!(after.axes_metadata(1).unwrap().y_limits, None);
        assert!(crate::builtins::plotting::state::plot_child_handle_snapshot(hidden).is_err());
        assert_eq!(property(named.value(), "NextPlot"), Value::from("replace"));
        crate::builtins::plotting::hold::hold_builtin_source(vec![named.value().clone()]).unwrap();
        assert_eq!(property(named.value(), "NextPlot"), Value::from("add"));
        let position = after.axes_metadata(1).unwrap().position;
        crate::builtins::plotting::cmds::cla_builtin(vec![
            named.value().clone(),
            Value::from("reset"),
        ])
        .unwrap();
        let after = clone_figure(implicit).unwrap();
        assert!(after.is_empty());
        assert_eq!(after.axes_metadata(1).unwrap().position, position);
        assert_eq!(property(named.value(), "NextPlot"), Value::from("replace"));
        let explicit = create(std::slice::from_ref(&parent)).unwrap();
        assert!(matches!(explicit.value(), Value::HandleObject(_)));
        assert_eq!(current_figure_handle(), implicit);
        let parent_readback = property(explicit.value(), "Parent");
        let compare = |name, left: &Value, right: &Value| {
            futures::executor::block_on(crate::dispatcher::call_builtin_async(
                name,
                &[left.clone(), right.clone()],
            ))
            .unwrap()
        };
        for name in ["isequal", "isequaln", "eq"] {
            assert_eq!(
                compare(name, &parent_readback, &parent).value(),
                &Value::Bool(true)
            );
            assert_eq!(
                compare(name, explicit.value(), &parent).value(),
                &Value::Bool(false)
            );
            assert_eq!(
                compare(name, &parent, &Value::Num(f64::from(implicit.as_u32()))).value(),
                &Value::Bool(false),
            );
        }
        let properties_only = create(&[
            Value::from("FontSize"),
            Value::Num(18.),
            Value::from("Units"),
            Value::from("normalized"),
        ])
        .unwrap();
        let other = current_figure_handle();
        assert_ne!(other, implicit);
        assert!(matches!(
            property(properties_only.value(), "FontSize"),
            Value::Num(18.)
        ));
        let converted = clone_figure(other).unwrap();
        let [_, _, width, height] = converted.position;
        let axes = converted.axes_metadata(0).unwrap();
        assert_eq!(axes.units, "normalized");
        for (actual, expected) in axes.position.into_iter().zip([
            10.0 / width,
            10.0 / height,
            400.0 / width,
            300.0 / height,
        ]) {
            assert!((actual - expected).abs() < 1.0e-12);
        }
        assert!(create(&[
            parent.clone(),
            Value::from("Unsupported"),
            Value::Bool(true)
        ])
        .is_err());
        // With a Runtime the refused axes is deleted; this test has none, so
        // the axes stays; it runs last so earlier axes indices hold (open: Runtime-free cleanup).
        close_figure(Some(other)).unwrap();
        close_figure(Some(implicit)).unwrap();
        assert_eq!(
            crate::builtins::plotting::hold::hold_builtin_source(vec![
                named.value().clone(),
                Value::from("on"),
            ])
            .unwrap_err()
            .identifier(),
            Some("RunMat:graphics:ReceiverRetired")
        );
        assert!(create(&[parent]).is_err());
    });
}

#[test]
fn uiaxes_ruler_style_and_language_properties_round_trip() {
    let _guard = lock_plot_test_registry();
    runmat_gc::gc_test_context(|| {
        reset_plot_state();
        let args = [
            Value::from("Color"),
            vector(&[0.9, 0.9, 0.8]),
            Value::from("Tag"),
            Value::from("main"),
        ];
        let axes = futures::executor::block_on(uiaxes_builtin(
            None,
            BuiltinArguments::from_borrowed(&args, None).unwrap(),
        ))
        .unwrap();
        let get = |key: &str| {
            let values = [axes.value().clone(), Value::from(key)];
            futures::executor::block_on(crate::builtins::plotting::get::get_builtin_async(
                BuiltinArguments::from_borrowed(&values, None).unwrap(),
            ))
            .unwrap()
        };
        let set =
            |key: &str, value: Value| {
                futures::executor::block_on(crate::builtins::plotting::set::set_builtin_async(
                    vec![axes.value().clone(), Value::from(key), value],
                ))
            };
        let text = |value: &str| Value::CharArray(runmat_value::CharArray::new_row(value));
        let as_text = |value: Value| {
            crate::builtins::plotting::style::value_as_string(&value)
                .unwrap()
                .unwrap()
        };
        assert_eq!(get("Color"), vector(&[0.9, 0.9, 0.8]));
        assert_eq!(get("Tag"), text("main"));
        assert_eq!(get("XColor"), vector(&[0.15, 0.15, 0.15]));
        assert_eq!(as_text(get("XDir")), "normal");
        assert_eq!(as_text(get("TickDir")), "out");
        assert_eq!(as_text(get("GridLineStyle")), "-");
        assert_eq!(as_text(get("FontName")), "Helvetica");
        set("FontName", Value::from("Times New Roman")).unwrap();
        set("FontSize", Value::Num(12.)).unwrap();
        for bad in [Value::from(" "), Value::Num(1.)] {
            assert!(set("FontName", bad).is_err());
        }
        assert_eq!(as_text(get("FontName")), "Times New Roman");
        assert_eq!(get("FontSize"), Value::Num(12.));
        for style in ["--", ":", "-.", "none", "-"] {
            set("GridLineStyle", Value::from(style)).unwrap();
            assert_eq!(as_text(get("GridLineStyle")), style);
        }
        assert!(set("GridLineStyle", Value::from("..")).is_err());
        assert!(set("GridLineStyle", Value::Num(1.)).is_err());
        assert_eq!(as_text(get("GridLineStyle")), "-");
        assert_eq!(get("LineWidth"), Value::Num(0.5));
        assert_eq!(as_text(get("PositionConstraint")), "outerposition");
        // An empty axes reads MATLAB's empty limits, and they set back.
        assert_eq!(get("XLim"), vector(&[0., 1.]));
        assert_eq!(get("YLim"), vector(&[0., 1.]));
        set("XLim", get("XLim")).unwrap();
        set("YLim", get("YLim")).unwrap();

        set("YColor", Value::from("none")).unwrap();
        assert_eq!(as_text(get("YColor")), "none");
        assert_eq!(get("XColor"), vector(&[0.15, 0.15, 0.15]));
        set("XColor", vector(&[0.8, 0., 0.])).unwrap();
        set("YColor", Value::from("b")).unwrap();
        set("XDir", Value::from("reverse")).unwrap();
        set("TickDir", Value::from("both")).unwrap();
        set("LineWidth", Value::Num(2.)).unwrap();
        set("Color", Value::from("none")).unwrap();
        assert!(set("TickDir", Value::from("sideways")).is_err());
        assert!(set("XDir", Value::from("up")).is_err());
        assert!(set("LineWidth", Value::Num(-1.)).is_err());
        assert_eq!(get("XColor"), vector(&[0.8, 0., 0.]));
        assert_eq!(get("YColor"), vector(&[0., 0., 1.]));
        assert_eq!(as_text(get("XDir")), "reverse");
        assert_eq!(as_text(get("TickDir")), "both");
        assert_eq!(get("LineWidth"), Value::Num(2.));
        assert_eq!(as_text(get("Color")), "none");
        let figure = clone_figure(current_figure_handle()).unwrap();
        let ruler = &figure.axes_metadata(0).unwrap().ruler;
        assert_eq!(
            ruler.x_direction,
            runmat_plot::plots::figure::YDirection::Reverse
        );
        assert_eq!(
            ruler.tick_dir,
            Some(runmat_plot::plots::figure::TickDirection::Both)
        );

        let order = Value::Tensor(Tensor::new(vec![1., 0., 0., 0.6, 0., 0.], vec![2, 3]).unwrap());
        set("ColorOrder", order.clone()).unwrap();
        assert_eq!(get("ColorOrder"), order);

        set("PositionConstraint", Value::from("innerposition")).unwrap();
        assert_eq!(as_text(get("PositionConstraint")), "innerposition");
        set("Position", vector(&[30., 30., 300., 200.])).unwrap();
        assert_eq!(get("InnerPosition"), vector(&[30., 30., 300., 200.]));

        set("UserData", Value::Num(42.)).unwrap();
        assert_eq!(get("UserData"), Value::Num(42.));
        set("Tag", Value::from("renamed")).unwrap();
        assert_eq!(get("Tag"), text("renamed"));
        assert_eq!(get("ButtonDownFcn"), text(""));

        assert!(matches!(get("Toolbar"), Value::Tensor(ref t) if t.is_empty()));
        assert!(matches!(get("Layout"), Value::Tensor(ref t) if t.is_empty()));
        let refused = set("Toolbar", Value::Tensor(Tensor::zeros(vec![0, 0]))).unwrap_err();
        assert!(refused.to_string().contains("not yet in this release"));
        assert!(set("Interactions", Value::Tensor(Tensor::zeros(vec![0, 0]))).is_err());
    });
}
