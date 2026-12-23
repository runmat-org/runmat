use super::*;
use crate::context::{GraphicsFlushRequest, RuntimeGraphicsFlushOperation, RuntimeServicePorts};
use futures::executor::block_on;
use runmat_value::{CharArray, IntegerStorage, Tensor};
use std::{cell::RefCell, rc::Rc};

#[test]
fn explicit_placement_dispatches_only_the_selected_live_figure() {
    struct Witness {
        expected: RefCell<(GraphicsReceiverRef, WindowPlacement)>,
        preparations: RefCell<Vec<NativeFigurePlacementRequest>>,
    }
    impl RuntimeGraphicsPresentationService for Witness {
        fn flush(&self, _: GraphicsFlushRequest) -> Pin<Box<dyn RuntimeGraphicsFlushOperation>> {
            panic!("explicit placement must not flush other Figures or callbacks")
        }

        fn prepare_native_figure_placement<'a>(
            &'a self,
            runtime: &'a RuntimeContext,
            request: NativeFigurePlacementRequest,
        ) -> Result<NativeFigurePlacementCompletion<'a>, RuntimeError> {
            request.check(runtime)?;
            let expected = self.expected.borrow();
            assert!(request.receiver().shares_lease(&expected.0));
            assert_eq!(request.placement(), expected.1);
            self.preparations.borrow_mut().push(request);
            // This witness proves selection and refusal; it never forges
            // a native window or a final placement receipt.
            Err(native_placement_unavailable())
        }
    }

    let _guard = state::lock_plot_test_registry();
    runmat_gc::gc_test_context(|| {
        state::reset_plot_state();
        let args = crate::call::BuiltinArguments::from_borrowed(&[], None).unwrap();
        let figure = futures::executor::block_on(
            crate::builtins::plotting::uifigure::uifigure_builtin(None, args),
        )
        .unwrap();
        let coordinate = state::current_figure_handle();
        let expected = state::figure_graphics_receiver(coordinate)
            .unwrap()
            .unwrap();
        // A different current Figure must not redirect explicit selection.
        let other = state::new_figure_handle();
        let service = Rc::new(Witness {
            expected: RefCell::new((expected, WindowPlacement::Onscreen)),
            preparations: RefCell::new(Vec::new()),
        });
        let unattached =
            RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()));
        assert_eq!(
            block_on(unattached.dispatch_explicit_native_figure(figure.value(), None))
                .unwrap_err()
                .identifier
                .as_deref(),
            Some("RunMat:graphics:NativeWindowPlacementUnavailable"),
        );
        let runtime = unattached.with_service_ports(
            RuntimeServicePorts::default().with_graphics_presentation(service.clone()),
        );
        assert!(
            block_on(runtime.dispatch_explicit_native_figure(
                &Value::Num(f64::from(coordinate.as_u32())),
                None,
            ))
            .is_err()
        );
        assert!(block_on(
            runtime.dispatch_explicit_native_figure(figure.value(), Some(&Value::from("invalid")),)
        )
        .is_err());
        assert!(service.preparations.borrow().is_empty());
        let language = |values: &[Value], outputs| {
            block_on(crate::call_builtin_sequence_async_with_outputs_in_context(
                &runtime, "movegui", values, outputs,
            ))
        };
        let explicit = std::slice::from_ref(figure.value());
        assert_eq!(
            language(explicit, 1).unwrap_err().identifier.as_deref(),
            Some("RunMat:movegui:TooManyOutputs"),
        );
        assert!(service.preparations.borrow().is_empty());
        let assert_selected = |values: &[Value]| {
            assert_eq!(
                language(values, 0).unwrap_err().identifier.as_deref(),
                Some("RunMat:graphics:NativeWindowPlacementUnavailable"),
            );
            if !WindowOpenPort::supports_placement() {
                assert!(block_on(runtime.dispatch_native_figure_call(values)).is_err());
            }
        };
        assert_selected(explicit);
        assert_eq!(service.preparations.borrow().len(), 1);
        let current = state::figure_graphics_receiver(other).unwrap().unwrap();
        let callback_scene = state::GraphicsPropertySelection::capture(current.clone())
            .unwrap()
            .scene_snapshot_entry()
            .unwrap()
            .scene_lease;
        state::select_current_figure_if_exists(coordinate).unwrap();
        // An admitted callback scene selects its own regular Figure even
        // when the current Figure changed. Same-number candidates never do.
        assert!(
            state::implicit_native_figure_receiver(Some(&callback_scene))
                .unwrap()
                .shares_lease(&current)
        );
        let unrelated = GraphicsSceneLease::candidate(other.as_u32());
        assert!(state::implicit_native_figure_receiver(Some(&unrelated)).is_none());
        assert!(state::implicit_native_figure_receiver(None).is_none());
        let number = f64::from(other.as_u32());
        *service.expected.borrow_mut() = (current.clone(), WindowPlacement::Onscreen);
        assert_eq!(
            block_on(runtime.dispatch_native_figure_call(&[Value::Num(number)]))
                .unwrap_err()
                .identifier
                .as_deref(),
            Some("RunMat:graphics:NativeWindowPlacementUnavailable"),
        );
        let location = WindowPlacement::named("west").unwrap();
        *service.expected.borrow_mut() = (current.clone(), location);
        let scalar = Value::Tensor(Tensor::new(vec![number], vec![1, 1]).unwrap());
        assert_selected(&[scalar, Value::from("west")]);
        for invalid in [
            Value::Num(number + 0.25),
            Value::Num(f64::NAN),
            Value::Num(f64::from(u32::MAX) + 1.0),
            Value::from(number.to_string()),
            Value::Int(runmat_value::IntValue::U32(other.as_u32())),
            Value::Tensor(Tensor::from_f32(vec![number as f32], vec![1, 1]).unwrap()),
        ] {
            assert!(
                block_on(runtime.dispatch_native_figure_call(&[invalid, Value::from("west")]))
                    .is_err()
            );
        }
        assert_eq!(service.preparations.borrow().len(), 3);
        state::select_current_figure_if_exists(other).unwrap();
        *service.expected.borrow_mut() = (current.clone(), location);
        assert_selected(&[Value::from("west")]);
        *service.expected.borrow_mut() = (current, WindowPlacement::Onscreen);
        assert_selected(&[]);
        assert_eq!(service.preparations.borrow().len(), 5);
        state::close_figure(Some(coordinate)).unwrap();
        state::select_figure(coordinate);
        assert!(block_on(runtime.dispatch_explicit_native_figure(figure.value(), None)).is_err());
        assert_eq!(service.preparations.borrow().len(), 5);
        state::close_figure(Some(other)).unwrap();
        state::select_figure(other);
        assert!(
            service.preparations.borrow()[1].check(&runtime).is_err(),
            "an already admitted numeric selection must not retarget a recycled Figure number",
        );
    });
}

#[test]
fn explicit_placement_accepts_bounded_named_and_real_vector_forms() {
    assert_eq!(parse_location(None).unwrap(), WindowPlacement::Onscreen);
    for label in [
        "north",
        "south",
        "east",
        "west",
        "northeast",
        "northwest",
        "southeast",
        "southwest",
        "center",
        "onscreen",
    ] {
        let expected = WindowPlacement::named(label).unwrap();
        assert_eq!(
            parse_location(Some(&Value::String(label.to_owned().into()))).unwrap(),
            expected
        );
        assert_eq!(
            parse_location(Some(&Value::CharArray(CharArray::new_row(label)))).unwrap(),
            expected
        );
    }
    let tensor = Value::Tensor(Tensor::new(vec![-10.5, 20.0], vec![2, 1]).unwrap());
    assert_eq!(
        parse_location(Some(&tensor)).unwrap(),
        WindowPlacement::Edges { x: -10.5, y: 20.0 }
    );
    let integer =
        Value::Tensor(Tensor::new_integer(IntegerStorage::I64(vec![25, -10]), vec![1, 2]).unwrap());
    assert_eq!(
        parse_location(Some(&integer)).unwrap(),
        WindowPlacement::Edges { x: 25.0, y: -10.0 }
    );
    let wide = Value::Tensor(
        Tensor::new_integer(IntegerStorage::U64(vec![u64::MAX, 0]), vec![1, 2]).unwrap(),
    );
    assert!(parse_location(Some(&wide)).is_err());
    let invalid = Value::Tensor(Tensor::new(vec![f64::NAN, 0.0], vec![1, 2]).unwrap());
    assert!(parse_location(Some(&invalid)).is_err());
    assert!(parse_location(Some(&Value::String("centered".to_owned().into()))).is_err());
}
