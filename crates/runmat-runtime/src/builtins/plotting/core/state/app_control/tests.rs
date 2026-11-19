use super::*;
use crate::context::{
    GraphicsCallbackHostEvent, GraphicsCallbackHostFailure, GraphicsCallbackReceipt,
    GraphicsCallbackResult, GraphicsCallbackRolePayload, GraphicsFlushDisposition,
    GraphicsFlushReceipt, GraphicsFlushRequest, GraphicsPresentation, RuntimeGraphicsCallbackQueue,
    RuntimeGraphicsFlushOperation, RuntimeServicePorts,
};
use std::{
    future::Future,
    pin::Pin,
    rc::Rc,
    task::{Context, Poll},
};

struct Host;

impl RuntimeGraphicsPresentationService for Host {
    fn flush(&self, _: GraphicsFlushRequest) -> Pin<Box<dyn RuntimeGraphicsFlushOperation>> {
        panic!("control must use selected presentation");
    }
    fn admit_scene_update(&self, _: &RuntimeGraphicsSceneProposal) -> BuiltinResult<()> {
        Ok(())
    }
    fn present_scene_update(
        &self,
        _: RuntimeGraphicsScene,
    ) -> BuiltinResult<Pin<Box<dyn RuntimeGraphicsFlushOperation>>> {
        Ok(Box::pin(Paint(false)))
    }
}

struct Paint(bool);
impl Future for Paint {
    type Output = BuiltinResult<GraphicsFlushReceipt>;
    fn poll(mut self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<Self::Output> {
        self.0 = true;
        Poll::Ready(Ok(GraphicsFlushReceipt {
            presentation: GraphicsPresentation::Presented,
            callbacks: GraphicsCallbackReceipt::Deferred,
        }))
    }
}
impl RuntimeGraphicsFlushOperation for Paint {
    fn disposition(&self) -> GraphicsFlushDisposition {
        if self.0 {
            GraphicsFlushDisposition::Published
        } else {
            GraphicsFlushDisposition::NotPublished
        }
    }
    fn abandon(self: Pin<&mut Self>) -> GraphicsFlushDisposition {
        self.disposition()
    }
}

#[test]
fn selected_control_read_delete_and_slot_reuse_are_exact() {
    let _registry = lock_plot_test_registry();
    runmat_gc::gc_test_context(|| {
        reset_plot_state();
        let runtime =
            RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()));
        let limit = std::num::NonZeroUsize::new(8).unwrap();
        let queue = RuntimeGraphicsCallbackQueue::new_for_selected(&runtime, limit, limit);
        let runtime = runtime.with_service_ports(
            RuntimeServicePorts::default()
                .with_graphics_presentation(Rc::new(Host))
                .with_graphics_callback_queue(queue.downgrade()),
        );
        let _scope = runtime.enter();
        let parent = crate::builtins::plotting::uifigure::uifigure_builtin(
            Some(runtime.clone()),
            crate::call::BuiltinArguments::from_borrowed(&[], Some(&runtime)).unwrap(),
        )
        .unwrap();
        let build = || {
            futures::executor::block_on(create(
                &runtime,
                parent.value(),
                AppControlFrame::defaults(0, AppControlKind::StateButton { value: true }),
            ))
            .unwrap()
        };
        let control = build();
        let selected = |value| {
            crate::builtins::plotting::properties::select_graphics_property(value, "test")
                .unwrap()
                .unwrap()
        };
        let original = selected(control.value());
        assert_eq!(
            read(Some(&runtime), &original, Some("Value"), "test").unwrap(),
            Value::Bool(true)
        );
        let received = Rc::new(std::cell::Cell::new(0_u32));
        let ingress = attach_button_response(&runtime, control.value(), {
            let received = received.clone();
            Rc::new(move |_, event, payload| {
                assert_eq!(event.kind, GraphicsCallbackKind::AppButtonValueChanged);
                assert!(matches!(
                    payload,
                    GraphicsCallbackRolePayload::AppButton { .. }
                ));
                received.set(received.get() + 1);
                Box::pin(async { Ok(GraphicsCallbackResult::Completed) })
            })
        })
        .unwrap();
        let scene = {
            let guard = registry();
            original.validate(&guard).unwrap().scene_lease.clone()
        };
        let event = GraphicsCallbackHostEvent {
            figure: original.figure_handle().as_u32(),
            kind: GraphicsCallbackKind::AppButtonValueChanged,
            position: None,
        };
        let payload = GraphicsCallbackRolePayload::AppButton {
            figure: original.figure_receiver().clone(),
            scene,
            control: original.receiver().clone(),
        };
        let receipt = ingress.request_bound(event, payload.clone()).unwrap();
        futures::executor::block_on(queue.process()).unwrap();
        assert_eq!(
            futures::executor::block_on(receipt),
            Ok(GraphicsCallbackResult::Completed)
        );
        assert_eq!(received.get(), 1);
        let retired_receipt = ingress.request_bound(event, payload).unwrap();
        let alias = control.value().clone();
        assert!(futures::executor::block_on(try_delete(Some(&runtime), &alias)).unwrap());
        assert!(!graphics_receiver_valid(original.receiver()));
        let successor = build();
        let successor = selected(successor.value());
        assert_eq!(successor.receiver().kind(), original.receiver().kind());
        assert!(!successor.receiver().shares_lease(original.receiver()));
        futures::executor::block_on(queue.process()).unwrap();
        assert_eq!(
            futures::executor::block_on(retired_receipt),
            Err(GraphicsCallbackHostFailure::Retired)
        );
        assert_eq!(received.get(), 1);
        assert!(futures::executor::block_on(try_delete(Some(&runtime), &alias)).is_err());
        assert!(graphics_receiver_valid(successor.receiver()));
    });
}
