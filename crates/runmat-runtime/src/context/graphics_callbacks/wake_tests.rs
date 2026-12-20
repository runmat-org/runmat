use super::*;
use crate::context::RuntimeContext;
use crate::execution::RuntimeExecutionService;
use futures::FutureExt;
use std::num::NonZeroUsize;

#[test]
fn host_admission_wakes_idle_owner_and_close_retires_waiter() {
    futures::executor::block_on(async {
        let queue = RuntimeGraphicsCallbackQueue::new(
            NonZeroUsize::new(2).expect("nonzero pending"),
            NonZeroUsize::new(1).expect("nonzero registrations"),
        );
        let selected = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
        let callback: Rc<GraphicsCallbackResponder> =
            Rc::new(|_| Box::pin(async { Ok(GraphicsCallbackResult::Completed) }));
        let (_owner, ingress) = queue
            .register_response(selected, 9, GraphicsCallbackKind::PanActionPre, callback)
            .expect("register callback");
        let mut waiting = Box::pin(queue.wait_for_host_admission());
        assert!(waiting.as_mut().now_or_never().is_none());
        ingress
            .send(GraphicsCallbackHostEvent {
                figure: 9,
                kind: GraphicsCallbackKind::PanActionPre,
                position: None,
            })
            .expect("host admission");
        assert!(waiting.await);
        queue.process().await.expect("drain admitted callback");

        let mut waiting = Box::pin(queue.wait_for_host_admission());
        assert!(waiting.as_mut().now_or_never().is_none());
        queue.close();
        assert!(!waiting.await);
    });
}
