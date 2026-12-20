use super::*;
use crate::context::RuntimeContext;
use crate::execution::RuntimeExecutionService;
use std::{cell::Cell, rc::Rc};

#[test]
fn lifecycle_state_does_not_repeat_the_poll_authority() {
    type Ready = std::future::Ready<Result<(), RuntimeError>>;
    assert!(
        std::mem::size_of::<DeferredState<Ready, fn() -> Ready>>()
            <= 2 * std::mem::size_of::<usize>()
    );
}

#[test]
fn factory_and_constructed_future_retire_under_the_selected_context() {
    struct Probe {
        context: RuntimeContext,
        dropped: Rc<Cell<bool>>,
    }
    impl Drop for Probe {
        fn drop(&mut self) {
            let active = crate::context::legacy::active().expect("selected drop scope");
            assert_eq!(active.state_identity(), self.context.state_identity());
            self.dropped.set(true);
        }
    }

    for construct in [false, true] {
        let runtime = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
        let dropped = Rc::new(Cell::new(false));
        let constructed = Rc::new(Cell::new(false));
        let probe = Probe {
            context: runtime.clone(),
            dropped: dropped.clone(),
        };
        let constructed_in_factory = constructed.clone();
        let make_future = move || {
            let active = crate::context::legacy::active().expect("selected factory scope");
            assert_eq!(active.state_identity(), probe.context.state_identity());
            constructed_in_factory.set(true);
            async move {
                let _probe = probe;
                std::future::pending::<Result<(), RuntimeError>>().await
            }
        };
        let mut deferred = runtime
            .prepare_poll_scope()
            .unwrap()
            .prepare_future::<_>()
            .unwrap()
            .defer_result(make_future);
        if construct {
            let waker = futures::task::noop_waker();
            let mut context = Context::from_waker(&waker);
            assert!(Pin::new(&mut deferred).poll(&mut context).is_pending());
            assert!(constructed.get());
            assert!(!dropped.get());
        }
        drop(deferred);
        assert_eq!(constructed.get(), construct);
        assert!(dropped.get());
    }
}
