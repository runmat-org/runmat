use super::*;
use crate::execution::RuntimeExecutionService;
use std::cell::Cell;
use std::rc::Rc;

struct CheckPending {
    runtime: RuntimeContext,
    polls: Rc<Cell<usize>>,
    drops: Rc<Cell<usize>>,
    _pin: PhantomPinned,
}

impl Future for CheckPending {
    type Output = ();

    fn poll(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<Self::Output> {
        assert_eq!(
            self.runtime.active_catch_exception().unwrap().identifier,
            "RunMat:first"
        );
        self.polls.set(self.polls.get() + 1);
        Poll::Pending
    }
}

impl Drop for CheckPending {
    fn drop(&mut self) {
        assert_eq!(
            self.runtime.active_catch_exception().unwrap().identifier,
            "RunMat:first"
        );
        self.drops.set(self.drops.get() + 1);
    }
}

struct CheckReady {
    runtime: RuntimeContext,
    drops: Rc<Cell<usize>>,
    _pin: PhantomPinned,
}

impl Future for CheckReady {
    type Output = ();

    fn poll(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<Self::Output> {
        assert_eq!(
            self.runtime.active_catch_exception().unwrap().identifier,
            "RunMat:first"
        );
        Poll::Ready(())
    }
}

impl Drop for CheckReady {
    fn drop(&mut self) {
        assert_eq!(
            self.runtime.active_catch_exception().unwrap().identifier,
            "RunMat:first"
        );
        self.drops.set(self.drops.get() + 1);
    }
}

struct PanicOnDrop {
    runtime: RuntimeContext,
    drops: Rc<Cell<usize>>,
    _pin: PhantomPinned,
}

impl Future for PanicOnDrop {
    type Output = ();

    fn poll(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<Self::Output> {
        Poll::Ready(())
    }
}

impl Drop for PanicOnDrop {
    fn drop(&mut self) {
        assert_eq!(
            self.runtime.active_catch_exception().unwrap().identifier,
            "RunMat:first"
        );
        self.drops.set(self.drops.get() + 1);
        panic!("child destructor panic");
    }
}

#[test]
fn interleaved_poll_and_drop_never_leak_catch_authority() {
    let first = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    let second = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    let exception = MException::new("RunMat:first".into(), "first".into());
    let polls = Rc::new(Cell::new(0));
    let drops = Rc::new(Cell::new(0));
    let mut pending = Box::pin(first.scope_active_catch(
        Some(exception.clone()),
        CheckPending {
            runtime: first.clone(),
            polls: polls.clone(),
            drops: drops.clone(),
            _pin: PhantomPinned,
        },
    ));
    let waker = futures::task::noop_waker();
    let mut context = Context::from_waker(&waker);
    assert!(pending.as_mut().poll(&mut context).is_pending());
    assert_eq!(polls.get(), 1);
    assert!(first.active_catch_exception().is_none());
    assert!(second.active_catch_exception().is_none());
    {
        let _guard = first.enter_active_catch(Some(exception));
        assert_eq!(
            first.active_catch_exception().unwrap().identifier,
            "RunMat:first"
        );
        assert!(second.active_catch_exception().is_none());
        let _mask = first.enter_active_catch(None);
        assert!(first.active_catch_exception().is_none());
    }
    drop(pending);
    assert_eq!(drops.get(), 1);
    assert!(first.active_catch_exception().is_none());
}

#[test]
fn an_out_of_order_guard_removes_only_its_own_frame() {
    let runtime = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    let outer =
        runtime.enter_active_catch(Some(MException::new("RunMat:outer".into(), "outer".into())));
    let inner =
        runtime.enter_active_catch(Some(MException::new("RunMat:inner".into(), "inner".into())));
    drop(outer);
    assert_eq!(
        runtime.active_catch_exception().unwrap().identifier,
        "RunMat:inner"
    );
    drop(inner);
    assert!(runtime.active_catch_exception().is_none());
}

#[test]
fn unboxed_scope_keeps_the_inner_catch_active_through_pending_drop() {
    let runtime = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    let outer =
        runtime.enter_active_catch(Some(MException::new("RunMat:outer".into(), "outer".into())));
    let polls = Rc::new(Cell::new(0));
    let drops = Rc::new(Cell::new(0));
    let inner = Rc::new(MException::new("RunMat:first".into(), "first".into()));
    let mut pending = Box::pin(runtime.scope_active_catch_unboxed_shared(
        Some(inner),
        CheckPending {
            runtime: runtime.clone(),
            polls: polls.clone(),
            drops: drops.clone(),
            _pin: PhantomPinned,
        },
    ));
    let waker = futures::task::noop_waker();
    let mut context = Context::from_waker(&waker);
    assert!(pending.as_mut().poll(&mut context).is_pending());
    assert_eq!(
        runtime.active_catch_exception().unwrap().identifier,
        "RunMat:outer"
    );
    drop(pending);
    assert_eq!(polls.get(), 1);
    assert_eq!(drops.get(), 1);
    assert_eq!(
        runtime.active_catch_exception().unwrap().identifier,
        "RunMat:outer"
    );
    drop(outer);
    assert!(runtime.active_catch_exception().is_none());
}

#[test]
fn unboxed_unpolled_drop_is_scoped_and_other_sessions_remain_isolated() {
    let runtime = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    let other = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    let drops = Rc::new(Cell::new(0));
    let pending = runtime.scope_active_catch_unboxed_shared(
        Some(Rc::new(MException::new(
            "RunMat:first".into(),
            "first".into(),
        ))),
        CheckPending {
            runtime: runtime.clone(),
            polls: Rc::new(Cell::new(0)),
            drops: drops.clone(),
            _pin: PhantomPinned,
        },
    );
    assert!(runtime.active_catch_exception().is_none());
    assert!(other.active_catch_exception().is_none());
    drop(pending);
    assert_eq!(drops.get(), 1);
    assert!(runtime.active_catch_exception().is_none());
    assert!(other.active_catch_exception().is_none());
}

#[test]
fn unboxed_ready_child_drops_once_before_scope_restoration() {
    let runtime = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    let drops = Rc::new(Cell::new(0));
    let mut ready = Box::pin(runtime.scope_active_catch_unboxed_shared(
        Some(Rc::new(MException::new(
            "RunMat:first".into(),
            "first".into(),
        ))),
        CheckReady {
            runtime: runtime.clone(),
            drops: drops.clone(),
            _pin: PhantomPinned,
        },
    ));
    let waker = futures::task::noop_waker();
    let mut context = Context::from_waker(&waker);
    assert!(ready.as_mut().poll(&mut context).is_ready());
    assert_eq!(drops.get(), 1);
    assert!(runtime.active_catch_exception().is_none());
    drop(ready);
    assert_eq!(drops.get(), 1);
}

#[test]
fn unboxed_child_destructor_unwinds_scope_without_a_second_drop() {
    let runtime = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    let drops = Rc::new(Cell::new(0));
    let mut ready = Box::pin(runtime.scope_active_catch_unboxed_shared(
        Some(Rc::new(MException::new(
            "RunMat:first".into(),
            "first".into(),
        ))),
        PanicOnDrop {
            runtime: runtime.clone(),
            drops: drops.clone(),
            _pin: PhantomPinned,
        },
    ));
    let waker = futures::task::noop_waker();
    let mut context = Context::from_waker(&waker);
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        ready.as_mut().poll(&mut context)
    }));
    assert!(result.is_err());
    assert_eq!(drops.get(), 1);
    assert!(runtime.active_catch_exception().is_none());
    drop(ready);
    assert_eq!(drops.get(), 1);
}
