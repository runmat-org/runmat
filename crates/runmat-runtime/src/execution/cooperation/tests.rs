use super::*;
use futures::task::noop_waker;
use runmat_execution::cancellation::CancellationSource;
use runmat_execution::CancellationReason;
use std::cell::Cell;
use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll};

#[test]
fn native_policy_never_calls_turn_and_quantum_accounts_exactly() {
    let source = CancellationSource::new();
    let serial = Rc::new(super::super::RuntimeExecutionService::new());
    let mut actual_native = CpuCooperationBudget::new(serial, source.token());
    assert!(actual_native.turn.is_none());
    futures::executor::block_on(actual_native.checkpoint(u64::MAX)).unwrap();
    let calls = Rc::new(Cell::new(0));
    let count = calls.clone();
    let mut never = CpuCooperationBudget::with_test_turn(
        CpuCooperationPolicy::NeverYield,
        source.token(),
        move || {
            count.set(count.get() + 1);
            Box::pin(async { Ok(()) })
        },
    );
    futures::executor::block_on(never.checkpoint(u64::MAX)).unwrap();
    assert_eq!(calls.get(), 0);

    let count = calls.clone();
    let mut quantum = CpuCooperationBudget::with_test_turn(
        CpuCooperationPolicy::WorkQuantum(NonZeroU64::new(7).unwrap()),
        source.token(),
        move || {
            count.set(count.get() + 1);
            Box::pin(async { Ok(()) })
        },
    );
    futures::executor::block_on(quantum.checkpoint(6)).unwrap();
    assert_eq!(calls.get(), 0);
    futures::executor::block_on(quantum.checkpoint(1)).unwrap();
    assert_eq!(calls.get(), 1);
    futures::executor::block_on(quantum.checkpoint(u64::MAX)).unwrap();
    assert_eq!(calls.get(), 2);
    assert_eq!(quantum.pending_work, (u128::from(u64::MAX) % 7) as u64);
    futures::executor::block_on(quantum.checkpoint(2)).unwrap();
    let pending = quantum.pending_work;
    futures::executor::block_on(quantum.checkpoint(u64::MAX)).unwrap();
    assert_eq!(calls.get(), 3);
    assert_eq!(
        quantum.pending_work,
        ((u128::from(pending) + u128::from(u64::MAX)) % 7) as u64
    );
}

#[test]
fn pending_turn_is_cancelled_and_dropped_with_its_listener() {
    let source = CancellationSource::new();
    let dropped = Rc::new(Cell::new(false));
    struct PendingTurn(Rc<Cell<bool>>);
    impl Future for PendingTurn {
        type Output = Result<(), ExecutionServiceError>;
        fn poll(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<Self::Output> {
            Poll::Pending
        }
    }
    impl Drop for PendingTurn {
        fn drop(&mut self) {
            self.0.set(true);
        }
    }
    let dropped_turn = dropped.clone();
    let mut budget = CpuCooperationBudget::with_test_turn(
        CpuCooperationPolicy::WorkQuantum(NonZeroU64::new(1).unwrap()),
        source.token(),
        move || Box::pin(PendingTurn(dropped_turn.clone())),
    );
    let mut future = Box::pin(budget.checkpoint(1));
    let waker = noop_waker();
    let mut context = Context::from_waker(&waker);
    assert!(future.as_mut().poll(&mut context).is_pending());
    source.cancel(CancellationReason::User);
    assert!(matches!(
        future.as_mut().poll(&mut context),
        Poll::Ready(Err(ExecutionServiceError::Cancelled))
    ));
    drop(future);
    assert!(dropped.get());
}

#[test]
fn turn_failure_and_preexisting_cancel_are_not_success() {
    let source = CancellationSource::new();
    let mut failing = CpuCooperationBudget::with_test_turn(
        CpuCooperationPolicy::WorkQuantum(NonZeroU64::new(1).unwrap()),
        source.token(),
        || Box::pin(async { Err(ExecutionServiceError::Infrastructure("lost turn".into())) }),
    );
    assert!(matches!(
        futures::executor::block_on(failing.checkpoint(1)),
        Err(ExecutionServiceError::Infrastructure(_))
    ));
    source.cancel(CancellationReason::User);
    assert!(matches!(
        futures::executor::block_on(failing.checkpoint(1)),
        Err(ExecutionServiceError::Cancelled)
    ));

    let after = CancellationSource::new();
    let cancel_during_turn = after.clone();
    let mut budget = CpuCooperationBudget::with_test_turn(
        CpuCooperationPolicy::WorkQuantum(NonZeroU64::new(1).unwrap()),
        after.token(),
        move || {
            cancel_during_turn.cancel(CancellationReason::User);
            Box::pin(async { Ok(()) })
        },
    );
    assert!(matches!(
        futures::executor::block_on(budget.checkpoint(1)),
        Err(ExecutionServiceError::Cancelled)
    ));
}
