use super::*;
use crate::execution::CpuCooperationPolicy;
use futures::task::noop_waker;
use runmat_execution::cancellation::CancellationSource;
use runmat_execution::CancellationReason;
use std::cell::Cell;
use std::future::Future;
use std::num::NonZeroU64;
use std::pin::Pin;
use std::rc::Rc;
use std::task::{Context, Poll};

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

#[test]
fn pending_turn_cancellation_retains_typed_source_and_retires_turn() {
    let source = CancellationSource::new();
    let dropped = Rc::new(Cell::new(false));
    let witness = dropped.clone();
    let budget = CpuCooperationBudget::with_test_turn(
        CpuCooperationPolicy::WorkQuantum(NonZeroU64::new(1).unwrap()),
        source.token(),
        move || Box::pin(PendingTurn(witness.clone())),
    );
    let mut cooperation = QuadratureCooperation::with_budget(QuadratureIdentity::Quad, budget);
    let mut future = Box::pin(cooperation.completed(1));
    let waker = noop_waker();
    let mut context = Context::from_waker(&waker);
    assert!(future.as_mut().poll(&mut context).is_pending());
    source.cancel(CancellationReason::User);
    let Poll::Ready(Err(error)) = future.as_mut().poll(&mut context) else {
        panic!("cancelled pending work must fail");
    };
    assert_eq!(error.identifier(), Some("RunMat:Cancelled"));
    assert_eq!(error.gpu_gather_retry(), GpuGatherRetry::Never);
    assert!(error.source.is_some());
    drop(future);
    assert!(dropped.get());
}

#[test]
fn turn_failure_and_preexisting_cancel_are_not_retried() {
    let source = CancellationSource::new();
    let budget = CpuCooperationBudget::with_test_turn(
        CpuCooperationPolicy::WorkQuantum(NonZeroU64::new(1).unwrap()),
        source.token(),
        || Box::pin(async { Err(ExecutionServiceError::Infrastructure("lost turn".into())) }),
    );
    let mut cooperation = QuadratureCooperation::with_budget(QuadratureIdentity::Integral, budget);
    let error = futures::executor::block_on(cooperation.completed(1)).unwrap_err();
    assert_eq!(error.gpu_gather_retry(), GpuGatherRetry::Never);
    assert_eq!(
        error.identifier(),
        Some("RunMat:parallel:InfrastructureFailure")
    );
    assert!(matches!(
        error
            .source
            .as_ref()
            .and_then(|source| source.downcast_ref::<ExecutionServiceError>()),
        Some(ExecutionServiceError::Infrastructure(message)) if message == "lost turn"
    ));
    source.cancel(CancellationReason::User);
    let cancelled = futures::executor::block_on(cooperation.completed(0)).unwrap_err();
    assert_eq!(cancelled.identifier(), Some("RunMat:Cancelled"));
    assert!(cancelled.source.is_some());
}

#[test]
fn abandoned_pending_turn_drops_without_completion() {
    let source = CancellationSource::new();
    let dropped = Rc::new(Cell::new(false));
    let witness = dropped.clone();
    let budget = CpuCooperationBudget::with_test_turn(
        CpuCooperationPolicy::WorkQuantum(NonZeroU64::new(1).unwrap()),
        source.token(),
        move || Box::pin(PendingTurn(witness.clone())),
    );
    let mut cooperation = QuadratureCooperation::with_budget(QuadratureIdentity::Integral, budget);
    let mut future = Box::pin(cooperation.completed(1));
    let waker = noop_waker();
    let mut context = Context::from_waker(&waker);
    assert!(future.as_mut().poll(&mut context).is_pending());
    drop(future);
    assert!(dropped.get());
    assert!(!source.token().is_cancelled());
}
